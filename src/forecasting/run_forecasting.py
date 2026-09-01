from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from src.forecasting.config import (
    DEFAULT_CP_FILENAME_TEMPLATE,
    DEFAULT_DF_INDICES,
    DEFAULT_HORIZONS,
    DEFAULT_LAGS,
    DEFAULT_LATE_BREAK_BUFFER,
    DEFAULT_N_SPLITS,
    DEFAULT_OUT_DIR,
    DEFAULT_SEED,
    DIRECTION_MU_COLUMNS,
    EXCLUDED_FEATURES,
    CatBoostParams,
    ForecastingConfig,
)
from .data import parse_df_indices, prepare_frame_bundle
from .evaluation import (
    benchmark_comparison,
    classification_metrics,
    confusion_matrix_frame,
    volatility_metrics,
    assert_oracle_forecast_identity,
)
from .models import (
    CatBoostDirectionClassifier,
    ConditionalVolatilityRegressor,
    ConstantDirectionModel,
    DirectVolatilityRegressor,
    SeasonalDirectionModel,
    assert_positive_finite,
    assert_probability_rows,
    finite_feature_mask,
    mixture_forecast,
    oracle_probabilities,
    probabilities_to_frame,
)
from .plotting import plot_actual_vs_forecasts
from .regimes import fit_fold_regime_model
from .splits import ExpandingWindowSplit, assert_no_information_overlap
from .targets import build_directional_target, validate_horizon_and_buffer


def next_run_id(out_dir: Path) -> int:
    existing = []
    for path in out_dir.glob("forecasting_*.log"):
        match = re.fullmatch(r"forecasting_(\d+)\.log", path.name)
        if match:
            existing.append(int(match.group(1)))
    return max(existing, default=0) + 1


def setup_logger(out_dir: Path, run_id: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")
    logger.add(out_dir / f"forecasting_{run_id:04d}.log", level="INFO", format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Break-aware volatility forecasting.")
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS))
    parser.add_argument("--late-break-buffer", type=int, default=DEFAULT_LATE_BREAK_BUFFER)
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS)
    parser.add_argument("--lags", type=int, default=DEFAULT_LAGS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--df-index", nargs="*", default=None)
    parser.add_argument("--cp-filename-template", type=str, default=DEFAULT_CP_FILENAME_TEMPLATE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--excluded-features", type=str, nargs="*", default=list(EXCLUDED_FEATURES))
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--l2-leaf-reg", type=float, default=10.0)
    parser.add_argument("--calibration-fraction", type=float, default=0.0)
    parser.add_argument("--epsilon", type=float, default=1e-12)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--no-save-models", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run a fast one-ticker, one-horizon experiment.")
    parser.add_argument("--skip-unit-assertions", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ForecastingConfig:
    df_indices = tuple(parse_df_indices(args.df_index, default=DEFAULT_DF_INDICES))
    horizons = tuple(args.horizons)
    n_splits = args.n_splits
    iterations = args.iterations
    max_rows = args.max_rows

    if args.smoke:
        df_indices = (df_indices[0],)
        horizons = (horizons[0],)
        n_splits = min(n_splits, 3)
        iterations = min(iterations, 30)

    return ForecastingConfig(
        df_indices=df_indices,
        horizons=horizons,
        late_break_buffer=args.late_break_buffer,
        n_splits=n_splits,
        lags=args.lags,
        seed=args.seed,
        cp_filename_template=args.cp_filename_template,
        out_dir=args.out_dir,
        excluded_features=tuple(args.excluded_features),
        epsilon=args.epsilon,
        classifier_params=CatBoostParams(
            iterations=iterations,
            learning_rate=args.learning_rate,
            depth=args.depth,
            l2_leaf_reg=args.l2_leaf_reg,
        ),
        regressor_params=CatBoostParams(
            iterations=iterations,
            learning_rate=args.learning_rate,
            depth=args.depth,
            l2_leaf_reg=args.l2_leaf_reg,
        ),
        calibration_fraction=args.calibration_fraction,
        smoke=args.smoke,
        max_rows=max_rows,
        save_models=not args.no_save_models,
        make_plots=not args.no_plots,
    )


def _feature_target_view(bundle, target: pd.DataFrame) -> pd.DataFrame:
    target_by_row = target.set_index("row_id")
    view = bundle.features.copy()
    row_ids = view["row_id"].to_numpy(dtype=int)
    for column in target.columns:
        if column == "row_id":
            continue
        view[column] = target_by_row.loc[row_ids, column].to_numpy()
    view["actual_v"] = view["v_target"]
    return view


def _finite_target_mask(frame: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    return (
        finite_feature_mask(frame, feature_names)
        & frame["target_window_valid"].to_numpy(dtype=bool)
        & np.isfinite(frame["actual_v"].to_numpy(dtype=float))
        & (frame["actual_v"].to_numpy(dtype=float) > 0)
    )


def _select_x(frame: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    return frame.loc[:, feature_names].astype(float)


def _save_config(run_dir: Path, config: ForecastingConfig) -> None:
    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config.to_jsonable(), f, indent=2)


def run_fold(
    *,
    bundle,
    horizon: int,
    late_break_buffer: int,
    fold,
    config: ForecastingConfig,
    run_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_rows = bundle.features
    train_row_ids = feature_rows.iloc[fold.train_idx]["row_id"].to_numpy(dtype=int)
    train_info_end = int(train_row_ids.max()) + horizon
    _, segment_labels = fit_fold_regime_model(
        bundle.segments,
        train_info_end=train_info_end,
        random_state=config.seed + fold.fold_id + horizon + bundle.df_index * 1000,
    )
    segment_labels = segment_labels.copy()
    segment_labels.insert(0, "fold", fold.fold_id)
    segment_labels.insert(1, "h", horizon)
    segment_labels.insert(2, "d", late_break_buffer)

    target = build_directional_target(bundle.raw, segment_labels, h=horizon, d=late_break_buffer)
    frame = _feature_target_view(bundle, target)

    train_mask_all = np.zeros(len(frame), dtype=bool)
    test_mask_all = np.zeros(len(frame), dtype=bool)
    train_mask_all[fold.train_idx] = True
    test_mask_all[fold.test_idx] = True
    valid_mask = _finite_target_mask(frame, bundle.feature_names)
    train_mask = train_mask_all & valid_mask
    test_mask = test_mask_all & valid_mask

    if train_mask.sum() == 0 or test_mask.sum() == 0:
        raise RuntimeError(
            f"fold={fold.fold_id} h={horizon} has empty train/test after target and finite filtering"
        )

    train = frame.loc[train_mask].copy()
    test = frame.loc[test_mask].copy()
    x_train = _select_x(train, bundle.feature_names)
    x_test = _select_x(test, bundle.feature_names)
    y_train = train["z"].to_numpy(dtype=int)
    y_test = test["z"].to_numpy(dtype=int)
    v_train = train["actual_v"].to_numpy(dtype=float)

    classifier = CatBoostDirectionClassifier(
        **config.classifier_params.as_dict(),
        random_seed=config.seed,
        calibration_fraction=config.calibration_fraction,
    ).fit(x_train, y_train)
    probs_predictive = classifier.predict_proba(x_test)
    assert_probability_rows(probs_predictive)

    conditional = ConditionalVolatilityRegressor(
        **config.regressor_params.as_dict(),
        random_seed=config.seed,
        epsilon=config.epsilon,
    ).fit(x_train, y_train, v_train)
    mu_frame = conditional.predict_all(x_test)
    for column in mu_frame.columns:
        assert_positive_finite(mu_frame[column].to_numpy(dtype=float), column)

    direct = DirectVolatilityRegressor(
        **config.regressor_params.as_dict(),
        random_seed=config.seed,
        epsilon=config.epsilon,
    ).fit(x_train, v_train)
    forecast_direct = direct.predict(x_test)
    assert_positive_finite(forecast_direct, "forecast_direct")

    constant_model = ConstantDirectionModel().fit(y_train)
    probs_constant = constant_model.predict_proba(len(test))
    seasonal_model = SeasonalDirectionModel().fit(train["minute_of_day"].to_numpy(dtype=int), y_train)
    probs_seasonal = seasonal_model.predict_proba(test["minute_of_day"].to_numpy(dtype=int))
    probs_oracle = oracle_probabilities(y_test)

    forecast_predictive = mixture_forecast(probs_predictive, mu_frame)
    forecast_constant = mixture_forecast(probs_constant, mu_frame)
    forecast_seasonal = mixture_forecast(probs_seasonal, mu_frame)
    forecast_oracle = mixture_forecast(probs_oracle, mu_frame)
    forecast_nqb = mu_frame[DIRECTION_MU_COLUMNS[0]].to_numpy(dtype=float)

    for name, values in {
        "forecast_predictive": forecast_predictive,
        "forecast_constant": forecast_constant,
        "forecast_seasonal": forecast_seasonal,
        "forecast_oracle": forecast_oracle,
        "forecast_no_qualifying_break": forecast_nqb,
        "forecast_direct": forecast_direct,
    }.items():
        assert_positive_finite(values, name)

    predictions = test[
        [
            "df_index",
            "ticker",
            "timestamp",
            "row_id",
            "minute_of_day",
            "z",
            "actual_v",
            "has_any_break",
            "has_qualifying_break",
            "late_break_ignored",
            "first_break_time",
            "first_break_lead",
            "number_of_breaks_within_horizon",
            "regime_before",
            "regime_after",
            "break_eval_group",
        ]
    ].reset_index(drop=True)
    predictions.insert(3, "fold", fold.fold_id)
    predictions.insert(4, "h", horizon)
    predictions.insert(5, "d", late_break_buffer)
    predictions.rename(columns={"z": "z_true"}, inplace=True)
    predictions = pd.concat([predictions, probabilities_to_frame(probs_predictive), mu_frame.reset_index(drop=True)], axis=1)
    predictions["forecast_predictive"] = forecast_predictive
    predictions["forecast_constant"] = forecast_constant
    predictions["forecast_seasonal"] = forecast_seasonal
    predictions["forecast_oracle"] = forecast_oracle
    predictions["forecast_no_qualifying_break"] = forecast_nqb
    predictions["forecast_direct"] = forecast_direct
    assert_oracle_forecast_identity(predictions)

    class_prefix = {
        "df_index": bundle.df_index,
        "ticker": bundle.ticker,
        "fold": fold.fold_id,
        "h": horizon,
        "d": late_break_buffer,
    }
    class_metrics = classification_metrics(y_test, probs_predictive, class_prefix)
    confusion = confusion_matrix_frame(y_test, probs_predictive, class_prefix)

    if config.save_models:
        model_dir = run_dir / "models" / f"df_{bundle.df_index}" / f"h_{horizon}" / f"fold_{fold.fold_id:04d}"
        classifier_path = classifier.save(model_dir / "direction_classifier")
        conditional_path = conditional.save(model_dir / "conditional_volatility_regressor")
        direct_path = direct.save(model_dir / "direct_volatility_regressor")
        logger.info(
            "df_index={} h={} fold={} saved models: {}, {}, {}",
            bundle.df_index,
            horizon,
            fold.fold_id,
            classifier_path,
            conditional_path,
            direct_path,
        )

    return predictions, class_metrics, confusion, segment_labels


def run_pipeline(config: ForecastingConfig, run_dir: Path) -> dict[str, Path]:
    predictions_parts = []
    classification_parts = []
    confusion_parts = []
    segment_parts = []

    for horizon in config.horizons:
        validate_horizon_and_buffer(horizon, config.late_break_buffer)

    for df_index in config.df_indices:
        bundle = prepare_frame_bundle(
            df_index=df_index,
            lags=config.lags,
            cp_filename_template=config.cp_filename_template,
            excluded_features=config.excluded_features,
            max_rows=config.max_rows,
        )
        logger.info(
            "df_index={} ticker={} rows={} feature_rows={} cp_file={} features={} excluded_applied={} excluded_missing={}",
            bundle.df_index,
            bundle.ticker,
            len(bundle.raw),
            len(bundle.features),
            bundle.cp_path,
            len(bundle.feature_names),
            bundle.excluded_applied,
            bundle.excluded_missing,
        )

        for horizon in config.horizons:
            splitter = ExpandingWindowSplit(config.n_splits, max_lag=bundle.max_lag, horizon=horizon)
            fold_count = 0
            for fold in splitter.split(len(bundle.features)):
                assert_no_information_overlap(fold.train_idx, fold.test_idx, bundle.max_lag, horizon)
                fold_count += 1
                logger.info(
                    "df_index={} ticker={} h={} fold={} train={} test={} embargo={}",
                    bundle.df_index,
                    bundle.ticker,
                    horizon,
                    fold.fold_id,
                    len(fold.train_idx),
                    len(fold.test_idx),
                    fold.embargo,
                )
                try:
                    predictions, class_metrics, confusion, segment_labels = run_fold(
                        bundle=bundle,
                        horizon=horizon,
                        late_break_buffer=config.late_break_buffer,
                        fold=fold,
                        config=config,
                        run_dir=run_dir,
                    )
                except ValueError as exc:
                    logger.warning(
                        "df_index={} ticker={} h={} fold={} skipped: {}",
                        bundle.df_index,
                        bundle.ticker,
                        horizon,
                        fold.fold_id,
                        exc,
                    )
                    continue

                predictions_parts.append(predictions)
                classification_parts.append(class_metrics)
                confusion_parts.append(confusion)
                segment_parts.append(segment_labels)
                logger.info(
                    "df_index={} ticker={} h={} fold={} predictions={} class_counts={}",
                    bundle.df_index,
                    bundle.ticker,
                    horizon,
                    fold.fold_id,
                    len(predictions),
                    predictions["z_true"].value_counts().sort_index().to_dict(),
                )
            if fold_count == 0:
                logger.warning("df_index={} ticker={} h={} produced no folds", bundle.df_index, bundle.ticker, horizon)

    if not predictions_parts:
        raise RuntimeError("No forecasting predictions were produced")

    predictions_all = pd.concat(predictions_parts, ignore_index=True)
    probs = predictions_all[
        ["prob_downward_break", "prob_no_qualifying_break", "prob_upward_break"]
    ].to_numpy(dtype=float)
    assert_probability_rows(probs)
    for column in [
        "mu_downward_break",
        "mu_no_qualifying_break",
        "mu_upward_break",
        "forecast_predictive",
        "forecast_constant",
        "forecast_seasonal",
        "forecast_oracle",
        "forecast_no_qualifying_break",
        "forecast_direct",
    ]:
        assert_positive_finite(predictions_all[column].to_numpy(dtype=float), column)
    assert_oracle_forecast_identity(predictions_all)

    classification_all = pd.concat(classification_parts, ignore_index=True)
    confusion_all = pd.concat(confusion_parts, ignore_index=True)
    segments_all = pd.concat(segment_parts, ignore_index=True)
    vol_metrics = volatility_metrics(predictions_all, epsilon=config.epsilon)
    comparison = benchmark_comparison(vol_metrics)

    paths = {
        "predictions": run_dir / "test_predictions.csv",
        "classification_metrics": run_dir / "classification_metrics.csv",
        "volatility_metrics": run_dir / "volatility_forecast_metrics.csv",
        "benchmark_comparison": run_dir / "benchmark_comparison.csv",
        "confusion_matrices": run_dir / "confusion_matrices.csv",
        "segments": run_dir / "gmm_segment_regimes.csv",
    }
    predictions_all.to_csv(paths["predictions"], index=False)
    classification_all.to_csv(paths["classification_metrics"], index=False)
    vol_metrics.to_csv(paths["volatility_metrics"], index=False)
    comparison.to_csv(paths["benchmark_comparison"], index=False)
    confusion_all.to_csv(paths["confusion_matrices"], index=False)
    segments_all.to_csv(paths["segments"], index=False)

    if config.make_plots:
        plot_paths = plot_actual_vs_forecasts(predictions_all, run_dir / "plots")
        logger.info("saved {} plot files", len(plot_paths))

    logger.info("overall benchmark comparison:\n{}", comparison.to_string(index=False))
    return paths


def main() -> None:
    args = parse_args()
    config = build_config(args)
    config.out_dir.mkdir(parents=True, exist_ok=True)
    run_id = next_run_id(config.out_dir)
    run_dir = config.out_dir / f"forecasting_{run_id:04d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(config.out_dir, run_id)
    _save_config(run_dir, config)

    if not args.skip_unit_assertions:
        from .tests import run_unit_assertions

        run_unit_assertions()
        logger.info("unit assertions passed")

    logger.info("Start break-aware forecasting run_id={} run_dir={}", run_id, run_dir)
    logger.info("config={}", config.to_jsonable())
    paths = run_pipeline(config, run_dir)
    logger.info("completed forecasting run; outputs={}", {key: str(value) for key, value in paths.items()})


if __name__ == "__main__":
    main()
