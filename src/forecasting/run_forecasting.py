from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

if __package__ in {None, ""}:
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    __package__ = "src.forecasting"

from .config import (
    DEFAULT_CP_FILENAME_TEMPLATE,
    DEFAULT_DF_INDICES,
    DEFAULT_HORIZONS,
    DEFAULT_LAGS,
    DEFAULT_LATE_BREAK_BUFFER,
    DEFAULT_N_SPLITS,
    DEFAULT_OUT_DIR,
    DEFAULT_SEED,
    DEFAULT_THRESHOLD_GRID_SIZE,
    DEFAULT_THRESHOLD_VALIDATION_FRACTION,
    EXCLUDED_FEATURES,
    CatBoostParams,
    ForecastingConfig,
)
from .data import parse_df_indices, prepare_frame_bundle
from .evaluation import (
    benchmark_comparison,
    classification_metrics,
    classification_metrics_by_groups,
    confusion_matrix_frame,
    model_comparison,
    qlike,
    assert_metric_observation_counts,
    volatility_metrics,
)
from .models import (
    CatBoostDirectionClassifier,
    ProbabilityAugmentedVolatilityRegressor,
    ConstantDirectionModel,
    DirectVolatilityRegressor,
    SeasonalDirectionModel,
    assert_positive_finite,
    assert_probability_rows,
    finite_feature_mask,
    oracle_probabilities,
    probabilities_to_frame,
)
from .plotting import plot_actual_vs_forecasts
from .plotting import plot_threshold_curves
from .regimes import build_fold_segment_labels
from .splits import ExpandingWindowSplit, assert_no_information_overlap
from .targets import build_directional_target, validate_horizon_and_buffer
from .thresholding import (
    assert_thresholded_forecast_consistency,
    break_probability,
)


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
    parser.add_argument("--threshold-objective", choices=["qlike"], default="qlike")
    parser.add_argument("--threshold-grid-size", type=int, default=DEFAULT_THRESHOLD_GRID_SIZE)
    parser.add_argument("--threshold-validation-fraction", type=float, default=DEFAULT_THRESHOLD_VALIDATION_FRACTION)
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
        threshold_objective=args.threshold_objective,
        threshold_grid_size=args.threshold_grid_size,
        threshold_validation_fraction=args.threshold_validation_fraction,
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


def _split_fit_validation(train: pd.DataFrame, fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < fraction < 0.5:
        raise ValueError("threshold validation fraction must be in (0, 0.5)")
    if len(train) < 20:
        split = max(1, len(train) - 1)
    else:
        validation_n = max(10, int(round(len(train) * fraction)))
        validation_n = min(validation_n, len(train) - 1)
        split = len(train) - validation_n
    fit = train.iloc[:split].copy()
    validation = train.iloc[split:].copy()
    if fit.empty or validation.empty:
        raise ValueError("Internal threshold fit/validation split is empty")
    return fit, validation


def _threshold_grid(config: ForecastingConfig) -> np.ndarray:
    if config.threshold_grid_size < 2:
        raise ValueError("threshold_grid_size must be at least 2")
    return np.linspace(0.0, 1.0, config.threshold_grid_size)


def _no_break_probabilities(n_rows: int) -> np.ndarray:
    return oracle_probabilities(np.zeros(n_rows, dtype=int))


def _choose_threshold(
    *,
    train: pd.DataFrame,
    feature_names: list[str],
    config: ForecastingConfig,
    bundle,
    horizon: int,
    late_break_buffer: int,
    fold_id: int,
) -> tuple[float, pd.DataFrame, dict[str, object]]:
    fit, validation = _split_fit_validation(train, config.threshold_validation_fraction)
    x_fit = _select_x(fit, feature_names)
    x_validation = _select_x(validation, feature_names)
    y_fit = fit["z"].to_numpy(dtype=int)
    v_fit = fit["actual_v"].to_numpy(dtype=float)

    inner_classifier = CatBoostDirectionClassifier(
        **config.classifier_params.as_dict(),
        random_seed=config.seed,
        calibration_fraction=config.calibration_fraction,
    ).fit(x_fit, y_fit)
    validation_probabilities = inner_classifier.predict_proba(x_validation)
    assert_probability_rows(validation_probabilities)

    fit_probabilities = inner_classifier.predict_proba(x_fit)
    inner_regressor = ProbabilityAugmentedVolatilityRegressor(
        **config.regressor_params.as_dict(),
        random_seed=config.seed,
        epsilon=config.epsilon,
    ).fit(x_fit, fit_probabilities, v_fit)
    validation_raw = inner_regressor.predict(x_validation, validation_probabilities)
    validation_nqb = inner_regressor.predict(x_validation, _no_break_probabilities(len(validation)))
    assert_positive_finite(validation_raw, "validation_raw")
    assert_positive_finite(validation_nqb, "validation_no_qualifying_break")

    grid = _threshold_grid(config)
    q_validation = break_probability(validation_probabilities)
    curve = pd.DataFrame(
        {
            "threshold": grid,
            "validation_qlike": [
                float(
                    np.mean(
                        qlike(
                            validation["actual_v"],
                            np.where(q_validation <= value, validation_nqb, validation_raw),
                            config.epsilon,
                        )
                    )
                )
                for value in grid
            ],
            "warning_share": [float(np.mean(q_validation > value)) for value in grid],
        }
    )
    best = curve["validation_qlike"].min()
    threshold = float(curve.loc[np.isclose(curve["validation_qlike"], best), "threshold"].max())
    validation_qlike = np.where(q_validation <= threshold, validation_nqb, validation_raw)

    curve.insert(0, "ticker", bundle.ticker)
    curve.insert(1, "h", horizon)
    curve.insert(2, "d", late_break_buffer)
    curve.insert(3, "fold", fold_id)

    summary = {
        "ticker": bundle.ticker,
        "h": horizon,
        "d": late_break_buffer,
        "fold": fold_id,
        "threshold": threshold,
        "validation_n": int(len(validation)),
        "validation_break_share": float(validation["has_qualifying_break"].mean()),
        "validation_qlike_predictive_raw": float(np.mean(qlike(validation["actual_v"].to_numpy(dtype=float), validation_raw, config.epsilon))),
        "validation_qlike_no_qualifying_break": float(np.mean(qlike(validation["actual_v"].to_numpy(dtype=float), validation_nqb, config.epsilon))),
        "validation_qlike_predictive_qlike": float(np.mean(qlike(validation["actual_v"].to_numpy(dtype=float), validation_qlike, config.epsilon))),
        "test_warning_share": np.nan,
        "threshold_at_lower_boundary": bool(np.isclose(threshold, grid[0])),
        "threshold_at_upper_boundary": bool(np.isclose(threshold, grid[-1])),
        "threshold_source": "validation",
        "fit_start_row_id": int(fit["row_id"].min()),
        "fit_end_row_id": int(fit["row_id"].max()),
        "validation_start_row_id": int(validation["row_id"].min()),
        "validation_end_row_id": int(validation["row_id"].max()),
    }
    return threshold, curve, summary


def run_fold(
    *,
    bundle,
    horizon: int,
    late_break_buffer: int,
    fold,
    config: ForecastingConfig,
    run_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_rows = bundle.features
    train_row_ids = feature_rows.iloc[fold.train_idx]["row_id"].to_numpy(dtype=int)
    train_info_end = int(train_row_ids.max()) + horizon
    segment_labels = build_fold_segment_labels(
        bundle.segments,
        train_info_end=train_info_end,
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

    threshold, threshold_curve, threshold_summary = _choose_threshold(
        train=train,
        feature_names=bundle.feature_names,
        config=config,
        bundle=bundle,
        horizon=horizon,
        late_break_buffer=late_break_buffer,
        fold_id=fold.fold_id,
    )

    classifier = CatBoostDirectionClassifier(
        **config.classifier_params.as_dict(),
        random_seed=config.seed,
        calibration_fraction=config.calibration_fraction,
    ).fit(x_train, y_train)
    probs_predictive = classifier.predict_proba(x_test)
    assert_probability_rows(probs_predictive)

    probs_train = classifier.predict_proba(x_train)
    regressor = ProbabilityAugmentedVolatilityRegressor(
        **config.regressor_params.as_dict(),
        random_seed=config.seed,
        epsilon=config.epsilon,
    ).fit(x_train, probs_train, v_train)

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

    forecast_predictive_raw = regressor.predict(x_test, probs_predictive)
    forecast_constant = regressor.predict(x_test, probs_constant)
    forecast_seasonal = regressor.predict(x_test, probs_seasonal)
    forecast_oracle = regressor.predict(x_test, probs_oracle)
    forecast_nqb = regressor.predict(x_test, _no_break_probabilities(len(test)))
    q_test = break_probability(probs_predictive)
    warning_test = q_test > threshold
    forecast_predictive_qlike = np.where(warning_test, forecast_predictive_raw, forecast_nqb)
    threshold_summary["test_warning_share"] = float(np.mean(warning_test))
    threshold_summary["test_start_row_id"] = int(test["row_id"].min())
    threshold_summary["test_end_row_id"] = int(test["row_id"].max())

    for name, values in {
        "forecast_predictive_raw": forecast_predictive_raw,
        "forecast_predictive_qlike": forecast_predictive_qlike,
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
            "segment_before",
            "segment_after",
            "mean_bv_before",
            "mean_bv_after",
            "mean_bv_delta",
            "break_eval_group",
        ]
    ].reset_index(drop=True)
    predictions.insert(3, "fold", fold.fold_id)
    predictions.insert(4, "h", horizon)
    predictions.insert(5, "d", late_break_buffer)
    predictions.rename(columns={"z": "z_true"}, inplace=True)
    predictions = pd.concat([predictions, probabilities_to_frame(probs_predictive)], axis=1)
    predictions["break_probability"] = q_test
    predictions["qlike_threshold"] = threshold
    predictions["warning_q_gt_threshold"] = warning_test
    predictions["forecast_predictive_raw"] = forecast_predictive_raw
    predictions["forecast_predictive_qlike"] = forecast_predictive_qlike
    predictions["forecast_predictive"] = forecast_predictive_raw
    predictions["forecast_constant"] = forecast_constant
    predictions["forecast_seasonal"] = forecast_seasonal
    predictions["forecast_oracle"] = forecast_oracle
    predictions["forecast_no_qualifying_break"] = forecast_nqb
    predictions["forecast_direct"] = forecast_direct
    assert_thresholded_forecast_consistency(predictions)

    class_prefix = {
        "aggregation_level": "fold",
        "df_index": bundle.df_index,
        "ticker": bundle.ticker,
        "fold": fold.fold_id,
        "h": horizon,
        "d": late_break_buffer,
    }
    class_metrics = classification_metrics(y_test, probs_predictive, class_prefix, warning_mask=warning_test)
    confusion = confusion_matrix_frame(y_test, probs_predictive, class_prefix)
    threshold_summary_frame = pd.DataFrame([threshold_summary])

    if config.save_models:
        model_dir = run_dir / "models" / f"df_{bundle.df_index}" / f"h_{horizon}" / f"fold_{fold.fold_id:04d}"
        classifier_path = classifier.save(model_dir / "direction_classifier")
        regressor_path = regressor.save(model_dir / "probability_augmented_volatility_regressor")
        direct_path = direct.save(model_dir / "direct_volatility_regressor")
        logger.info(
            "df_index={} h={} fold={} saved models: {}, {}, {}",
            bundle.df_index,
            horizon,
            fold.fold_id,
            classifier_path,
            regressor_path,
            direct_path,
        )

    return predictions, class_metrics, confusion, segment_labels, threshold_summary_frame, threshold_curve


def run_pipeline(config: ForecastingConfig, run_dir: Path) -> dict[str, Path]:
    predictions_parts = []
    confusion_parts = []
    segment_parts = []
    threshold_parts = []
    threshold_curve_parts = []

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
                    predictions, _class_metrics, confusion, segment_labels, threshold_summary, threshold_curve = run_fold(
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
                confusion_parts.append(confusion)
                segment_parts.append(segment_labels)
                threshold_parts.append(threshold_summary)
                threshold_curve_parts.append(threshold_curve)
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
        "forecast_predictive_raw",
        "forecast_predictive_qlike",
        "forecast_predictive",
        "forecast_constant",
        "forecast_seasonal",
        "forecast_oracle",
        "forecast_no_qualifying_break",
        "forecast_direct",
    ]:
        assert_positive_finite(predictions_all[column].to_numpy(dtype=float), column)
    assert_thresholded_forecast_consistency(predictions_all)

    classification_all = classification_metrics_by_groups(predictions_all)
    confusion_all = pd.concat(confusion_parts, ignore_index=True)
    segments_all = pd.concat(segment_parts, ignore_index=True)
    thresholds_all = pd.concat(threshold_parts, ignore_index=True)
    threshold_curves_all = pd.concat(threshold_curve_parts, ignore_index=True)
    if not thresholds_all["threshold"].between(0.0, 1.0).all():
        raise AssertionError("At least one selected QLIKE threshold is outside [0, 1]")
    if not (thresholds_all["threshold_source"] == "validation").all():
        raise AssertionError("Threshold source must be validation for every fold")
    if not (thresholds_all["validation_end_row_id"] < thresholds_all["test_start_row_id"]).all():
        raise AssertionError("Validation rows must precede outer test rows")

    vol_metrics = volatility_metrics(predictions_all, epsilon=config.epsilon)
    assert_metric_observation_counts(predictions_all, vol_metrics)
    comparison = benchmark_comparison(vol_metrics)
    model_comparison_table, model_comparison_summary = model_comparison(vol_metrics, predictions_all, thresholds_all)

    table_dir = run_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "predictions": table_dir / "test_predictions.csv",
        "classification_metrics": table_dir / "classification_metrics.csv",
        "volatility_metrics": table_dir / "volatility_forecast_metrics.csv",
        "benchmark_comparison": table_dir / "benchmark_comparison.csv",
        "confusion_matrices": table_dir / "confusion_matrices.csv",
        "segments": table_dir / "segment_volatility_regimes.csv",
        "qlike_thresholds": table_dir / "qlike_thresholds.csv",
        "threshold_curves": table_dir / "threshold_curves.csv",
        "model_comparison": table_dir / "model_comparison.csv",
        "model_comparison_summary": table_dir / "model_comparison_summary.csv",
    }
    predictions_all.to_csv(paths["predictions"], index=False)
    classification_all.to_csv(paths["classification_metrics"], index=False)
    vol_metrics.to_csv(paths["volatility_metrics"], index=False)
    comparison.to_csv(paths["benchmark_comparison"], index=False)
    confusion_all.to_csv(paths["confusion_matrices"], index=False)
    segments_all.to_csv(paths["segments"], index=False)
    thresholds_all.to_csv(paths["qlike_thresholds"], index=False)
    threshold_curves_all.to_csv(paths["threshold_curves"], index=False)
    model_comparison_table.to_csv(paths["model_comparison"], index=False)
    model_comparison_summary.to_csv(paths["model_comparison_summary"], index=False)

    for key, path in paths.items():
        if key in {"qlike_thresholds", "threshold_curves", "model_comparison", "model_comparison_summary"}:
            continue
        predictions_root_alias = run_dir / path.name
        if predictions_root_alias != path:
            pd.read_csv(path).to_csv(predictions_root_alias, index=False)

    if config.make_plots:
        plot_paths = plot_actual_vs_forecasts(predictions_all, run_dir / "plots")
        threshold_plot_paths = plot_threshold_curves(threshold_curves_all, run_dir / "plots" / "thresholds")
        logger.info("saved {} forecast plot files and {} threshold plot files", len(plot_paths), len(threshold_plot_paths))

    logger.info("overall benchmark comparison:\n{}", comparison.to_string(index=False))
    logger.info("model comparison summary:\n{}", model_comparison_summary.to_string(index=False))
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
