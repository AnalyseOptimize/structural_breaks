from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    __package__ = "src.forecasting_ewma"

from src.forecasting.config import (
    DEFAULT_CP_FILENAME_TEMPLATE,
    DEFAULT_DF_INDICES,
    DEFAULT_HORIZONS,
    DEFAULT_LAGS,
    DEFAULT_LATE_BREAK_BUFFER,
    DEFAULT_N_SPLITS,
    DEFAULT_SEED,
    EXCLUDED_FEATURES,
)
from src.forecasting.data import parse_df_indices, prepare_frame_bundle
from src.forecasting.models import CatBoostDirectionClassifier, assert_probability_rows
from src.forecasting.regimes import build_fold_segment_labels
from src.forecasting.splits import ExpandingWindowSplit, assert_no_information_overlap
from src.forecasting.targets import build_directional_target, validate_horizon_and_buffer

from .core import (
    MODEL_COLUMNS,
    assert_finite_positive,
    break_aware_forecast,
    ewma_path,
    half_life,
    initialize_ewma,
    lambda_grid,
    nearest_break_groups,
    qlike,
    select_decay_pair,
)
from .plotting import plot_representative_tickers
from .tests import run_unit_assertions


OUT_DIR = Path(__file__).resolve().parent / "out"


@dataclass(frozen=True)
class ExperimentConfig:
    df_indices: tuple[int, ...]
    horizons: tuple[int, ...]
    n_splits: int
    lags: int
    late_break_buffer: int
    validation_fraction: float
    warmup: int
    break_window: int
    post_break_k: int
    epsilon: float
    seed: int
    iterations: int
    learning_rate: float
    depth: int
    l2_leaf_reg: float
    calibration_fraction: float
    cp_filename_template: str
    excluded_features: tuple[str, ...]
    max_rows: int | None
    max_plot_tickers: int
    make_plots: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fixed, fast and break-aware EWMA volatility experiment")
    parser.add_argument("--df-index", nargs="*", default=None)
    parser.add_argument("--horizons", type=int, nargs="+", default=list(DEFAULT_HORIZONS))
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS)
    parser.add_argument("--lags", type=int, default=DEFAULT_LAGS)
    parser.add_argument("--late-break-buffer", type=int, default=DEFAULT_LATE_BREAK_BUFFER)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--break-window", type=int, default=15)
    parser.add_argument("--post-break-k", type=int, default=5)
    parser.add_argument("--epsilon", type=float, default=1e-12)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--l2-leaf-reg", type=float, default=10.0)
    parser.add_argument("--calibration-fraction", type=float, default=0.0)
    parser.add_argument("--cp-filename-template", default=DEFAULT_CP_FILENAME_TEMPLATE)
    parser.add_argument("--excluded-features", nargs="*", default=list(EXCLUDED_FEATURES))
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-plot-tickers", type=int, default=3)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-unit-assertions", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    indices = tuple(parse_df_indices(args.df_index, DEFAULT_DF_INDICES))
    horizons = tuple(args.horizons)
    n_splits = args.n_splits
    iterations = args.iterations
    max_rows = args.max_rows
    if args.smoke:
        indices = indices[:1]
        horizons = horizons[:1]
        n_splits = min(n_splits, 3)
        iterations = min(iterations, 30)
        max_rows = max_rows or 5000
    if not 0.0 < args.validation_fraction < 0.5:
        raise ValueError("validation-fraction must be in (0, 0.5)")
    if min(args.warmup, args.break_window, args.post_break_k) < 1:
        raise ValueError("warmup, break-window and post-break-k must be positive")
    return ExperimentConfig(
        df_indices=indices,
        horizons=horizons,
        n_splits=n_splits,
        lags=args.lags,
        late_break_buffer=args.late_break_buffer,
        validation_fraction=args.validation_fraction,
        warmup=args.warmup,
        break_window=args.break_window,
        post_break_k=args.post_break_k,
        epsilon=args.epsilon,
        seed=args.seed,
        iterations=iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        l2_leaf_reg=args.l2_leaf_reg,
        calibration_fraction=args.calibration_fraction,
        cp_filename_template=args.cp_filename_template,
        excluded_features=tuple(args.excluded_features),
        max_rows=max_rows,
        max_plot_tickers=args.max_plot_tickers,
        make_plots=not args.no_plots,
    )


def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("forecasting_ewma")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.FileHandler(out_dir / "ewma_experiment.log", mode="w"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def feature_target_frame(bundle, segment_labels: pd.DataFrame, horizon: int, late_break_buffer: int) -> pd.DataFrame:
    target = build_directional_target(bundle.raw, segment_labels, h=horizon, d=late_break_buffer).set_index("row_id")
    frame = bundle.features.copy()
    row_ids = frame["row_id"].to_numpy(dtype=int)
    for column in target.columns:
        frame[column] = target.loc[row_ids, column].to_numpy()
    return frame


def valid_rows(frame: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    features = frame[feature_names].to_numpy(dtype=float)
    return (
        np.isfinite(features).all(axis=1)
        & frame["target_window_valid"].to_numpy(dtype=bool)
        & np.isfinite(frame["v_target"].to_numpy(dtype=float))
        & (frame["v_target"].to_numpy(dtype=float) > 0)
    )


def inner_fit_validation(train: pd.DataFrame, fraction: float, purge: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    validation_n = max(10, int(round(len(train) * fraction)))
    validation_n = min(validation_n, len(train) - 1)
    validation = train.iloc[-validation_n:].copy()
    validation_start = int(validation["row_id"].min())
    fit = train.loc[train["row_id"].to_numpy(dtype=int) + purge < validation_start].copy()
    if len(fit) < 10 or validation.empty:
        raise ValueError("Insufficient purged fit/validation observations")
    if int(fit["row_id"].max()) + purge >= validation_start:
        raise AssertionError("Inner fit information overlaps validation")
    return fit, validation


def classifier(config: ExperimentConfig, random_seed: int) -> CatBoostDirectionClassifier:
    return CatBoostDirectionClassifier(
        iterations=config.iterations,
        learning_rate=config.learning_rate,
        depth=config.depth,
        l2_leaf_reg=config.l2_leaf_reg,
        random_seed=random_seed,
        calibration_fraction=config.calibration_fraction,
    )


def run_fold(bundle, horizon: int, fold, config: ExperimentConfig, logger: logging.Logger):
    train_row_ids = bundle.features.iloc[fold.train_idx]["row_id"].to_numpy(dtype=int)
    segment_labels = build_fold_segment_labels(bundle.segments, train_info_end=int(train_row_ids.max()) + horizon)
    frame = feature_target_frame(bundle, segment_labels, horizon, config.late_break_buffer)
    finite = valid_rows(frame, bundle.feature_names)
    train = frame.iloc[fold.train_idx].loc[finite[fold.train_idx]].copy()
    test = frame.iloc[fold.test_idx].loc[finite[fold.test_idx]].copy()
    if train.empty or test.empty:
        raise ValueError("Empty train or test after validity filtering")

    purge = bundle.max_lag + horizon
    fit, validation = inner_fit_validation(train, config.validation_fraction, purge)
    x_fit = fit[bundle.feature_names].astype(float)
    inner_model = classifier(config, config.seed + fold.fold_id + horizon).fit(x_fit, fit["z"].to_numpy(dtype=int))
    validation_probability_matrix = inner_model.predict_proba(validation[bundle.feature_names].astype(float))
    assert_probability_rows(validation_probability_matrix)
    validation_break_probability = validation_probability_matrix[:, 0] + validation_probability_matrix[:, 2]

    raw_x = bundle.raw["bv"].to_numpy(dtype=float)
    target_by_row = np.full(len(bundle.raw), np.nan)
    target_by_row[frame["row_id"].to_numpy(dtype=int)] = frame["v_target"].to_numpy(dtype=float)
    probability_by_row = np.zeros(len(bundle.raw), dtype=float)
    validation_ids = validation["row_id"].to_numpy(dtype=int)
    probability_by_row[validation_ids] = validation_break_probability
    initialization_ids = train["row_id"].to_numpy(dtype=int)[: config.warmup]
    selected = select_decay_pair(
        values=raw_x,
        target=target_by_row,
        break_probability=probability_by_row,
        validation_idx=validation_ids,
        initialization_idx=initialization_ids,
        grid=lambda_grid(),
        epsilon=config.epsilon,
    )

    outer_model = classifier(config, config.seed + 10000 + fold.fold_id + horizon).fit(
        train[bundle.feature_names].astype(float), train["z"].to_numpy(dtype=int)
    )
    test_probability_matrix = outer_model.predict_proba(test[bundle.feature_names].astype(float))
    assert_probability_rows(test_probability_matrix)
    test_break_probability = test_probability_matrix[:, 0] + test_probability_matrix[:, 2]

    initial = initialize_ewma(raw_x, initialization_ids, config.epsilon)
    slow_path = ewma_path(raw_x, selected.lambda_s, initial, config.epsilon)
    fast_path = ewma_path(raw_x, selected.lambda_f, initial, config.epsilon)
    test_ids = test["row_id"].to_numpy(dtype=int)
    fixed = slow_path[test_ids]
    fast = fast_path[test_ids]
    break_aware = break_aware_forecast(fixed, fast, test_break_probability)
    assert_finite_positive(fixed, fast, break_aware)
    if int(train["row_id"].max()) + horizon >= int(test["row_id"].min()) - bundle.max_lag:
        raise AssertionError("Outer train information overlaps test")

    change_rows = np.flatnonzero(bundle.raw["cp"].to_numpy(dtype=int) == 1)
    groups = nearest_break_groups(test_ids, change_rows, config.break_window, config.post_break_k)
    predictions = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(test["timestamp"]).to_numpy(),
            "ticker": bundle.ticker,
            "df_index": bundle.df_index,
            "horizon": horizon,
            "fold": fold.fold_id,
            "row_id": test_ids,
            "target": test["v_target"].to_numpy(dtype=float),
            "break_probability": test_break_probability,
            "prob_downward_break": test_probability_matrix[:, 0],
            "prob_no_qualifying_break": test_probability_matrix[:, 1],
            "prob_upward_break": test_probability_matrix[:, 2],
            "forecast_fixed": fixed,
            "forecast_fast": fast,
            "forecast_break_aware": break_aware,
            "is_change_point": np.isin(test_ids, change_rows),
            "near_break": groups["near_break"],
            "away_from_break": groups["away_from_break"],
            "first_k_after_break": groups["first_k_after_break"],
            "classifier_train_end_row_id": int(train["row_id"].max()),
            "test_start_row_id": int(test["row_id"].min()),
            "max_lag": bundle.max_lag,
        }
    )
    parameters = {
        "ticker": bundle.ticker,
        "df_index": bundle.df_index,
        "horizon": horizon,
        "fold": fold.fold_id,
        "lambda_s": selected.lambda_s,
        "lambda_f": selected.lambda_f,
        "half_life_s": half_life(selected.lambda_s),
        "half_life_f": half_life(selected.lambda_f),
        "validation_qlike_break_aware": selected.validation_qlike,
        "validation_qlike_fixed": selected.validation_qlike_fixed,
        "validation_qlike_fast": selected.validation_qlike_fast,
        "n_train": len(train),
        "n_fit": len(fit),
        "n_validation": len(validation),
        "n_test": len(test),
        "n_initialization": len(initialization_ids),
        "initial_value": initial,
        "fit_end_row_id": int(fit["row_id"].max()),
        "validation_start_row_id": int(validation["row_id"].min()),
        "validation_end_row_id": int(validation["row_id"].max()),
        "test_start_row_id": int(test["row_id"].min()),
        "max_lag": bundle.max_lag,
    }
    logger.info(
        "ticker=%s h=%s fold=%s train=%s validation=%s test=%s lambda_f=%.6f lambda_s=%.6f",
        bundle.ticker,
        horizon,
        fold.fold_id,
        len(train),
        len(validation),
        len(test),
        selected.lambda_f,
        selected.lambda_s,
    )
    return predictions, parameters


def metric_values(target: np.ndarray, forecast: np.ndarray, epsilon: float) -> dict[str, float | int]:
    y = np.asarray(target, dtype=float)
    pred = np.asarray(forecast, dtype=float)
    valid = np.isfinite(y) & (y > 0) & np.isfinite(pred) & (pred > 0)
    y, pred = y[valid], pred[valid]
    if y.size == 0:
        return {"n": 0, "qlike": np.nan, "mse": np.nan, "rmse": np.nan, "mae": np.nan, "r2": np.nan}
    error = pred - y
    denominator = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": int(y.size),
        "qlike": float(np.mean(qlike(y, pred, epsilon))),
        "mse": float(np.mean(error**2)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "r2": float(1.0 - np.sum(error**2) / denominator) if denominator > 0 else np.nan,
    }


def calculate_metrics(predictions: pd.DataFrame, epsilon: float, aggregate: bool) -> pd.DataFrame:
    rows = []
    group_columns = [] if aggregate else ["ticker", "horizon"]
    grouped = [((), predictions)] if aggregate else predictions.groupby(group_columns, sort=True)
    for key, part in grouped:
        identity = {} if aggregate else dict(zip(group_columns, key if isinstance(key, tuple) else (key,)))
        masks = {
            "all_test": np.ones(len(part), dtype=bool),
            "near_break": part["near_break"].to_numpy(dtype=bool),
            "away_from_break": part["away_from_break"].to_numpy(dtype=bool),
            "first_k_after_break": part["first_k_after_break"].to_numpy(dtype=bool),
        }
        for region, mask in masks.items():
            for model, column in MODEL_COLUMNS.items():
                rows.append(
                    {
                        **identity,
                        "region": region,
                        "model": model,
                        **metric_values(part.loc[mask, "target"], part.loc[mask, column], epsilon),
                    }
                )
    return pd.DataFrame(rows)


def validate_outputs(predictions: pd.DataFrame, parameters: pd.DataFrame) -> None:
    numeric = predictions[["target", "break_probability", *MODEL_COLUMNS.values()]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise AssertionError("Predictions contain missing or infinite values")
    assert_finite_positive(predictions["target"], *(predictions[column] for column in MODEL_COLUMNS.values()))
    if not (parameters["lambda_f"] < parameters["lambda_s"]).all():
        raise AssertionError("lambda_f < lambda_s is violated")
    if not (
        parameters["fit_end_row_id"] + parameters["horizon"] + parameters["max_lag"]
        < parameters["validation_start_row_id"]
    ).all():
        raise AssertionError("Fit/validation temporal leakage detected")
    if not (
        predictions["classifier_train_end_row_id"] + predictions["horizon"]
        < predictions["test_start_row_id"] - predictions["max_lag"]
    ).all():
        raise AssertionError("Train/test temporal leakage detected")


def run(config: ExperimentConfig, out_dir: Path, logger: logging.Logger) -> dict[str, Path]:
    predictions_parts, parameter_rows = [], []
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
            "source ticker=%s csv=%s change_points=%s features=%s feature_names=%s",
            bundle.ticker,
            bundle.csv_path,
            bundle.cp_path,
            len(bundle.feature_names),
            bundle.feature_names,
        )
        for horizon in config.horizons:
            splitter = ExpandingWindowSplit(config.n_splits, bundle.max_lag, horizon)
            for fold in splitter.split(len(bundle.features)):
                assert_no_information_overlap(fold.train_idx, fold.test_idx, bundle.max_lag, horizon)
                try:
                    predictions, parameters = run_fold(bundle, horizon, fold, config, logger)
                except ValueError as exc:
                    logger.warning("skip ticker=%s h=%s fold=%s: %s", bundle.ticker, horizon, fold.fold_id, exc)
                    continue
                predictions_parts.append(predictions)
                parameter_rows.append(parameters)
    if not predictions_parts:
        raise RuntimeError("Experiment produced no predictions")
    predictions = pd.concat(predictions_parts, ignore_index=True)
    parameters = pd.DataFrame(parameter_rows)
    validate_outputs(predictions, parameters)
    metrics = calculate_metrics(predictions, config.epsilon, aggregate=False)
    aggregate = calculate_metrics(predictions, config.epsilon, aggregate=True)

    paths = {
        "predictions": out_dir / "ewma_predictions.csv",
        "parameters": out_dir / "ewma_parameters.csv",
        "metrics": out_dir / "ewma_forecast_metrics.csv",
        "aggregate": out_dir / "ewma_aggregate_metrics.csv",
    }
    predictions.to_csv(paths["predictions"], index=False)
    parameters.to_csv(paths["parameters"], index=False)
    metrics.to_csv(paths["metrics"], index=False)
    aggregate.to_csv(paths["aggregate"], index=False)
    if config.make_plots:
        plot_paths = plot_representative_tickers(predictions, out_dir / "plots", config.max_plot_tickers)
        logger.info("saved %s representative plots", len(plot_paths))
    return paths


def main() -> None:
    args = parse_args()
    config = build_config(args)
    logger = setup_logging(OUT_DIR)
    with (OUT_DIR / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, ensure_ascii=False, indent=2)
    logger.info("config=%s", asdict(config))
    logger.info("target_definition=mean of bv=abs(log_return_t * log_return_(t-1)) over t+1,...,t+h")
    logger.info("ewma_state_uses=x_t=bv_t; classifier code is imported unchanged from src.forecasting.models")
    logger.info("lambda_selection=validation QLIKE; QLIKE=y/max(forecast,epsilon)+log(max(forecast,epsilon))")
    if not args.skip_unit_assertions:
        run_unit_assertions()
        logger.info("unit assertions passed")
    paths = run(config, OUT_DIR, logger)
    logger.info("completed outputs=%s", {key: str(path) for key, path in paths.items()})


if __name__ == "__main__":
    main()
