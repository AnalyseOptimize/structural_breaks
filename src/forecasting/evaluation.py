from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_recall_fscore_support

from .config import DIRECTION_CLASSES, DIRECTION_MU_COLUMNS
from .models import normalize_probabilities


FORECAST_COLUMNS = {
    "PredictiveRaw": "forecast_predictive_raw",
    "PredictiveQLIKE": "forecast_predictive_qlike",
    "Constant": "forecast_constant",
    "Seasonal": "forecast_seasonal",
    "Oracle": "forecast_oracle",
    "NoQualifyingBreak": "forecast_no_qualifying_break",
    "Direct": "forecast_direct",
}

PROBABILITY_COLUMNS = [
    "prob_downward_break",
    "prob_no_qualifying_break",
    "prob_upward_break",
]


def multiclass_brier_score(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    probs = normalize_probabilities(probabilities)
    one_hot = np.zeros_like(probs)
    for idx, klass in enumerate(DIRECTION_CLASSES):
        one_hot[:, idx] = y_true == klass
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=int)
    probs = normalize_probabilities(probabilities)
    pred_idx = np.argmax(probs, axis=1)
    pred_label = np.asarray(DIRECTION_CLASSES, dtype=int)[pred_idx]
    confidence = probs[np.arange(len(probs)), pred_idx]
    correctness = pred_label == y_true
    ece = 0.0
    for left, right in zip(np.linspace(0.0, 1.0, n_bins + 1)[:-1], np.linspace(0.0, 1.0, n_bins + 1)[1:]):
        if right == 1.0:
            mask = (confidence >= left) & (confidence <= right)
        else:
            mask = (confidence >= left) & (confidence < right)
        if not np.any(mask):
            continue
        ece += float(mask.mean() * abs(confidence[mask].mean() - correctness[mask].mean()))
    return ece


def classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    prefix: dict[str, object] | None = None,
    warning_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    prefix = dict(prefix or {})
    y_true = np.asarray(y_true, dtype=int)
    probs = normalize_probabilities(probabilities)
    y_pred = np.asarray(DIRECTION_CLASSES, dtype=int)[np.argmax(probs, axis=1)]

    rows = [
        {
            **prefix,
            "metric": "log_loss",
            "class": "all",
            "value": float(log_loss(y_true, np.clip(probs, 1e-15, 1.0), labels=list(DIRECTION_CLASSES))),
        },
        {
            **prefix,
            "metric": "brier",
            "class": "all",
            "value": multiclass_brier_score(y_true, probs),
        },
        {
            **prefix,
            "metric": "macro_f1",
            "class": "all",
            "value": float(f1_score(y_true, y_pred, labels=list(DIRECTION_CLASSES), average="macro", zero_division=0)),
        },
        {
            **prefix,
            "metric": "calibration_error",
            "class": "all",
            "value": expected_calibration_error(y_true, probs),
        },
    ]
    if warning_mask is not None:
        rows.append(
            {
                **prefix,
                "metric": "warning_rate",
                "class": "all",
                "value": float(np.mean(np.asarray(warning_mask, dtype=bool))),
            }
        )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(DIRECTION_CLASSES),
        zero_division=0,
    )
    n = max(1, y_true.size)
    for idx, klass in enumerate(DIRECTION_CLASSES):
        rows.extend(
            [
                {**prefix, "metric": "precision", "class": int(klass), "value": float(precision[idx])},
                {**prefix, "metric": "recall", "class": int(klass), "value": float(recall[idx])},
                {**prefix, "metric": "f1", "class": int(klass), "value": float(f1[idx])},
                {**prefix, "metric": "support", "class": int(klass), "value": int(support[idx])},
                {**prefix, "metric": "class_share", "class": int(klass), "value": float(support[idx] / n)},
                {**prefix, "metric": "actual_frequency", "class": int(klass), "value": float(support[idx] / n)},
                {**prefix, "metric": "mean_predicted_probability", "class": int(klass), "value": float(probs[:, idx].mean())},
            ]
        )
    return pd.DataFrame(rows)


def _classification_prefix(
    aggregation_level: str,
    ticker: object = "all",
    h: object = "all",
    d: object = "all",
    fold: object = "all",
) -> dict[str, object]:
    return {
        "aggregation_level": aggregation_level,
        "ticker": ticker,
        "h": h,
        "d": d,
        "fold": fold,
    }


def classification_metrics_by_groups(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def append_metrics(prefix: dict[str, object], part: pd.DataFrame) -> None:
        if part.empty:
            return
        rows.append(
            classification_metrics(
                part["z_true"].to_numpy(dtype=int),
                part[PROBABILITY_COLUMNS].to_numpy(dtype=float),
                prefix=prefix,
                warning_mask=part["warning_q_gt_threshold"].to_numpy(dtype=bool),
            )
        )

    append_metrics(_classification_prefix("overall"), predictions)
    for h, part in predictions.groupby("h", sort=True):
        append_metrics(_classification_prefix("horizon", h=int(h)), part)
    for ticker, part in predictions.groupby("ticker", sort=True):
        append_metrics(_classification_prefix("ticker", ticker=ticker), part)
    for (ticker, h), part in predictions.groupby(["ticker", "h"], sort=True):
        d_value = part["d"].iloc[0] if part["d"].nunique() == 1 else "all"
        append_metrics(_classification_prefix("ticker_horizon", ticker=ticker, h=int(h), d=d_value), part)
    for (ticker, h, fold), part in predictions.groupby(["ticker", "h", "fold"], sort=True):
        d_value = part["d"].iloc[0] if part["d"].nunique() == 1 else "all"
        append_metrics(_classification_prefix("fold", ticker=ticker, h=int(h), d=d_value, fold=int(fold)), part)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def confusion_matrix_frame(y_true: np.ndarray, probabilities: np.ndarray, prefix: dict[str, object] | None = None) -> pd.DataFrame:
    prefix = dict(prefix or {})
    probs = normalize_probabilities(probabilities)
    y_pred = np.asarray(DIRECTION_CLASSES, dtype=int)[np.argmax(probs, axis=1)]
    matrix = confusion_matrix(y_true, y_pred, labels=list(DIRECTION_CLASSES))
    rows = []
    for i, actual in enumerate(DIRECTION_CLASSES):
        for j, predicted in enumerate(DIRECTION_CLASSES):
            rows.append(
                {
                    **prefix,
                    "actual_class": int(actual),
                    "predicted_class": int(predicted),
                    "count": int(matrix[i, j]),
                }
            )
    return pd.DataFrame(rows)


def qlike(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float) -> np.ndarray:
    true = np.maximum(np.asarray(y_true, dtype=float), epsilon)
    pred = np.maximum(np.asarray(y_pred, dtype=float), epsilon)
    ratio = true / pred
    return ratio - np.log(ratio) - 1.0


def volatility_metric_values(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float) -> dict[str, float | int]:
    true = np.maximum(np.asarray(y_true, dtype=float), epsilon)
    pred = np.maximum(np.asarray(y_pred, dtype=float), epsilon)
    if true.size == 0:
        return {
            "n": 0,
            "qlike": np.nan,
            "mae": np.nan,
            "rmse": np.nan,
            "log_mae": np.nan,
            "log_rmse": np.nan,
            "bias": np.nan,
        }
    error = pred - true
    log_error = np.log(pred) - np.log(true)
    return {
        "n": int(true.size),
        "qlike": float(np.mean(qlike(true, pred, epsilon))),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "log_mae": float(np.mean(np.abs(log_error))),
        "log_rmse": float(np.sqrt(np.mean(log_error**2))),
        "bias": float(np.mean(error)),
    }


def _vol_prefix(
    aggregation_level: str,
    ticker: object = "all",
    h: object = "all",
    d: object = "all",
    fold: object = "all",
    z_class: object = "all",
    break_eval_group: object = "all",
) -> dict[str, object]:
    return {
        "aggregation_level": aggregation_level,
        "ticker": ticker,
        "h": h,
        "d": d,
        "fold": fold,
        "z_class": z_class,
        "break_eval_group": break_eval_group,
    }


def _append_group_metrics(
    rows: list[dict[str, object]],
    frame: pd.DataFrame,
    mask: np.ndarray,
    prefix: dict[str, object],
    epsilon: float,
) -> None:
    part = frame.loc[mask]
    for model_name, column in FORECAST_COLUMNS.items():
        values = volatility_metric_values(
            part["actual_v"].to_numpy(dtype=float),
            part[column].to_numpy(dtype=float),
            epsilon,
        )
        rows.append(
            {
                **prefix,
                "model": model_name,
                **values,
            }
        )


def volatility_metrics(predictions: pd.DataFrame, epsilon: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    all_mask = np.ones(len(predictions), dtype=bool)
    _append_group_metrics(rows, predictions, all_mask, _vol_prefix("overall"), epsilon)

    for h, idx in predictions.groupby("h", sort=True).groups.items():
        mask = predictions.index.isin(idx)
        _append_group_metrics(rows, predictions, mask, _vol_prefix("horizon", h=int(h)), epsilon)

    for ticker, idx in predictions.groupby("ticker").groups.items():
        mask = predictions.index.isin(idx)
        _append_group_metrics(rows, predictions, mask, _vol_prefix("ticker", ticker=ticker), epsilon)

    for (ticker, h), idx in predictions.groupby(["ticker", "h"], sort=True).groups.items():
        mask = predictions.index.isin(idx)
        part = predictions.loc[mask]
        d_value = part["d"].iloc[0] if part["d"].nunique() == 1 else "all"
        _append_group_metrics(rows, predictions, mask, _vol_prefix("ticker_horizon", ticker=ticker, h=int(h), d=d_value), epsilon)

    for (ticker, h, fold), idx in predictions.groupby(["ticker", "h", "fold"], sort=True).groups.items():
        mask = predictions.index.isin(idx)
        part = predictions.loc[mask]
        d_value = part["d"].iloc[0] if part["d"].nunique() == 1 else "all"
        _append_group_metrics(
            rows,
            predictions,
            mask,
            _vol_prefix("fold", ticker=ticker, h=int(h), d=d_value, fold=int(fold)),
            epsilon,
        )

    for (ticker, h), group_frame in predictions.groupby(["ticker", "h"], sort=True):
        d_value = group_frame["d"].iloc[0] if group_frame["d"].nunique() == 1 else "all"
        for klass in DIRECTION_CLASSES:
            mask = group_frame.index[group_frame["z_true"].to_numpy(dtype=int) == klass]
            _append_group_metrics(
                rows,
                predictions,
                predictions.index.isin(mask),
                _vol_prefix("z_class", ticker=ticker, h=int(h), d=d_value, z_class=int(klass)),
                epsilon,
            )
        for event_group in ["qualifying_break", "no_break_z0", "late_break_ignored_z0"]:
            mask = group_frame.index[group_frame["break_eval_group"].eq(event_group)]
            _append_group_metrics(
                rows,
                predictions,
                predictions.index.isin(mask),
                _vol_prefix("break_eval_group", ticker=ticker, h=int(h), d=d_value, break_eval_group=event_group),
                epsilon,
            )

    columns = [
        "aggregation_level",
        "ticker",
        "h",
        "d",
        "fold",
        "z_class",
        "break_eval_group",
        "model",
        "n",
        "qlike",
        "mae",
        "rmse",
        "log_mae",
        "log_rmse",
        "bias",
    ]
    return pd.DataFrame(rows, columns=columns)


def benchmark_comparison(metrics: pd.DataFrame) -> pd.DataFrame:
    overall = metrics.loc[metrics["aggregation_level"].eq("overall")].copy()
    predictive = overall.loc[overall["model"].eq("PredictiveQLIKE")].set_index("model")
    if predictive.empty:
        return overall
    base = predictive.iloc[0]
    comparison = overall.copy()
    for metric in ["qlike", "mae", "rmse", "log_mae", "log_rmse"]:
        comparison[f"delta_{metric}_vs_predictive_qlike"] = comparison[metric] - base[metric]
    return comparison.sort_values("qlike").reset_index(drop=True)


def assert_oracle_forecast_identity(predictions: pd.DataFrame, atol: float = 1e-12) -> None:
    expected = np.empty(len(predictions), dtype=float)
    for klass in DIRECTION_CLASSES:
        mask = predictions["z_true"].to_numpy(dtype=int) == klass
        expected[mask] = predictions.loc[mask, DIRECTION_MU_COLUMNS[klass]].to_numpy(dtype=float)
    np.testing.assert_allclose(predictions["forecast_oracle"].to_numpy(dtype=float), expected, atol=atol, rtol=0)


def model_comparison(metrics: pd.DataFrame, predictions: pd.DataFrame, thresholds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = metrics.loc[metrics["aggregation_level"].eq("ticker_horizon")].copy()
    pivot = base.pivot_table(index=["ticker", "h"], columns="model", values="qlike", aggfunc="first").reset_index()
    for model in FORECAST_COLUMNS:
        if model not in pivot.columns:
            pivot[model] = np.nan

    pivot["qlike_predictive_qlike_minus_direct"] = pivot["PredictiveQLIKE"] - pivot["Direct"]
    pivot["qlike_predictive_qlike_relative_to_direct_pct"] = (
        pivot["qlike_predictive_qlike_minus_direct"] / pivot["Direct"] * 100.0
    )
    pivot["qlike_predictive_qlike_minus_predictive_raw"] = pivot["PredictiveQLIKE"] - pivot["PredictiveRaw"]
    pivot["qlike_predictive_qlike_minus_constant"] = pivot["PredictiveQLIKE"] - pivot["Constant"]
    pivot["qlike_predictive_qlike_minus_seasonal"] = pivot["PredictiveQLIKE"] - pivot["Seasonal"]
    pivot["qlike_oracle_minus_direct"] = pivot["Oracle"] - pivot["Direct"]

    threshold_rows = []
    for (ticker, h), group in thresholds.groupby(["ticker", "h"], sort=True):
        threshold_rows.append(
            {
                "ticker": ticker,
                "h": h,
                "fold_weighted_threshold": np.average(
                    group["threshold"].to_numpy(dtype=float),
                    weights=np.maximum(group["validation_n"].to_numpy(dtype=float), 1.0),
                ),
            }
        )
    threshold_summary = pd.DataFrame(threshold_rows)
    test_warning = (
        predictions.groupby(["ticker", "h"], as_index=False)["warning_q_gt_threshold"]
        .mean()
        .rename(columns={"warning_q_gt_threshold": "test_warning_share"})
    )
    comparison = pivot.merge(threshold_summary, on=["ticker", "h"], how="left").merge(test_warning, on=["ticker", "h"], how="left")

    summary = pd.DataFrame(
        [
            {
                "n_ticker_horizon_combinations": int(len(comparison)),
                "predictive_qlike_better_than_direct": int((comparison["PredictiveQLIKE"] < comparison["Direct"]).sum()),
                "predictive_qlike_better_than_predictive_raw": int((comparison["PredictiveQLIKE"] < comparison["PredictiveRaw"]).sum()),
                "predictive_qlike_better_than_constant": int((comparison["PredictiveQLIKE"] < comparison["Constant"]).sum()),
                "predictive_qlike_better_than_seasonal": int((comparison["PredictiveQLIKE"] < comparison["Seasonal"]).sum()),
            }
        ]
    )
    return comparison, summary


def assert_metric_observation_counts(predictions: pd.DataFrame, metrics: pd.DataFrame) -> None:
    actual = predictions.groupby(["ticker", "h"]).size()
    metric_part = metrics.loc[
        metrics["aggregation_level"].eq("ticker_horizon") & metrics["model"].eq("PredictiveQLIKE")
    ]
    observed = metric_part.set_index(["ticker", "h"])["n"]
    for key, n in actual.items():
        if key not in observed.index:
            raise AssertionError(f"Missing ticker_horizon metrics for {key}")
        if int(observed.loc[key]) != int(n):
            raise AssertionError(f"Metric n mismatch for {key}: metrics={observed.loc[key]}, predictions={n}")
