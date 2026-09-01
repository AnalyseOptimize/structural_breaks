from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_recall_fscore_support

from .config import DIRECTION_CLASSES, DIRECTION_MU_COLUMNS
from .models import normalize_probabilities


FORECAST_COLUMNS = {
    "Predictive": "forecast_predictive",
    "Constant": "forecast_constant",
    "Seasonal": "forecast_seasonal",
    "Oracle": "forecast_oracle",
    "NoQualifyingBreak": "forecast_no_qualifying_break",
    "Direct": "forecast_direct",
}


def multiclass_brier_score(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    probs = normalize_probabilities(probabilities)
    one_hot = np.zeros_like(probs)
    for idx, klass in enumerate(DIRECTION_CLASSES):
        one_hot[:, idx] = y_true == klass
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray, prefix: dict[str, object] | None = None) -> pd.DataFrame:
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
    ]

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(DIRECTION_CLASSES),
        zero_division=0,
    )
    for idx, klass in enumerate(DIRECTION_CLASSES):
        rows.extend(
            [
                {**prefix, "metric": "precision", "class": int(klass), "value": float(precision[idx])},
                {**prefix, "metric": "recall", "class": int(klass), "value": float(recall[idx])},
                {**prefix, "metric": "f1", "class": int(klass), "value": float(f1[idx])},
                {**prefix, "metric": "support", "class": int(klass), "value": int(support[idx])},
            ]
        )
    return pd.DataFrame(rows)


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


def _append_group_metrics(
    rows: list[dict[str, object]],
    frame: pd.DataFrame,
    mask: np.ndarray,
    group_type: str,
    group_value: object,
    epsilon: float,
) -> None:
    if not np.any(mask):
        return
    part = frame.loc[mask]
    for model_name, column in FORECAST_COLUMNS.items():
        values = volatility_metric_values(part["actual_v"].to_numpy(dtype=float), part[column].to_numpy(dtype=float), epsilon)
        rows.append(
            {
                "group_type": group_type,
                "group_value": group_value,
                "model": model_name,
                **values,
            }
        )


def volatility_metrics(predictions: pd.DataFrame, epsilon: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    all_mask = np.ones(len(predictions), dtype=bool)
    _append_group_metrics(rows, predictions, all_mask, "overall", "all", epsilon)

    for klass in DIRECTION_CLASSES:
        _append_group_metrics(rows, predictions, predictions["z_true"].to_numpy(dtype=int) == klass, "z_class", int(klass), epsilon)

    for ticker, idx in predictions.groupby("ticker").groups.items():
        mask = predictions.index.isin(idx)
        _append_group_metrics(rows, predictions, mask, "ticker", ticker, epsilon)

    for fold, idx in predictions.groupby("fold").groups.items():
        mask = predictions.index.isin(idx)
        _append_group_metrics(rows, predictions, mask, "fold", int(fold), epsilon)

    for group, idx in predictions.groupby("break_eval_group").groups.items():
        mask = predictions.index.isin(idx)
        _append_group_metrics(rows, predictions, mask, "break_eval_group", group, epsilon)

    return pd.DataFrame(rows)


def benchmark_comparison(metrics: pd.DataFrame) -> pd.DataFrame:
    overall = metrics.loc[metrics["group_type"].eq("overall") & metrics["group_value"].eq("all")].copy()
    predictive = overall.loc[overall["model"].eq("Predictive")].set_index("model")
    if predictive.empty:
        return overall
    base = predictive.iloc[0]
    comparison = overall.copy()
    for metric in ["qlike", "mae", "rmse", "log_mae", "log_rmse"]:
        comparison[f"delta_{metric}_vs_predictive"] = comparison[metric] - base[metric]
    return comparison.sort_values("qlike").reset_index(drop=True)


def assert_oracle_forecast_identity(predictions: pd.DataFrame, atol: float = 1e-12) -> None:
    expected = np.empty(len(predictions), dtype=float)
    for klass in DIRECTION_CLASSES:
        mask = predictions["z_true"].to_numpy(dtype=int) == klass
        expected[mask] = predictions.loc[mask, DIRECTION_MU_COLUMNS[klass]].to_numpy(dtype=float)
    np.testing.assert_allclose(predictions["forecast_oracle"].to_numpy(dtype=float), expected, atol=atol, rtol=0)

