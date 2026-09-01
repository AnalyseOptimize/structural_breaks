from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DIRECTION_CLASSES, DIRECTION_MU_COLUMNS
from .evaluation import qlike
from .models import mixture_forecast, normalize_probabilities


def break_probability(probabilities: np.ndarray) -> np.ndarray:
    probs = normalize_probabilities(probabilities)
    return probs[:, DIRECTION_CLASSES.index(-1)] + probs[:, DIRECTION_CLASSES.index(1)]


def thresholded_mixture_forecast(
    probabilities: np.ndarray,
    mu_frame: pd.DataFrame,
    threshold: float,
) -> np.ndarray:
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    raw = mixture_forecast(probabilities, mu_frame)
    no_qualifying = mu_frame[DIRECTION_MU_COLUMNS[0]].to_numpy(dtype=float)
    q = break_probability(probabilities)
    return np.where(q <= float(threshold), no_qualifying, raw)


def threshold_objective_curve(
    *,
    actual_v: np.ndarray,
    probabilities: np.ndarray,
    mu_frame: pd.DataFrame,
    threshold_grid: np.ndarray,
    epsilon: float,
) -> pd.DataFrame:
    actual = np.asarray(actual_v, dtype=float)
    rows = []
    for threshold in np.asarray(threshold_grid, dtype=float):
        forecast = thresholded_mixture_forecast(probabilities, mu_frame, float(threshold))
        rows.append(
            {
                "threshold": float(threshold),
                "validation_qlike": float(np.mean(qlike(actual, forecast, epsilon))),
                "warning_share": float(np.mean(break_probability(probabilities) > threshold)),
            }
        )
    return pd.DataFrame(rows)


def select_qlike_threshold(
    *,
    actual_v: np.ndarray,
    probabilities: np.ndarray,
    mu_frame: pd.DataFrame,
    threshold_grid: np.ndarray,
    epsilon: float,
    tolerance: float = 1e-12,
) -> tuple[float, pd.DataFrame]:
    curve = threshold_objective_curve(
        actual_v=actual_v,
        probabilities=probabilities,
        mu_frame=mu_frame,
        threshold_grid=threshold_grid,
        epsilon=epsilon,
    )
    best_value = float(curve["validation_qlike"].min())
    tied = curve.loc[curve["validation_qlike"] <= best_value + tolerance]
    threshold = float(tied["threshold"].max())
    return threshold, curve


def assert_thresholded_forecast_consistency(predictions: pd.DataFrame, atol: float = 1e-12) -> None:
    q = predictions["break_probability"].to_numpy(dtype=float)
    threshold = predictions["qlike_threshold"].to_numpy(dtype=float)
    raw = predictions["forecast_predictive_raw"].to_numpy(dtype=float)
    no_qualifying = predictions["forecast_no_qualifying_break"].to_numpy(dtype=float)
    thresholded = predictions["forecast_predictive_qlike"].to_numpy(dtype=float)

    np.testing.assert_allclose(thresholded[q <= threshold], no_qualifying[q <= threshold], atol=atol, rtol=0)
    np.testing.assert_allclose(thresholded[q > threshold], raw[q > threshold], atol=atol, rtol=0)
    if not np.all((threshold >= 0.0) & (threshold <= 1.0)):
        raise AssertionError("Thresholds must belong to [0, 1]")


def assert_threshold_extremes() -> None:
    probabilities = np.array(
        [
            [0.2, 0.7, 0.1],
            [0.0, 1.0, 0.0],
            [0.4, 0.1, 0.5],
        ],
        dtype=float,
    )
    mu = pd.DataFrame(
        {
            DIRECTION_MU_COLUMNS[-1]: [1.0, 1.2, 1.4],
            DIRECTION_MU_COLUMNS[0]: [2.0, 2.2, 2.4],
            DIRECTION_MU_COLUMNS[1]: [3.0, 3.2, 3.4],
        }
    )
    raw = mixture_forecast(probabilities, mu)
    no_qualifying = mu[DIRECTION_MU_COLUMNS[0]].to_numpy(dtype=float)

    c0 = thresholded_mixture_forecast(probabilities, mu, 0.0)
    q = break_probability(probabilities)
    np.testing.assert_allclose(c0[q > 0], raw[q > 0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(c0[q == 0], no_qualifying[q == 0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        thresholded_mixture_forecast(probabilities, mu, 1.0),
        no_qualifying,
        atol=1e-12,
        rtol=0,
    )

