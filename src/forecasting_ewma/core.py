from __future__ import annotations

from dataclasses import dataclass

import numpy as np


MODEL_COLUMNS = {
    "Fixed EWMA": "forecast_fixed",
    "Fast EWMA": "forecast_fast",
    "Break-aware EWMA": "forecast_break_aware",
}


def lambda_grid() -> np.ndarray:
    """A compact grid with progressively finer resolution near one."""
    return np.unique(
        np.r_[
            np.linspace(0.50, 0.90, 9),
            np.linspace(0.92, 0.98, 7),
            [0.985, 0.990, 0.993, 0.995, 0.997, 0.998, 0.999],
        ]
    )


def half_life(decay: float) -> float:
    if not 0.0 < decay < 1.0:
        raise ValueError("EWMA decay must be in (0, 1)")
    return float(np.log(0.5) / np.log(decay))


def initialize_ewma(values: np.ndarray, initialization_idx: np.ndarray, epsilon: float) -> float:
    x = np.asarray(values, dtype=float)
    idx = np.asarray(initialization_idx, dtype=int)
    if idx.size == 0:
        raise ValueError("EWMA initialization sample is empty")
    initial = x[idx]
    initial = initial[np.isfinite(initial) & (initial > 0)]
    if initial.size == 0:
        raise ValueError("EWMA initialization sample has no positive finite observations")
    return max(float(initial.mean()), epsilon)


def ewma_path(values: np.ndarray, decay: float, initial_value: float, epsilon: float) -> np.ndarray:
    """Compute S_t using x_t only; missing x_t leaves the previous state unchanged."""
    if not 0.0 < decay < 1.0:
        raise ValueError("EWMA decay must be in (0, 1)")
    x = np.asarray(values, dtype=float)
    result = np.empty(x.size, dtype=float)
    state = max(float(initial_value), epsilon)
    for position, value in enumerate(x):
        if np.isfinite(value) and value >= 0:
            state = decay * state + (1.0 - decay) * float(value)
        result[position] = max(state, epsilon)
    return result


def break_aware_forecast(slow: np.ndarray, fast: np.ndarray, probability: np.ndarray) -> np.ndarray:
    slow = np.asarray(slow, dtype=float)
    fast = np.asarray(fast, dtype=float)
    probability = np.asarray(probability, dtype=float)
    if slow.shape != fast.shape or slow.shape != probability.shape:
        raise ValueError("Slow, fast and probability arrays must have equal shapes")
    if not np.all(np.isfinite(probability)) or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Break probabilities must be finite and in [0, 1]")
    return (1.0 - probability) * slow + probability * fast


def qlike(target: np.ndarray, forecast: np.ndarray, epsilon: float) -> np.ndarray:
    y = np.asarray(target, dtype=float)
    pred = np.maximum(np.asarray(forecast, dtype=float), epsilon)
    return y / pred + np.log(pred)


@dataclass(frozen=True)
class SelectedParameters:
    lambda_s: float
    lambda_f: float
    validation_qlike: float
    validation_qlike_fixed: float
    validation_qlike_fast: float


def select_decay_pair(
    *,
    values: np.ndarray,
    target: np.ndarray,
    break_probability: np.ndarray,
    validation_idx: np.ndarray,
    initialization_idx: np.ndarray,
    grid: np.ndarray,
    epsilon: float,
) -> SelectedParameters:
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or grid.size < 2 or np.any((grid <= 0) | (grid >= 1)):
        raise ValueError("Lambda grid must contain at least two values in (0, 1)")
    validation_idx = np.asarray(validation_idx, dtype=int)
    target = np.asarray(target, dtype=float)
    probability = np.asarray(break_probability, dtype=float)
    valid = np.isfinite(target[validation_idx]) & (target[validation_idx] > 0)
    score_idx = validation_idx[valid]
    if score_idx.size == 0:
        raise ValueError("No valid validation targets for EWMA tuning")

    initial = initialize_ewma(values, initialization_idx, epsilon)
    paths = {float(decay): ewma_path(values, float(decay), initial, epsilon) for decay in grid}
    best: SelectedParameters | None = None
    for lambda_s in grid:
        slow = paths[float(lambda_s)][score_idx]
        for lambda_f in grid[grid < lambda_s]:
            fast = paths[float(lambda_f)][score_idx]
            combined = break_aware_forecast(slow, fast, probability[score_idx])
            score = float(np.mean(qlike(target[score_idx], combined, epsilon)))
            candidate = SelectedParameters(
                lambda_s=float(lambda_s),
                lambda_f=float(lambda_f),
                validation_qlike=score,
                validation_qlike_fixed=float(np.mean(qlike(target[score_idx], slow, epsilon))),
                validation_qlike_fast=float(np.mean(qlike(target[score_idx], fast, epsilon))),
            )
            if best is None or (candidate.validation_qlike, -candidate.lambda_s, candidate.lambda_f) < (
                best.validation_qlike,
                -best.lambda_s,
                best.lambda_f,
            ):
                best = candidate
    if best is None:
        raise ValueError("Lambda grid has no pair satisfying lambda_f < lambda_s")
    return best


def nearest_break_groups(row_ids: np.ndarray, change_rows: np.ndarray, window: int, post_k: int) -> dict[str, np.ndarray]:
    rows = np.asarray(row_ids, dtype=int)
    changes = np.sort(np.asarray(change_rows, dtype=int))
    if changes.size == 0:
        near = np.zeros(rows.size, dtype=bool)
        post = np.zeros(rows.size, dtype=bool)
    else:
        insertion = np.searchsorted(changes, rows)
        left_idx = np.clip(insertion - 1, 0, changes.size - 1)
        right_idx = np.clip(insertion, 0, changes.size - 1)
        distance = np.minimum(np.abs(rows - changes[left_idx]), np.abs(rows - changes[right_idx]))
        near = distance <= window
        previous = changes[left_idx]
        lag = rows - previous
        post = (lag >= 0) & (lag < post_k)
    return {
        "all_test": np.ones(rows.size, dtype=bool),
        "near_break": near,
        "away_from_break": ~near,
        "first_k_after_break": post,
    }


def assert_finite_positive(*arrays: np.ndarray) -> None:
    for values in arrays:
        array = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(array)):
            raise AssertionError("Forecast contains non-finite values")
        if not np.all(array > 0):
            raise AssertionError("Forecast contains non-positive values")

