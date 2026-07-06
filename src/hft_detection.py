import time
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm

try:
    from sklearn.base import BaseEstimator
except ModuleNotFoundError:  # Keep the detector usable before requirements are installed.
    class BaseEstimator:  # type: ignore[no-redef]
        pass


def _as_1d_float_array(x: Sequence[float]) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    if values.ndim != 1:
        raise ValueError("x must be a 1d series")
    if values.size == 0:
        raise ValueError("x must contain at least one observation")
    if not np.all(np.isfinite(values)):
        raise ValueError("x must contain only finite values")
    return values


def _segment_sse(prefix_sum: np.ndarray, prefix_sq_sum: np.ndarray, start: int, end: int) -> float:
    n_obs = end - start
    if n_obs <= 0:
        return np.inf

    total = prefix_sum[end] - prefix_sum[start]
    total_sq = prefix_sq_sum[end] - prefix_sq_sum[start]
    return float(total_sq - total * total / n_obs)


def _piecewise_mean(values: np.ndarray, change_points: Iterable[int]) -> np.ndarray:
    fitted = np.empty_like(values, dtype=float)
    boundaries = [0, *sorted(set(int(cp) for cp in change_points)), values.size]

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        fitted[start:end] = values[start:end].mean()

    return fitted


class HFTDetector(BaseEstimator):
    """LSTV* high-frequency volatility change-point detector.

    The implementation follows the two-step procedure from Balabhadra et al.:
    an LSTV/LARS candidate generation step followed by reduced dynamic
    programming and model selection via J(k + 1) / J(k) >= 1 - xi.

    Change points are returned as 0-based split indices: a change point ``c``
    means that a new segment starts at ``x[c]``.
    """

    def __init__(self, k_max: int = 10, xi: float = 0.03, min_size: int = 1, verbose: int = 0):
        super().__init__()

        if k_max < 0:
            raise ValueError("k_max must be non-negative")
        if not 0 < xi < 1:
            raise ValueError("xi must be between 0 and 1")
        if min_size < 1:
            raise ValueError("min_size must be a positive integer")
        if verbose < 0:
            raise ValueError("verbose must be non-negative")

        self.k_max = k_max
        self.xi = xi
        self.min_size = min_size
        self.verbose = verbose

        self.cp: List[int] = []
        self.candidates_: List[int] = []
        self.lars_alphas_: List[float] = []
        self.objectives_: List[float] = []
        self.fitted_: Optional[np.ndarray] = None
        self.selected_k_: int = 0

    def fit(self, x):
        # x is the volatility proxy series theta in the paper. For RV-based
        # detection, pass squared returns; for BV-based detection, pass BV
        # increments.
        values = _as_1d_float_array(x)
        if values.size < 2 * self.min_size:
            self.cp = []
            self.candidates_ = []
            self.lars_alphas_ = []
            self.objectives_ = []
            self.fitted_ = np.full_like(values, values.mean(), dtype=float)
            self.selected_k_ = 0
            return self

        candidates, alphas = self._lstv_candidates(values)
        change_points, objectives, selected_k = self._reduced_dynamic_programming(values, candidates)

        self.cp = change_points
        self.candidates_ = candidates
        self.lars_alphas_ = alphas
        self.objectives_ = objectives
        self.selected_k_ = selected_k
        self.fitted_ = _piecewise_mean(values, self.cp)

        return self

    def predict(self, x):
        _as_1d_float_array(x)
        return self.cp

    def fit_predict(self, x):
        return self.fit(x).predict(x)

    def transform(self, x):
        values = _as_1d_float_array(x)
        if not self.cp:
            return np.full_like(values, values.mean(), dtype=float)
        return _piecewise_mean(values, self.cp)

    def _lstv_candidates(self, values: np.ndarray) -> Tuple[List[int], List[float]]:
        n_obs = values.size
        max_candidates = min(self.k_max, n_obs // self.min_size - 1)
        if max_candidates <= 0:
            return [], []

        eligible = np.arange(self.min_size, n_obs - self.min_size + 1, dtype=int)
        if eligible.size == 0:
            return [], []

        active: List[int] = []
        alphas: List[float] = []
        fitted = np.full(n_obs, values.mean(), dtype=float)
        beta = np.zeros(0, dtype=float)

        for _ in tqdm(range(max_candidates), disable=not self.verbose):
            residual = values - fitted
            correlations = self._step_correlations(residual, eligible)
            if active:
                active_mask = np.isin(eligible, np.asarray(active, dtype=int))
                correlations[active_mask] = 0.0

            max_idx = int(np.argmax(np.abs(correlations)))
            next_cp = int(eligible[max_idx])
            max_correlation = float(abs(correlations[max_idx]))
            if max_correlation <= np.finfo(float).eps:
                break

            active.append(next_cp)
            beta = np.pad(beta, (0, 1))
            active_arr = np.asarray(active, dtype=int)
            signs = np.sign(self._step_correlations(residual, active_arr))
            signs[signs == 0.0] = 1.0

            gram = self._step_gram(active_arr, n_obs)
            gram_inv_signs = np.linalg.pinv(gram) @ signs
            normalization = float(signs @ gram_inv_signs)
            if normalization <= np.finfo(float).eps:
                break

            active_correlation = 1.0 / np.sqrt(normalization)
            weights = active_correlation * gram_inv_signs
            direction = self._step_linear_combination(active_arr, weights, n_obs)
            direction_correlations = self._step_correlations(direction, eligible)

            gamma = self._lars_step_size(
                correlations=self._step_correlations(residual, eligible),
                direction_correlations=direction_correlations,
                max_correlation=max_correlation,
                active_correlation=active_correlation,
                active_points=active_arr,
                eligible_points=eligible,
            )
            if not np.isfinite(gamma) or gamma <= np.finfo(float).eps:
                break

            beta = beta + gamma * weights
            fitted = np.full(n_obs, values.mean(), dtype=float)
            fitted += self._step_linear_combination(active_arr, beta, n_obs)
            alphas.append(max_correlation)

        return sorted(active), alphas

    @staticmethod
    def _step_correlations(values: np.ndarray, points: np.ndarray) -> np.ndarray:
        suffix_sum = np.cumsum(values[::-1])[::-1]
        return suffix_sum[points]

    @staticmethod
    def _step_gram(points: np.ndarray, n_obs: int) -> np.ndarray:
        return n_obs - np.maximum(points[:, None], points[None, :])

    @staticmethod
    def _step_linear_combination(points: np.ndarray, weights: np.ndarray, n_obs: int) -> np.ndarray:
        values = np.zeros(n_obs, dtype=float)
        for point, weight in zip(points, weights):
            values[point:] += weight
        return values

    @staticmethod
    def _lars_step_size(
        correlations: np.ndarray,
        direction_correlations: np.ndarray,
        max_correlation: float,
        active_correlation: float,
        active_points: np.ndarray,
        eligible_points: np.ndarray,
    ) -> float:
        active_mask = np.isin(eligible_points, active_points)
        inactive_mask = ~active_mask
        if not np.any(inactive_mask):
            return active_correlation

        inactive_correlations = correlations[inactive_mask]
        inactive_direction_correlations = direction_correlations[inactive_mask]
        candidates = []

        with np.errstate(divide="ignore", invalid="ignore"):
            candidates.append(
                (max_correlation - inactive_correlations)
                / (active_correlation - inactive_direction_correlations)
            )
            candidates.append(
                (max_correlation + inactive_correlations)
                / (active_correlation + inactive_direction_correlations)
            )

        steps = np.concatenate(candidates)
        steps = steps[np.isfinite(steps) & (steps > np.finfo(float).eps)]
        if steps.size == 0:
            return active_correlation

        return float(np.min(steps))

    def _reduced_dynamic_programming(
        self,
        values: np.ndarray,
        candidates: Sequence[int],
    ) -> Tuple[List[int], List[float], int]:
        n_obs = values.size
        candidates = sorted(set(int(cp) for cp in candidates if 0 < cp < n_obs))

        if not candidates or self.k_max == 0:
            objective = float(np.sum((values - values.mean()) ** 2))
            return [], [objective], 0

        boundaries = np.asarray([0, *candidates, n_obs], dtype=int)
        n_boundaries = boundaries.size
        max_k = min(self.k_max, len(candidates))
        total_transitions = self._estimate_rdp_transitions(n_boundaries, max_k)
        started_at = time.perf_counter()

        if self.verbose:
            print(
                "rDP: "
                f"candidates={len(candidates)}, max_k={max_k}, "
                f"boundaries={n_boundaries}, transitions~{total_transitions:,}"
            )

        prefix_sum = np.concatenate(([0.0], np.cumsum(values)))
        prefix_sq_sum = np.concatenate(([0.0], np.cumsum(values * values)))
        cost = np.full((n_boundaries, n_boundaries), np.inf, dtype=float)
        for start_idx in range(n_boundaries - 1):
            for end_idx in range(start_idx + 1, n_boundaries):
                start = int(boundaries[start_idx])
                end = int(boundaries[end_idx])
                if end - start >= self.min_size:
                    cost[start_idx, end_idx] = _segment_sse(prefix_sum, prefix_sq_sum, start, end)

        objectives: List[float] = []
        best_paths: List[List[int]] = []
        max_segments = max_k + 1
        dp = np.full((max_segments + 1, n_boundaries), np.inf, dtype=float)
        prev = np.full((max_segments + 1, n_boundaries), -1, dtype=int)
        dp[0, 0] = 0.0
        selected_k: Optional[int] = None

        for segments in range(1, max_segments + 1):
            k = segments - 1
            for end_idx in range(1, n_boundaries):
                for start_idx in range(segments - 1, end_idx):
                    candidate_cost = dp[segments - 1, start_idx] + cost[start_idx, end_idx]
                    if candidate_cost < dp[segments, end_idx]:
                        dp[segments, end_idx] = candidate_cost
                        prev[segments, end_idx] = start_idx

            objectives.append(float(dp[segments, n_boundaries - 1]))
            best_paths.append(self._backtrack_path(prev, boundaries, segments))
            self._print_rdp_progress(k, max_k, objectives, started_at)

            selected_k = self._select_if_rdp_should_stop(objectives)
            if selected_k is not None:
                if self.verbose:
                    print(f"rDP: stopping early after k={k}, selected_k={selected_k}")
                break

        if selected_k is None:
            selected_k = self._select_number_of_change_points(objectives)
        if self.verbose:
            elapsed = time.perf_counter() - started_at
            print(f"rDP: selected_k={selected_k}, elapsed={elapsed:.2f}s")
        return best_paths[selected_k], objectives, selected_k

    @staticmethod
    def _estimate_rdp_transitions(n_boundaries: int, max_k: int) -> int:
        transitions = 0
        for segments in range(1, max_k + 2):
            for end_idx in range(1, n_boundaries):
                transitions += max(0, end_idx - (segments - 1))
        return transitions

    def _print_rdp_progress(
        self,
        k: int,
        max_k: int,
        objectives: Sequence[float],
        started_at: float,
    ) -> None:
        if not self.verbose:
            return

        elapsed = time.perf_counter() - started_at
        completed = k + 1
        total = max_k + 1
        eta = elapsed / completed * (total - completed) if completed else 0.0
        message = f"rDP: k={k}/{max_k} done, elapsed={elapsed:.2f}s, eta~{eta:.2f}s"

        if self.verbose >= 2:
            objective = objectives[-1]
            objective_text = f"{objective:.6g}" if np.isfinite(objective) else "inf"
            message += f", J(k)={objective_text}"
            if len(objectives) >= 2 and np.isfinite(objectives[-1]) and np.isfinite(objectives[-2]):
                if objectives[-2] != 0:
                    message += f", ratio={objectives[-1] / objectives[-2]:.6g}"

        print(message)

    def _select_number_of_change_points(self, objectives: Sequence[float]) -> int:
        if len(objectives) <= 1:
            return 0

        finite_indices = [idx for idx, value in enumerate(objectives) if np.isfinite(value)]
        if not finite_indices:
            return 0

        # The paper starts the ratio criterion at k >= 1. Fall back to the
        # largest candidate count if every additional point still improves
        # more than the xi threshold.
        for k in range(1, len(objectives) - 1):
            if not np.isfinite(objectives[k]) or not np.isfinite(objectives[k + 1]):
                continue
            if objectives[k] <= 0:
                return k
            ratio = objectives[k + 1] / objectives[k]
            if ratio >= 1.0 - self.xi:
                return k

        return finite_indices[-1]

    def _select_if_rdp_should_stop(self, objectives: Sequence[float]) -> Optional[int]:
        current_k = len(objectives) - 1
        current_objective = objectives[-1]

        if not np.isfinite(current_objective):
            finite_indices = [idx for idx, value in enumerate(objectives[:-1]) if np.isfinite(value)]
            return finite_indices[-1] if finite_indices else 0

        previous_k = current_k - 1
        if previous_k < 1:
            return None

        previous_objective = objectives[previous_k]
        if not np.isfinite(previous_objective):
            finite_indices = [idx for idx, value in enumerate(objectives[:previous_k]) if np.isfinite(value)]
            return finite_indices[-1] if finite_indices else 0

        if previous_objective <= 0:
            return previous_k

        ratio = current_objective / previous_objective
        if ratio >= 1.0 - self.xi:
            return previous_k

        return None

    @staticmethod
    def _backtrack_path(prev: np.ndarray, boundaries: np.ndarray, segments: int) -> List[int]:
        end_idx = boundaries.size - 1
        selected_boundaries: List[int] = []

        for segment in range(segments, 0, -1):
            start_idx = int(prev[segment, end_idx])
            if start_idx <= 0:
                break
            selected_boundaries.append(int(boundaries[start_idx]))
            end_idx = start_idx

        return sorted(selected_boundaries)
