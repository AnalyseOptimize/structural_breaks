from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np


ParamArray = np.ndarray


@dataclass(frozen=True)
class GARCHBounds:
    omega: Tuple[float, float]
    alpha: Tuple[float, float]
    beta: Tuple[float, float]
    stationarity_margin: float = 0.98


class GARCHSimulator:
    """Gaussian GARCH(1,1) simulator for amortized parameter inference."""

    def __init__(
        self,
        params_grid: Optional[Dict[str, Iterable[float]]] = None,
        bounds: Optional[GARCHBounds] = None,
        seed: Optional[int] = None,
        burn_in: int = 200,
    ):
        self.params_grid = params_grid
        self.bounds = bounds
        self.burn_in = burn_in
        self.rng = np.random.default_rng(seed)

        if self.params_grid is None and self.bounds is None:
            raise ValueError("Either params_grid or bounds must be provided")

    def sample_parameters(self, nsims: int) -> ParamArray:
        if self.params_grid is not None:
            return self._sample_from_grid(nsims)
        return self._sample_from_bounds(nsims)

    def simulate(
        self,
        nsteps: int,
        nsims: int,
        parameters: Optional[ParamArray] = None,
    ) -> Tuple[ParamArray, ParamArray]:
        """Simulate independent Gaussian GARCH(1,1) paths.

        Returns:
            simulations: array with shape (nsims, nsteps)
            parameters: array with shape (nsims, 3), columns omega, alpha, beta
        """
        if nsteps < 2:
            raise ValueError("nsteps must be at least 2")
        if nsims < 1:
            raise ValueError("nsims must be positive")

        params = self.sample_parameters(nsims) if parameters is None else np.asarray(parameters, dtype=float)
        if params.shape != (nsims, 3):
            raise ValueError(f"parameters must have shape ({nsims}, 3)")
        self._validate_stationarity(params)

        total_steps = nsteps + self.burn_in
        eps = np.zeros((nsims, total_steps), dtype=np.float32)
        sigma2 = np.zeros((nsims, total_steps), dtype=np.float32)

        omega, alpha, beta = params.T
        sigma2[:, 0] = omega / np.maximum(1.0 - alpha - beta, 1e-6)
        eps[:, 0] = np.sqrt(sigma2[:, 0]) * self.rng.standard_normal(nsims)

        innovations = self.rng.standard_normal((nsims, total_steps - 1))
        for t in range(1, total_steps):
            sigma2[:, t] = omega + alpha * eps[:, t - 1] ** 2 + beta * sigma2[:, t - 1]
            eps[:, t] = np.sqrt(np.maximum(sigma2[:, t], 1e-12)) * innovations[:, t - 1]

        return eps[:, self.burn_in :].astype(np.float32), params.astype(np.float32)

    def _sample_from_grid(self, nsims: int) -> ParamArray:
        required = ("omega", "alpha", "beta")
        for key in required:
            if key not in self.params_grid:
                raise ValueError(f"params_grid must contain {key}")

        columns = []
        for key in required:
            values = np.asarray(list(self.params_grid[key]), dtype=float)
            if values.size == 0:
                raise ValueError(f"params_grid[{key}] must not be empty")
            columns.append(self.rng.choice(values, size=nsims))

        params = np.column_stack(columns)
        stable = params[:, 1] + params[:, 2] < 1.0
        attempts = 0
        while not np.all(stable) and attempts < 100:
            n_bad = int((~stable).sum())
            for idx, key in enumerate(required):
                values = np.asarray(list(self.params_grid[key]), dtype=float)
                params[~stable, idx] = self.rng.choice(values, size=n_bad)
            stable = params[:, 1] + params[:, 2] < 1.0
            attempts += 1

        self._validate_stationarity(params)
        return params

    def _sample_from_bounds(self, nsims: int) -> ParamArray:
        assert self.bounds is not None
        omega = self.rng.uniform(*self.bounds.omega, size=nsims)
        alpha = self.rng.uniform(*self.bounds.alpha, size=nsims)

        beta_low, beta_high = self.bounds.beta
        beta_cap = np.minimum(beta_high, self.bounds.stationarity_margin - alpha)
        if np.any(beta_cap <= beta_low):
            raise ValueError("Parameter bounds make alpha + beta stationarity impossible")
        beta = self.rng.uniform(beta_low, beta_cap)

        return np.column_stack([omega, alpha, beta])

    @staticmethod
    def _validate_stationarity(params: ParamArray) -> None:
        if np.any(params[:, 0] <= 0):
            raise ValueError("omega must be positive")
        if np.any(params[:, 1:] < 0):
            raise ValueError("alpha and beta must be non-negative")
        if np.any(params[:, 1] + params[:, 2] >= 1.0):
            raise ValueError("GARCH(1,1) requires alpha + beta < 1")
