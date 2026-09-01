from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .config import REGIME_NAMES


GMM_FEATURES = ["log_volume", "mean_return", "segment_length", "mean_bv"]


@dataclass
class SegmentRegimeModel:
    random_state: int = 42
    n_components: int = 4
    n_init: int = 20
    reg_covar: float = 1e-6

    scaler_: StandardScaler | None = None
    gmm_: GaussianMixture | None = None
    component_to_regime_: dict[int, int] | None = None

    def fit(self, segment_df: pd.DataFrame) -> "SegmentRegimeModel":
        clean = finite_gmm_segments(segment_df)
        if len(clean) < self.n_components:
            raise ValueError(
                f"Need at least {self.n_components} finite training segments for GMM, got {len(clean)}"
            )

        x = clean[GMM_FEATURES].to_numpy(dtype=float)
        self.scaler_ = StandardScaler()
        x_scaled = self.scaler_.fit_transform(x)
        self.gmm_ = GaussianMixture(
            n_components=self.n_components,
            random_state=self.random_state,
            n_init=self.n_init,
            reg_covar=self.reg_covar,
        )
        self.gmm_.fit(x_scaled)

        components = self.gmm_.predict(x_scaled)
        component_bv = (
            pd.DataFrame({"component": components, "mean_bv": clean["mean_bv"].to_numpy(dtype=float)})
            .groupby("component")["mean_bv"]
            .mean()
        )
        ordered_components = list(component_bv.sort_values(kind="mergesort").index)
        self.component_to_regime_ = {int(component): rank for rank, component in enumerate(ordered_components)}
        return self

    def transform(self, segment_df: pd.DataFrame) -> pd.DataFrame:
        if self.scaler_ is None or self.gmm_ is None or self.component_to_regime_ is None:
            raise ValueError("SegmentRegimeModel must be fitted before transform")

        result = segment_df.copy()
        result["gmm_component"] = -1
        result["ordered_regime"] = -1
        result["regime_name"] = "unknown"
        result["posterior_probability"] = np.nan
        for name in REGIME_NAMES.values():
            result[f"posterior_{name}"] = np.nan

        mask = finite_gmm_mask(result)
        if not mask.any():
            return result

        x_scaled = self.scaler_.transform(result.loc[mask, GMM_FEATURES].to_numpy(dtype=float))
        components = self.gmm_.predict(x_scaled).astype(int)
        posterior = self.gmm_.predict_proba(x_scaled)

        regimes = np.array([self.component_to_regime_.get(int(component), -1) for component in components], dtype=int)
        result.loc[mask, "gmm_component"] = components
        result.loc[mask, "ordered_regime"] = regimes
        result.loc[mask, "regime_name"] = [REGIME_NAMES.get(int(regime), "unknown") for regime in regimes]
        result.loc[mask, "posterior_probability"] = posterior.max(axis=1)

        for component, regime in self.component_to_regime_.items():
            if component >= posterior.shape[1]:
                continue
            result.loc[mask, f"posterior_{REGIME_NAMES[regime]}"] = posterior[:, component]
        return result


def finite_gmm_mask(segment_df: pd.DataFrame) -> pd.Series:
    return np.isfinite(segment_df[GMM_FEATURES].to_numpy(dtype=float)).all(axis=1)


def finite_gmm_segments(segment_df: pd.DataFrame) -> pd.DataFrame:
    return segment_df.loc[finite_gmm_mask(segment_df)].copy()


def fit_fold_regime_model(
    segment_df: pd.DataFrame,
    train_info_end: int,
    random_state: int,
) -> tuple[SegmentRegimeModel, pd.DataFrame]:
    train_segments = segment_df.loc[segment_df["segment_end"] <= train_info_end + 1].copy()
    model = SegmentRegimeModel(random_state=random_state).fit(train_segments)
    labels = model.transform(segment_df)
    return model, labels

