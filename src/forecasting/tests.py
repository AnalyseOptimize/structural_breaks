from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DIRECTION_MU_COLUMNS
from .evaluation import assert_oracle_forecast_identity
from .models import (
    ProbabilityAugmentedVolatilityRegressor,
    assert_positive_finite,
    assert_probability_rows,
    mixture_forecast,
    oracle_probabilities,
)
from .splits import ExpandingWindowSplit, assert_no_information_overlap
from .targets import assert_target_boundary_rules
from .thresholding import (
    assert_threshold_extremes,
    assert_thresholded_forecast_consistency,
    break_probability,
    select_qlike_threshold,
    thresholded_mixture_forecast,
)


def run_unit_assertions() -> None:
    assert_target_boundary_rules()

    probabilities = np.array([[0.2, 0.5, 0.3], [0.0, 1.0, 0.0]], dtype=float)
    assert_probability_rows(probabilities)
    features = pd.DataFrame({"feature_a": [10.0, 20.0], "feature_b": [1.0, 2.0]})
    augmented = ProbabilityAugmentedVolatilityRegressor._with_probabilities(features, probabilities)
    assert list(augmented.columns) == [
        "feature_a",
        "feature_b",
        "prob_downward_break",
        "prob_no_qualifying_break",
        "prob_upward_break",
    ]
    np.testing.assert_allclose(augmented.iloc[:, -3:].to_numpy(dtype=float), probabilities)

    mu = pd.DataFrame(
        {
            DIRECTION_MU_COLUMNS[-1]: [1.0, 1.5],
            DIRECTION_MU_COLUMNS[0]: [2.0, 2.5],
            DIRECTION_MU_COLUMNS[1]: [3.0, 3.5],
        }
    )
    pred = mixture_forecast(probabilities, mu)
    assert_positive_finite(pred, "synthetic mixture forecast")
    thresholded = thresholded_mixture_forecast(probabilities, mu, threshold=0.25)
    frame_threshold = pd.DataFrame(
        {
            "break_probability": break_probability(probabilities),
            "qlike_threshold": 0.25,
            "forecast_predictive_raw": pred,
            "forecast_no_qualifying_break": mu[DIRECTION_MU_COLUMNS[0]].to_numpy(dtype=float),
            "forecast_predictive_qlike": thresholded,
        }
    )
    assert_thresholded_forecast_consistency(frame_threshold)
    assert_threshold_extremes()
    threshold, curve = select_qlike_threshold(
        actual_v=np.array([2.0, 2.5]),
        probabilities=probabilities,
        mu_frame=mu,
        threshold_grid=np.linspace(0.0, 1.0, 201),
        epsilon=1e-12,
    )
    assert 0.0 <= threshold <= 1.0
    assert {"threshold", "validation_qlike", "warning_share"}.issubset(curve.columns)

    oracle = oracle_probabilities(np.array([-1, 1]))
    oracle_pred = mixture_forecast(oracle, mu)
    frame = pd.DataFrame(
        {
            "z_true": [-1, 1],
            "forecast_oracle": oracle_pred,
            **{column: mu[column].to_numpy(dtype=float) for column in mu.columns},
        }
    )
    assert_oracle_forecast_identity(frame)

    splitter = ExpandingWindowSplit(n_splits=5, max_lag=5, horizon=15)
    folds = list(splitter.split(1000))
    assert folds, "Expected at least one split"
    for fold in folds:
        assert_no_information_overlap(fold.train_idx, fold.test_idx, max_lag=5, horizon=15)


def main() -> None:
    run_unit_assertions()
    print("forecasting unit assertions passed")


if __name__ == "__main__":
    main()
