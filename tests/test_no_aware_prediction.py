"""No-aware protocol checks; no CatBoost/LogReg fitting or real-data runs."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from src.prediction import baseline_train_classification as training
from src.publication.placebo import trading_times
from utils.data import PurgedCV
from utils.utils import ThresholdTuner, calculate_returns


def raw_frame(n=2000):
    rng = np.random.default_rng(11)
    close = 20 * np.exp(np.cumsum(rng.normal(0, .001, n)))
    opening = np.r_[20., close[:-1]]
    return pd.DataFrame({"time": trading_times(n, "2024-01-02"), "open": opening,
                         "close": close, "high": np.maximum(opening, close) + .01,
                         "low": np.minimum(opening, close) - .01, "volume": 1000.})


def test_no_aware_predictors_and_selection_do_not_depend_on_cp_or_at():
    frame = training.add_cp_target(calculate_returns(raw_frame()), np.arange(270, 1900, 31))
    altered = frame.copy()
    altered["cp"] = 1 - frame.cp
    altered["can_cp"] = 1 - frame.can_cp
    first, _, _ = training.prepare_prediction_dataset(frame, 5, training.EXCLUDED_FEATURES, True)
    second, _, _ = training.prepare_prediction_dataset(altered, 5, training.EXCLUDED_FEATURES, True)
    assert len(first.available_features) == 141
    assert not {"cp", "cp_last_5", "cp_last_10", "can_cp"}.intersection(first.available_features)
    pd.testing.assert_frame_equal(first.data[first.available_features], second.data[second.available_features])
    aware, _, _ = training.prepare_prediction_dataset(frame, 5, training.EXCLUDED_FEATURES)
    assert len(aware.available_features) == 143
    for train, test in PurgedCV(5, 5, first):
        for subset in (train, test):
            with patch.object(training, "target_can_cp", side_effect=AssertionError("A_t consulted")):
                assert training.prediction_eligibility(first, subset, no_aware=True).all()


class FixedProbabilityClassifier(BaseEstimator, ClassifierMixin):
    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return np.tile([.3, .7], (len(X), 1))


@pytest.mark.parametrize("name", ["logreg_no_aware", "catboost_no_aware"])
def test_no_aware_oof_and_metrics_keep_rows_with_at_zero(tmp_path, name):
    raw = raw_frame()
    points = np.arange(270, 1900, 31)
    frame = training.add_cp_target(calculate_returns(raw.copy()), points)
    frame["can_cp"] = 0  # Would eliminate all training/evaluation in the aware path.
    args = SimpleNamespace(model=name, lags=5, k_folds=5,
                           excluded_features=training.EXCLUDED_FEATURES,
                           catboost_best_params_file=str(tmp_path / "params.json"))
    with patch.object(training, "load_change_points", return_value=(points, tmp_path / "cp.npy")), \
         patch.object(training, "add_cp_target", return_value=frame), \
         patch.object(training, "load_catboost_best_params", return_value=({"depth": 4}, {})), \
         patch.object(training, "make_model", return_value=FixedProbabilityClassifier()), \
         patch.object(training, "target_can_cp", side_effect=AssertionError("A_t consulted")), \
         patch.object(training, "ThresholdTuner", side_effect=lambda: ThresholdTuner(n_thresholds=3)):
        result = training.run_for_df_index(args, tmp_path, 1, tmp_path / "models",
                                           {0: raw}, 0, "cp.npy", True)
    predictions = pd.read_csv(tmp_path / f"{name}_train_classification_predictions_df_0_0001.csv")
    assert predictions.can_cp.eq(0).all()
    assert predictions.evaluation_mask.eq(1).all()
    np.testing.assert_allclose(predictions.predicted_proba, .7)
    assert predictions.fold.nunique() == 4
    assert set(result.model) == {name, f"{name}_tuned"}
    assert result.set_index("model").loc[name, "recall"] == 1.
    assert result.set_index("model").loc[name, "fpr"] == 1.


def test_no_aware_model_factory_preserves_estimator_parameters():
    for family in ("logreg", "catboost"):
        assert training.make_model(family).get_params() == training.make_model(family + "_no_aware").get_params()
