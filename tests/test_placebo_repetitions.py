"""No-aware placebo and durable repetition outputs, without full experiments."""

from copy import deepcopy
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from src.publication import placebo
from src.publication.data import load_config
from src.prediction.baseline_train_classification import add_cp_target
from utils.utils import ThresholdTuner, calculate_returns


class FixedClassifier(BaseEstimator, ClassifierMixin):
    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return np.tile([.3, .7], (len(X), 1))


def small_config():
    config = deepcopy(load_config())
    config["cp_k_max"] = 3
    config["placebo"].update(n_observations=2000, substeps=2)
    config["placebo"]["before"]["sigma"] = .001
    config["placebo"]["after"]["sigma"] = .002
    return config


def test_only_model_selection_changes_and_seeds_are_reproducible():
    original = load_config()
    snapshot = deepcopy(original)
    effective = placebo.no_aware_config(original)
    assert original == snapshot
    assert effective["placebo"]["prediction"]["models"] == list(placebo.NO_AWARE_MODELS)
    effective["placebo"]["prediction"]["models"] = original["placebo"]["prediction"]["models"]
    assert effective == original
    seeds = placebo.simulation_seeds(original["placebo"]["seed"], 4)
    assert len(set(seeds)) == 4
    assert seeds == placebo.simulation_seeds(original["placebo"]["seed"], 4)
    assert seeds[:2] == placebo.simulation_seeds(original["placebo"]["seed"], 2)


def test_no_aware_training_without_at_and_with_fold_checkpoints(tmp_path):
    cfg = placebo.no_aware_config(small_config())
    raw, _ = placebo.simulate_jump_diffusion(cfg["placebo"])
    frame = add_cp_target(calculate_returns(raw), np.arange(270, 1900, 31))
    frame["can_cp"] = 0
    with patch.object(placebo, "make_model", return_value=FixedClassifier()), \
         patch.object(placebo, "target_can_cp", side_effect=AssertionError("A_t consulted")), \
         patch.object(placebo, "ThresholdTuner", side_effect=lambda: ThresholdTuner(n_thresholds=3)):
        result = placebo.train_prediction_models(frame, cfg["placebo"]["prediction"],
                                                 checkpoint_dir=tmp_path, progress=None)
    assert len(result.features) == 141
    assert not any(name.startswith("cp_") for name in result.features)
    assert result.predictions.evaluation_mask.eq(1).all()
    np.testing.assert_allclose(result.predictions.predicted_proba, .7)
    assert set(result.metrics.model) == {*placebo.NO_AWARE_MODELS,
                                        *(name + "_tuned" for name in placebo.NO_AWARE_MODELS)}
    assert result.metrics.recall.eq(1).all()
    checkpoint = pd.read_csv(tmp_path / "tables/classification_metrics_by_fold.csv")
    assert len(checkpoint) == 8  # Four folds, two models; before pooled tuning.
    assert len(pd.read_csv(tmp_path / "oof_predictions.csv")) == len(result.predictions)


def stub_result():
    metrics = pd.DataFrame([dict(model=name, **{metric: .5 for metric in placebo.METRICS})
                            for name in [*placebo.NO_AWARE_MODELS,
                                         *(x + "_tuned" for x in placebo.NO_AWARE_MODELS)]])
    return placebo.PredictionResult(metrics, metrics.assign(fold=1),
                                    pd.DataFrame({"predicted_proba": [.5], "cp": [0]}),
                                    pd.DataFrame({"threshold": [.5]}),
                                    pd.DataFrame({"fold": [1]}), ["hour"])


def test_repetitions_restart_pipeline_and_preserve_parameters(tmp_path):
    config = small_config()
    original = deepcopy(config)
    results = []
    seeds = placebo.simulation_seeds(config["placebo"]["seed"], 2)
    with patch.object(placebo, "simulate_jump_diffusion", wraps=placebo.simulate_jump_diffusion) as simulate, \
         patch.object(placebo, "detect_breaks", wraps=placebo.detect_breaks) as detect, \
         patch.object(placebo, "train_prediction_models", side_effect=lambda *a, **kw: stub_result()) as train:
        for i, seed in enumerate(seeds):
            directory = tmp_path / str(i)
            result, _ = placebo.run_placebo_simulation(config, directory, seed, progress=None)
            results.append(result.metrics.assign(simulation=i, seed=seed))
            saved = json.loads((directory / "config.json").read_text())
            saved["placebo"]["seed"] = original["placebo"]["seed"]
            assert saved == placebo.no_aware_config(original)
            assert json.loads((directory / "status.json").read_text())["status"] == "complete"
            assert (directory / "tables/classification_metrics.csv").is_file()
            assert (directory / "tables/detection_summary.csv").is_file()
        assert simulate.call_count == detect.call_count == train.call_count == 2
    assert config == original
    assert (tmp_path / "0/synthetic_ohlcv.csv").read_bytes() != (tmp_path / "1/synthetic_ohlcv.csv").read_bytes()
    combined = pd.concat(results, ignore_index=True)
    # Undefined AUC is counted explicitly, not silently treated as zero.
    combined.loc[0, "roc_auc"] = np.nan
    summary = placebo.save_simulation_summary(combined, tmp_path)
    row = summary.query("model == 'catboost_no_aware' and metric == 'roc_auc'").iloc[0]
    assert row.n_valid == 1 and row.n_simulations == 2 and row["mean"] == .5
    assert (tmp_path / "final_metrics_summary.tex").is_file()


def test_failed_repetition_keeps_inputs_and_partial_metrics(tmp_path):
    def fail_training(*args, **kwargs):
        placebo.checkpoint_csv(pd.DataFrame({"fold": [1], "f1": [.2]}),
                               kwargs["checkpoint_dir"] / "tables/classification_metrics_by_fold.csv")
        raise RuntimeError("intentional failure after first fit")

    directory = tmp_path / "failed"
    with patch.object(placebo, "train_prediction_models", side_effect=fail_training):
        with pytest.raises(RuntimeError, match="intentional"):
            placebo.run_placebo_simulation(small_config(), directory, 123, progress=None)
    status = json.loads((directory / "status.json").read_text())
    assert status["status"] == "failed" and status["stage"] == "training"
    assert (directory / "synthetic_ohlcv.csv").is_file()
    assert (directory / "tables/classification_metrics_by_fold.csv").is_file()
