"""Scientific alignment and historical-protocol parity for the placebo."""

from copy import deepcopy

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.publication.data import load_config
from src.publication.placebo import (
    detect_breaks, simulate_jump_diffusion, train_prediction_models,
)
from src.prediction.baseline_train_classification import (
    add_cp_target, exclude_features, make_model, subset_to_numpy, target_can_cp,
)
from utils.data import Data, PurgedCV
from utils.utils import calculate_returns


def settings(n=1200):
    result = deepcopy(load_config()["placebo"])
    result["n_observations"] = n
    return result


def test_simulation_reproducible_ohlcv_and_return_alignment():
    cfg = settings()
    raw, truth = simulate_jump_diffusion(cfg)
    raw2, truth2 = simulate_jump_diffusion(cfg)
    pd.testing.assert_frame_equal(raw, raw2)
    pd.testing.assert_frame_equal(truth, truth2)
    frame = calculate_returns(raw.copy())
    assert len(frame) == len(raw) == 1200
    assert frame.time.is_unique and frame.time.is_monotonic_increasing
    assert (raw.high >= raw[["open", "close"]].max(axis=1)).all()
    assert (raw.low <= raw[["open", "close"]].min(axis=1)).all()
    assert (raw.volume > 0).all()
    # Also checks session/day boundaries and the first bar, not just interior bars.
    np.testing.assert_allclose(frame.log_returns, truth.generated_return, atol=1e-12)


def test_event_clock_is_exogenous_and_has_no_minimum_spacing():
    cfg = settings()
    _, first = simulate_jump_diffusion(cfg)
    cfg["before"] = {"sigma": .003, "lambd": .8}
    cfg["after"] = {"sigma": .005, "lambd": .4}
    cfg["substeps"] = 3
    _, second = simulate_jump_diffusion(cfg)
    np.testing.assert_array_equal(first.true_cp, second.true_cp)
    cfg["break_probability"] = 1.
    _, truth = simulate_jump_diffusion(cfg)
    np.testing.assert_array_equal(truth.true_cp, [0] + [1] * (len(truth)-1))
    np.testing.assert_array_equal(truth.state, np.arange(len(truth)) % 2)
    cfg["break_probability"] = 0.
    _, truth = simulate_jump_diffusion(cfg)
    assert not truth.true_cp.any()
    assert truth.sigma.eq(cfg["before"]["sigma"]).all()


def test_compound_poisson_return_moments():
    cfg = settings(100_000)
    cfg.update(substeps=1, break_probability=0., mu=.0001, jump_mean=.001)
    _, truth = simulate_jump_diffusion(cfg)
    sigma, lambd = cfg["before"].values()
    mean = cfg["mu"] + lambd * cfg["jump_mean"]
    variance = sigma**2 + lambd * (cfg["jump_std"]**2 + cfg["jump_mean"]**2)
    assert abs(truth.generated_return.mean() - mean) < 5 * np.sqrt(variance / len(truth))
    assert abs(truth.generated_return.var() / variance - 1) < .08
    assert abs(truth.jump_count.mean() - lambd) < .002


def test_detector_uses_publication_bv_and_cp_offset():
    config = load_config() | {"cp_k_max": 15}
    raw, _ = simulate_jump_diffusion(settings(600))
    with threadpool_limits(limits=1):
        frame, bv, detector = detect_breaks(raw, config)
    expected = np.abs(frame.log_returns.to_numpy()[1:] * frame.log_returns.to_numpy()[:-1])
    np.testing.assert_allclose(bv, np.minimum(expected, np.quantile(expected, .999)))
    np.testing.assert_array_equal(np.flatnonzero(frame.cp), np.asarray(detector.cp, dtype=int) + 1)
    assert detector.k_max == 15 and detector.xi == .0001 and detector.min_size == 5


def test_training_matches_historical_features_splits_mask_and_naive():
    # The initial training block must extend beyond the first trading day:
    # historical lagged previous-day-price features are undefined on day one.
    cfg = settings(2000)
    raw, _ = simulate_jump_diffusion(cfg)
    frame = add_cp_target(calculate_returns(raw), np.arange(300, 1900, 37))
    training = cfg["prediction"] | {"models": ["constant", "naive"]}
    result = train_prediction_models(frame, training, progress=None)
    assert len(result.features) == 143
    assert not {"true_cp", "sigma", "lambd", "state", "jump_count"}.intersection(result.features)
    assert len(result.folds) == 4
    assert result.metrics.set_index("model").loc["constant", "f1"] == 0
    assert not result.predictions.duplicated(["model", "observation"]).any()
    dataset = Data(frame, lags=5, target_name="cp", h=1)
    exclude_features(dataset, training["excluded_features"])
    for fold, (train, test) in enumerate(PurgedCV(5, 5, dataset), 1):
        X_train, y_train = subset_to_numpy(train)
        X_test, y_test = subset_to_numpy(test)
        train_mask = np.isfinite(X_train).all(axis=1) & target_can_cp(dataset, train)
        test_mask = np.isfinite(X_test).all(axis=1)
        model = make_model("naive", feature_names=dataset.available_features)
        model.fit(X_train[train_mask], y_train[train_mask])
        eligible = target_can_cp(dataset, test)[test_mask]
        expected = np.where(eligible, model.predict_proba(X_test[test_mask])[:, 1], 0.)
        actual = result.predictions.query("model == 'naive' and fold == @fold")
        np.testing.assert_allclose(actual.predicted_proba, expected)
        np.testing.assert_array_equal(actual.cp, y_test[test_mask])
        np.testing.assert_array_equal(actual.cp, frame.cp.iloc[actual.observation])
        assert (result.folds.train_target_end < result.folds.test_target_start).all()
