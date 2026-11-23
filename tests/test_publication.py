"""Regression checks for scientific quantities used in the publication notebooks."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.publication.analysis import hawkes_history, summarize_cpi
from src.publication.clustering import (
    intraday_segment_starts, normalized_profiles, rank_components, regime_summary,
    run_clustering, transition_tables,
)
from src.publication.data import REGIMES, Stock, load_config, segment_features, validate_change_points


def test_bv_split_alignment_and_full_coverage():
    frame = pd.DataFrame({"time": pd.date_range("2024-01-01 09:30", periods=11, freq="min"),
                          "bv": [np.nan]+[1.]*5+[9.]*5, "log_returns": 0., "log_volume": 2.})
    stock = Stock("A", 0, frame, np.array([5]), None, None)
    segments = segment_features(stock)
    assert segments.start.tolist() == [0, 6]
    assert segments.end.tolist() == [6, 11]
    assert segments.mean_bv.tolist() == [1., 9.]
    assert segments.len_segment.sum() == len(frame)


@pytest.mark.parametrize("points", [[6, 5], [5, 5], [0], [10], [5.5], [2]])
def test_reject_invalid_cached_splits(points):
    with pytest.raises(ValueError):
        validate_change_points(np.asarray(points), 10, 5)


def test_component_numbers_do_not_determine_semantics():
    model = SimpleNamespace(predict=lambda _: np.array([2, 0, 3, 1]))
    _, mapping = rank_components(model, None, [1., 2., 3., 4.])
    assert mapping == {2: 0, 0: 1, 3: 2, 1: 3}
    model.predict = lambda _: np.array([0, 0, 1, 2])
    with pytest.raises(ValueError, match="unoccupied"):
        rank_components(model, None, [1., 2., 3., 4.])


def test_gmm_final_pass_follows_all_searches():
    rng = np.random.default_rng(4)
    samples = np.concatenate([rng.normal([i*4, i, i*2, i*30+20], .1, size=(12, 4)) for i in range(4)])
    segments = pd.DataFrame(samples, columns=["mean_bv", "mean_log_returns", "log_volume", "len_segment"])
    segments["ticker"] = "A"
    config = load_config() | {"max_components": 5, "n_init": 2}
    from src.publication.clustering import fit_gmm
    with patch("src.publication.clustering.segment_features", side_effect=lambda _: segments.copy()), \
         patch("src.publication.clustering.fit_gmm", wraps=fit_gmm) as fitted:
        result = run_clustering({"A": None, "B": None}, config, progress=None)
    assert [call.args[1] for call in fitted.call_args_list] == [1, 2, 3, 4, 5]*2+[4, 4]
    assert result.selection.groupby("ticker").selected.sum().eq(1).all()
    assert result.segments.regime_code.nunique() == 4
    np.testing.assert_allclose(result.segments[[f"probability_{i}" for i in range(4)]].sum(axis=1), 1)
    for ticker in ("A", "B"):
        assert result.models[ticker]["selected"] is not result.models[ticker]["final"]
    np.testing.assert_allclose(result.selection.icl, result.selection.bic+2*result.selection.entropy)


def test_transitions_never_cross_stock_boundaries():
    segments = pd.DataFrame({"ticker": ["A", "A", "B", "B"], "start": [0, 5, 0, 5],
                             "regime_code": [0, 1, 2, 3]})
    counts, probabilities = transition_tables(segments)
    assert counts.to_numpy().sum() == 2
    assert counts.iloc[1, 2] == 0
    assert probabilities.iloc[0, 1] == 1
    assert probabilities.iloc[1].isna().all()


def test_intraday_denominator_counts_starts_not_minutes():
    frame = pd.DataFrame({"ticker": ["A"]*4, "start_time": pd.to_datetime([
        "2024-01-01 09:30", "2024-01-01 09:31", "2024-01-01 09:32", "2024-01-01 10:01"]),
        "regime": pd.Categorical([REGIMES[0], REGIMES[1], REGIMES[1], REGIMES[3]], REGIMES, ordered=True),
        "len_segment": [500, 5, 5, 100]})
    shares, table = intraday_segment_starts(frame)
    assert table.iloc[0, 0] == pytest.approx(100/3)
    assert table.iloc[0, 1] == pytest.approx(200/3)
    assert table.iloc[1, 3] == 100
    assert table.iloc[2].isna().all()
    assert shares.groupby(["ticker", "interval"], observed=True).share_pct.sum().iloc[0] == pytest.approx(100)


def test_time_share_and_signed_profile():
    segments = pd.DataFrame({"ticker": ["A"]*4, "segment": range(4), "regime": REGIMES,
                             "len_segment": [70, 20, 8, 2], "mean_log_returns": [-2., 0., 1., 2.],
                             "log_volume": [1., 2., 3., 4.], "mean_bv": [1., 2., 3., 4.]})
    _, summary = regime_summary(segments)
    assert summary.time_share_pct.sum() == 100
    assert summary.loc["Background", "time_share_pct"] == 70
    normalized = normalized_profiles(segments)
    assert normalized.loc["Normal", "mean_log_returns"] == .5
    assert normalized.loc["Background", "mean_log_returns"] == 0
    assert normalized.loc["Stress", "mean_log_returns"] == 1


def test_hawkes_uses_strictly_past_events():
    history = hawkes_history([1, 0, 1, 0], .2)
    np.testing.assert_allclose(history, [0, np.exp(-.2), np.exp(-.4), np.exp(-.6)+np.exp(-.2)])


def test_cpi_weights_and_standard_error():
    folds = pd.DataFrame({"df_index": [0, 0], "fold": [1, 2], "feature": ["x", "x"],
                          "n_test": [10, 30], "cpi": [1., 3.], "se": [.1, .2]})
    summary = summarize_cpi(folds).iloc[0]
    assert summary.cpi_mean == 2.5
    assert summary.se_weighted == pytest.approx(np.sqrt((.25*.1)**2+(.75*.2)**2))
    assert 1 < summary.df_satterthwaite < 40
