"""ICL search followed by a separate four-component fit for every stock."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, INTERVALS, REGIMES, export_table, segment_features, trading_interval


@dataclass
class ClusteringResult:
    segments: pd.DataFrame
    selection: pd.DataFrame
    models: dict
    scalers: dict


def fit_gmm(values, components, config):
    model = GaussianMixture(n_components=components, covariance_type=config["covariance_type"],
                            n_init=config["n_init"], max_iter=config["max_iter"],
                            reg_covar=config["reg_covar"], random_state=config["random_state"])
    model.fit(values)
    if not model.converged_:
        raise RuntimeError(f"GMM with {components} components did not converge")
    return model


def rank_components(model, values, segment_bv, regime_names=REGIMES):
    """Order occupied components by observed mean segment BV; never by raw label."""
    components = model.predict(values)
    occupied = np.unique(components)
    if len(occupied) != len(regime_names):
        raise ValueError("Final GMM has an unoccupied component; four observed regimes cannot be reported")
    means = pd.Series(np.asarray(segment_bv)).groupby(components).mean().sort_values(kind="stable")
    mapping = {int(component): rank for rank, component in enumerate(means.index)}
    return components, mapping


def run_clustering(stocks, config, progress=print):
    if config["final_components"] != 4:
        raise ValueError("The publication analysis requires exactly four final regimes")
    if config["max_components"] < 4:
        raise ValueError("The search must include at least four components")
    prepared, scalers, models, rows = {}, {}, {}, []
    # Complete the entire model-selection pass before fitting the final models.
    for ticker, stock in stocks.items():
        segments = segment_features(stock)
        if len(segments) < max(4, config["max_components"]):
            raise ValueError(f"Too few segments for {ticker}")
        scaler = StandardScaler().fit(segments[list(FEATURES)])
        values = scaler.transform(segments[list(FEATURES)])
        candidates, ticker_rows = {}, []
        for k in range(1, config["max_components"] + 1):
            model = fit_gmm(values, k, config)
            posterior = model.predict_proba(values)
            entropy = float(-xlogy(posterior, posterior).sum())
            bic = model.bic(values)
            ticker_rows.append(dict(ticker=ticker, k=k, bic=bic, entropy=entropy, icl=bic+2*entropy,
                                    converged=model.converged_, n_iter=model.n_iter_))
            candidates[k] = model
        best = min(ticker_rows, key=lambda row: row["icl"])["k"]
        for row in ticker_rows:
            row["selected"] = row["k"] == best
        segments["selected_component"] = candidates[best].predict(values)
        segments["selected_k"] = best
        prepared[ticker] = (segments, values)
        scalers[ticker] = scaler
        models[ticker] = {"selected": candidates[best]}
        rows.extend(ticker_rows)
        if progress:
            progress(f"ICL: {ticker}, K={best}")

    final_parts = []
    for ticker, (segments, values) in prepared.items():
        final = fit_gmm(values, config["final_components"], config)
        components, mapping = rank_components(final, values, segments.mean_bv)
        posterior = final.predict_proba(values)
        segments["component"] = components
        segments["regime_code"] = pd.Series(components).map(mapping).to_numpy()
        segments["regime"] = pd.Categorical.from_codes(segments.regime_code, REGIMES, ordered=True)
        segments["assignment_probability"] = posterior.max(axis=1)
        segments["assignment_entropy"] = -xlogy(posterior, posterior).sum(axis=1)
        for component, rank in mapping.items():
            segments[f"probability_{rank}"] = posterior[:, component]
        models[ticker].update(final=final, component_to_regime=mapping)
        final_parts.append(segments)
        if progress:
            progress(f"Final fit: {ticker}, K=4")
    return ClusteringResult(pd.concat(final_parts, ignore_index=True), pd.DataFrame(rows), models, scalers)


def export_clustering(result, directory):
    directory = Path(directory)
    export_table(result.selection, directory, "gmm_selection")
    # Posterior columns and both label sets make the refit auditable.
    directory.mkdir(parents=True, exist_ok=True)
    result.segments.to_csv(directory / "segments.csv", index=False)
    correspondence = result.segments.groupby(
        ["ticker", "selected_component", "regime"], observed=False
    ).size().rename("n_segments").reset_index()
    export_table(correspondence, directory, "selected_to_final")
    joblib.dump({"models": result.models, "scalers": result.scalers, "features": FEATURES,
                 "regimes": REGIMES}, directory / "gmm_models.joblib")
    for label, name in (("selected_component", "appendix_a_selected"), ("regime", "final_regime_features")):
        table = result.segments.groupby(["ticker", label], observed=True).agg(
            {"mean_bv": ["min", "mean", "max"], "mean_log_returns": ["min", "mean", "max"],
             "log_volume": ["min", "mean", "max"], "len_segment": ["mean", "median", "sum", "size"]})
        table.columns = ["_".join(column) for column in table.columns]
        export_table(table.reset_index(), directory, name)


def regime_summary(segments):
    by_stock = segments.groupby(["ticker", "regime"], observed=False).agg(
        trading_minutes=("len_segment", "sum"), median_length=("len_segment", "median"),
        median_bv=("mean_bv", "median"), median_log_volume=("log_volume", "median"),
        median_return=("mean_log_returns", "median"), n_segments=("segment", "size"))
    total = by_stock.trading_minutes.groupby(level="ticker").transform("sum")
    by_stock["time_share_pct"] = 100 * by_stock.trading_minutes / total
    summary = by_stock.groupby(level="regime", observed=False)[["time_share_pct", "median_length"]].median()
    return by_stock, summary.reindex(REGIMES)


def normalized_profiles(segments):
    by_stock = segments.groupby(["ticker", "regime"], observed=False)[
        ["len_segment", "log_volume", "mean_log_returns"]].median()
    normalized = by_stock.copy()
    for column in ("len_segment", "log_volume"):
        grouped = by_stock[column].groupby(level="ticker")
        lower = grouped.transform("min")
        span = grouped.transform("max") - lower
        normalized[column] = ((by_stock[column]-lower) / span.replace(0, np.nan)).fillna(.5)
    # Index-aligned arithmetic also works when regime labels are plain strings.
    scale = by_stock.mean_log_returns.abs().groupby(level="ticker").transform("max")
    normalized["mean_log_returns"] = (.5 + .5*by_stock.mean_log_returns/scale.replace(0, np.nan)).fillna(.5)
    return normalized.groupby(level="regime", observed=False).median().reindex(REGIMES)


def transition_tables(segments):
    counts = np.zeros((4, 4), dtype=int)
    for _, part in segments.groupby("ticker", sort=False):
        labels = part.sort_values("start").regime_code.to_numpy(dtype=int)
        np.add.at(counts, (labels[:-1], labels[1:]), 1)
    counts = pd.DataFrame(counts, index=REGIMES, columns=REGIMES)
    return counts, counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)


def intraday_segment_starts(segments):
    """Within each stock/interval: share of segment starts assigned to each regime."""
    frame = segments.copy()
    frame["interval"] = trading_interval(frame.start_time)
    counts = frame.groupby(["ticker", "interval", "regime"], observed=False).size()
    totals = counts.groupby(level=["ticker", "interval"]).transform("sum")
    shares = 100 * counts / totals.replace(0, np.nan)
    # No starts in an interval means missing evidence, not four zero shares.
    median = shares.groupby(level=["interval", "regime"], observed=False).median().unstack("regime")
    return shares.rename("share_pct").reset_index(), median.reindex(index=INTERVALS, columns=REGIMES)


def regime_panel(stocks, segments):
    columns = []
    for ticker, stock in stocks.items():
        part = segments.loc[segments.ticker.eq(ticker)].sort_values("start")
        labels = np.repeat(part.regime_code.to_numpy(), part.len_segment.to_numpy())
        if len(labels) != len(stock.frame):
            raise ValueError(f"Incomplete segment coverage for {ticker}")
        columns.append(pd.Series(labels, index=pd.DatetimeIndex(stock.frame.time), name=ticker))
    panel = pd.concat(columns, axis=1, join="inner").sort_index()
    if panel.empty:
        raise ValueError("The stocks have no common observation timestamps")
    return panel.astype("int8")
