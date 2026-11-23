"""Manuscript tables computed from observations or explicit saved experiment runs."""

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import chi2
import statsmodels.api as sm

from .data import ROOT


def hawkes_history(events, delta):
    """Sum exp(-delta * (t-tau)) over strictly earlier observed-trading indices."""
    if delta <= 0:
        raise ValueError("delta must be positive")
    decay = np.exp(-delta)
    return lfilter([0, decay], [1, -decay], np.asarray(events, dtype=float))


def poisson_tables(stocks, delta=.2, min_segment=5):
    estimates, diagnostics = [], []
    for ticker, stock in stocks.items():
        frame = stock.frame.copy()
        minute = frame.minute_of_day
        frame["D"] = np.where(minute < 690, 690-minute, minute-780)
        frame["D2"] = frame.D**2
        frame["morning"] = (minute < 690).astype(int)
        frame["abs_return"] = frame.log_returns.abs()
        frame["history"] = hawkes_history(frame.cp, delta)
        # Distance >=5 permits four intervening observations with no change point.
        recent = frame.cp.shift().rolling(min_segment-1, min_periods=1).max().fillna(0)
        eligible = recent.eq(0) & (np.arange(len(frame)) >= min_segment)
        frame = frame.loc[eligible].dropna(subset=["bv", "abs_return", "volume", "history"]).copy()
        for column in ("bv", "abs_return", "volume", "history"):
            scale = frame[column].std()
            if not scale > 0:
                raise ValueError(f"Constant {column} in Poisson model for {ticker}")
            frame[column] = (frame[column]-frame[column].mean()) / scale
        features = ["bv", "abs_return", "volume", "D", "D2", "morning", "history"]
        model = sm.GLM(frame.cp, sm.add_constant(frame[features]), family=sm.families.Poisson()).fit()
        null = sm.GLM(frame.cp, np.ones((len(frame), 1)), family=sm.families.Poisson()).fit()
        if not model.converged:
            raise RuntimeError(f"Poisson fit did not converge for {ticker}")
        interval = model.conf_int()
        for term in model.params.index:
            estimates.append(dict(ticker=ticker, delta=delta, term=term, coefficient=model.params[term],
                                  se=model.bse[term], p_value=model.pvalues[term],
                                  ci_lower=interval.loc[term, 0], ci_upper=interval.loc[term, 1]))
        statistic = 2*(model.llf-null.llf)
        diagnostics.append(dict(ticker=ticker, delta=delta, n=len(frame), positive_rate=frame.cp.mean(),
                                lr_statistic=statistic, lr_pvalue=chi2.sf(statistic, len(features))))
    return pd.DataFrame(estimates), pd.DataFrame(diagnostics)


def load_classification(config, root=ROOT):
    """Preserve historical experiment labels; do not invent missing baseline runs."""
    tables, inputs = [], []
    for family in ("catboost", "logreg"):
        path = root / "src/prediction/out" / f"{family}_train_classification_metrics_{config[family+'_run']}.csv"
        frame = pd.read_csv(path)
        frame["source_run"] = config[family+"_run"]
        frame["source_family"] = family
        tables.append(frame)
        inputs.append(path)
    return pd.concat(tables, ignore_index=True), inputs


def summarize_cpi(folds):
    """Combine fold estimates with test-size weights and approximate independent-fold SE."""
    if folds.duplicated(["df_index", "fold", "feature"]).any():
        raise ValueError("Duplicate CPI stock/fold/feature entries")
    rows = []
    for feature, part in folds.groupby("feature", sort=True):
        if (part.n_test <= 1).any() or not np.isfinite(part[["cpi", "se"]]).all().all() or (part.se < 0).any():
            raise ValueError(f"Invalid CPI estimates for {feature}")
        weights = part.n_test.to_numpy(dtype=float)
        weights /= weights.sum()
        variance_parts = (weights*part.se.to_numpy())**2
        variance = variance_parts.sum()
        denominator = np.sum(variance_parts**2/(part.n_test.to_numpy()-1))
        df = variance**2/denominator if denominator > 0 else np.inf
        rows.append(dict(feature=feature, cpi_mean=np.sum(weights*part.cpi), se_weighted=np.sqrt(variance),
                         n_test_total=int(part.n_test.sum()), n_models=len(part), df_satterthwaite=df))
    return pd.DataFrame(rows)


def cpi_top_categories(folds, categories, top_n=10):
    """Top ten signed CPI features per ticker, then remove hour/minute as in Table 7."""
    part = folds.copy()
    part["weighted_cpi"] = part.cpi*part.n_test
    ranked = part.groupby(["df_index", "feature"])[["weighted_cpi", "n_test"]].sum()
    ranked["cpi"] = ranked.weighted_cpi/ranked.n_test
    ranked = ranked.reset_index().sort_values(["df_index", "cpi", "feature"], ascending=[True, False, True])
    top = ranked.groupby("df_index", sort=False).head(top_n)
    top = top.loc[~top.feature.isin(["hour", "minute"])].copy()
    for dimension, keys in (("horizon", ("short_term", "long_term")), ("signal", ("volume", "price", "volatility"))):
        assignments = {}
        for feature in top.feature.unique():
            matches = [key for key in keys if feature in categories[key]]
            if len(matches) != 1:
                raise ValueError(f"Feature {feature} requires one {dimension} category; found {matches}")
            assignments[feature] = matches[0]
        top[dimension] = top.feature.map(assignments)
    counts = pd.crosstab(top.horizon, top.signal).reindex(index=["short_term", "long_term"],
                                                        columns=["volume", "price", "volatility"], fill_value=0)
    return top, 100*counts/len(top)


def ewma_comparison(path, expected_tickers=16, horizons=(5, 15, 30)):
    metrics = pd.read_csv(path)
    selected = metrics.loc[metrics.model.isin(["Fixed EWMA", "Break-aware EWMA"]) &
                           metrics.region.isin(["all_test", "near_break", "away_from_break"])].copy()
    keys = ["ticker", "horizon", "region"]
    if selected.duplicated(keys+["model"]).any():
        raise ValueError("Duplicate EWMA metrics")
    values = selected.pivot(index=keys, columns="model", values="qlike")
    counts = selected.pivot(index=keys, columns="model", values="n")
    if values.isna().any().any() or not counts["Fixed EWMA"].eq(counts["Break-aware EWMA"]).all():
        raise ValueError("EWMA comparisons require both models evaluated on identical sample sizes")
    delta = (values["Break-aware EWMA"]-values["Fixed EWMA"]).rename("delta_qlike")
    wide = delta.unstack(["region", "horizon"])
    expected_columns = pd.MultiIndex.from_product([["all_test", "near_break", "away_from_break"], horizons],
                                                names=["region", "horizon"])
    wide = wide.reindex(columns=expected_columns)
    if len(wide) != expected_tickers or wide.isna().any().any():
        raise ValueError("Incomplete stock/horizon/region coverage in EWMA artifacts")
    wins = (wide < 0).sum().rename("stocks_with_improvement").to_frame().T
    return wide, wins
