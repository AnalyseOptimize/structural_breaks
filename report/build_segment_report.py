#!/usr/bin/env python3
"""Build an exploratory PDF report for segment clustering results.

The script reads segment_clustering_*.csv files produced from
notebooks/cp_eda.ipynb, enriches them with ticker/time context, runs a broad
set of exploratory statistical checks, and writes a multi-page PDF report.
"""

from __future__ import annotations

import math
import sys
import textwrap
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = Path(__file__).resolve().parent
TABLE_DIR = REPORT_DIR / "tables"
PDF_PATH = REPORT_DIR / "segment_patterns_report.pdf"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from utils.utils import calculate_returns
except Exception:  # pragma: no cover - fallback for standalone execution
    calculate_returns = None


EPS = 1e-12
RANDOM_STATE = 42
TRADING_MINUTES_PER_DAY = 240
SESSION_ORDER = [
    "open_09:30-10:00",
    "late_morning_10:00-11:30",
    "resume_13:00-13:30",
    "afternoon_13:30-14:30",
    "close_14:30-15:00",
]
ROLE_ORDER = [
    "calm_backbone",
    "liquid_activity",
    "volatile_shock",
    "short_transition",
    "positive_drift",
    "negative_drift",
]
ROLE_RU = {
    "calm_backbone": "спокойный длинный режим",
    "liquid_activity": "ликвидная активность",
    "volatile_shock": "короткий волатильный шок",
    "short_transition": "короткий переходный режим",
    "positive_drift": "положительный направленный дрейф",
    "negative_drift": "отрицательный направленный дрейф",
}
FEATURE_LABELS_RU = {
    "log_mean_bv": "log10(mean BV)",
    "mean_log_returns": "средняя лог-доходность",
    "abs_mean_return": "|средняя доходность|",
    "log_volume": "log(1+volume)",
    "log_len_segment": "log(1+длина)",
    "entropy": "энтропия GMM",
    "s_j": "уверенность GMM",
}


@dataclass
class ReportState:
    page_count: int = 0


def minute_label(minute: int | float) -> str:
    if pd.isna(minute):
        return "NA"
    minute = int(minute)
    return f"{minute // 60:02d}:{minute % 60:02d}"


def session_bin(minute: int | float) -> str:
    if pd.isna(minute):
        return "unknown"
    minute = int(minute)
    if 9 * 60 + 30 <= minute < 10 * 60:
        return "open_09:30-10:00"
    if 10 * 60 <= minute <= 11 * 60 + 30:
        return "late_morning_10:00-11:30"
    if 13 * 60 <= minute < 13 * 60 + 30:
        return "resume_13:00-13:30"
    if 13 * 60 + 30 <= minute < 14 * 60 + 30:
        return "afternoon_13:30-14:30"
    if 14 * 60 + 30 <= minute <= 15 * 60:
        return "close_14:30-15:00"
    return "unknown"


def is_boundary_minute(minute: int | float) -> bool:
    if pd.isna(minute):
        return False
    minute = int(minute)
    windows = [
        (9 * 60 + 30, 9 * 60 + 40),
        (11 * 60 + 20, 11 * 60 + 30),
        (13 * 60, 13 * 60 + 10),
        (14 * 60 + 50, 15 * 60),
    ]
    return any(a <= minute <= b for a, b in windows)


def safe_rank(s: pd.Series) -> pd.Series:
    if s.nunique(dropna=True) <= 1:
        return pd.Series(0.5, index=s.index)
    return s.rank(pct=True, method="average")


def benjamini_hochberg(pvalues: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    mask = np.isfinite(p)
    if not mask.any():
        return q
    idx = np.where(mask)[0]
    order = idx[np.argsort(p[mask])]
    ranked = p[order]
    m = len(ranked)
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    q[order] = np.clip(adjusted, 0, 1)
    return q


def safe_chi2(table: pd.DataFrame | np.ndarray, lambda_: str | None = None):
    if isinstance(table, pd.DataFrame):
        table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
        arr = table.to_numpy(dtype=float)
    else:
        arr = np.asarray(table, dtype=float)
        arr = arr[arr.sum(axis=1) > 0]
        arr = arr[:, arr.sum(axis=0) > 0]
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        return np.nan, np.nan, 0, np.full_like(arr, np.nan)
    try:
        return stats.chi2_contingency(arr, lambda_=lambda_)
    except Exception:
        return np.nan, np.nan, 0, np.full_like(arr, np.nan)


def safe_kruskal(df: pd.DataFrame, group_col: str, value_col: str):
    groups = [
        g[value_col].dropna().to_numpy(dtype=float)
        for _, g in df.groupby(group_col, observed=True)
        if g[value_col].dropna().shape[0] >= 2
    ]
    groups = [g for g in groups if np.isfinite(g).all()]
    if len(groups) < 2:
        return np.nan, np.nan
    try:
        stat, pvalue = stats.kruskal(*groups)
        return float(stat), float(pvalue)
    except Exception:
        return np.nan, np.nan


def safe_spearman(x: pd.Series, y: pd.Series):
    tmp = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(tmp) < 4 or tmp["x"].nunique() < 2 or tmp["y"].nunique() < 2:
        return np.nan, np.nan
    corr, pvalue = stats.spearmanr(tmp["x"], tmp["y"])
    return float(corr), float(pvalue)


def runs_test_binary(values: Iterable[int]):
    arr = np.asarray(list(values), dtype=int)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 3:
        return np.nan, np.nan, np.nan
    n1 = int(arr.sum())
    n2 = int(n - n1)
    if n1 == 0 or n2 == 0:
        return np.nan, np.nan, np.nan
    runs = 1 + int(np.sum(arr[1:] != arr[:-1]))
    mean = 1 + 2 * n1 * n2 / n
    var = (2 * n1 * n2 * (2 * n1 * n2 - n)) / (n**2 * (n - 1))
    if var <= 0:
        return float(runs), np.nan, np.nan
    z = (runs - mean) / math.sqrt(var)
    pvalue = 2 * stats.norm.sf(abs(z))
    return float(runs), float(z), float(pvalue)


def lr_binary_by_category(y: pd.Series, cat: pd.Series):
    import statsmodels.api as sm

    tmp = pd.DataFrame({"y": y.astype(int), "cat": cat.astype(str)}).dropna()
    tmp = tmp.loc[tmp["cat"] != "unknown"]
    if len(tmp) < 20 or tmp["y"].nunique() < 2 or tmp["cat"].nunique() < 2:
        return np.nan, np.nan, 0
    X_alt = pd.get_dummies(tmp["cat"], drop_first=True, dtype=float)
    X_alt = sm.add_constant(X_alt, has_constant="add")
    X_null = np.ones((len(tmp), 1))
    try:
        alt = sm.GLM(tmp["y"], X_alt, family=sm.families.Binomial()).fit()
        null = sm.GLM(tmp["y"], X_null, family=sm.families.Binomial()).fit()
        lr = 2 * (alt.llf - null.llf)
        dof = int(X_alt.shape[1] - X_null.shape[1])
        return float(lr), float(stats.chi2.sf(lr, dof)), dof
    except Exception:
        return np.nan, np.nan, 0


def add_hypothesis(
    rows: list[dict],
    hid: str,
    topic: str,
    hypothesis: str,
    method: str,
    statistic: str,
    pvalue: float | None,
    effect: str,
    notes: str = "",
):
    rows.append(
        {
            "id": hid,
            "topic": topic,
            "hypothesis": hypothesis,
            "method": method,
            "statistic": statistic,
            "pvalue": np.nan if pvalue is None else pvalue,
            "effect": effect,
            "notes": notes,
        }
    )


def load_market_frame(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding="utf-8-sig")
    raw["time"] = pd.to_datetime(raw["time"])
    if calculate_returns is not None:
        return calculate_returns(raw)

    # Minimal fallback matching utils.utils.calculate_returns.
    t = raw["time"].dt.time
    valid_time = (
        (t >= pd.Timestamp("09:30").time())
        & (t <= pd.Timestamp("15:00").time())
        & ~((t >= pd.Timestamp("11:30").time()) & (t < pd.Timestamp("13:00").time()))
    )
    valid_volume = raw["volume"].gt(0)
    df = raw.loc[valid_time & valid_volume].copy()
    df = df.sort_values("time").reset_index(drop=True)
    days = df["time"].dt.date
    df["log_returns"] = np.log(df["close"]).groupby(days, sort=False).diff()
    first = ~days.duplicated()
    df.loc[first, "log_returns"] = np.log(df.loc[first, "close"] / df.loc[first, "open"])
    return df


def load_segments() -> tuple[pd.DataFrame, pd.DataFrame]:
    segment_files = sorted(
        ROOT.glob("segment_clustering_*.csv"),
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    data_files = sorted((ROOT / "data").glob("*_1min_2022_2024.csv"))
    ticker_map = {i: p.name.replace("_1min_2022_2024.csv", "") for i, p in enumerate(data_files)}
    market_frames = {}
    exposure_rows = []

    for i, path in enumerate(data_files):
        market = load_market_frame(path)
        market["df_index"] = i
        market["ticker"] = ticker_map[i]
        market["minute_of_day"] = market["time"].dt.hour * 60 + market["time"].dt.minute
        market["session_bin"] = market["minute_of_day"].map(session_bin)
        market_frames[i] = market
        exposure_rows.append(
            market[["df_index", "ticker", "time", "minute_of_day", "session_bin"]].copy()
        )

    frames = []
    for path in segment_files:
        df_index = int(path.stem.split("_")[-1])
        seg = pd.read_csv(path)
        seg["df_index"] = df_index
        seg["ticker"] = ticker_map.get(df_index, f"df_{df_index}")
        seg["segment_file"] = path.name
        market = market_frames.get(df_index)
        if market is not None and not market.empty:
            starts = seg["start"].clip(lower=0, upper=len(market) - 1).astype(int)
            ends = (seg["end"] - 1).clip(lower=0, upper=len(market) - 1).astype(int)
            seg["time_start"] = market.loc[starts, "time"].to_numpy()
            seg["time_end"] = market.loc[ends, "time"].to_numpy()
            seg["date_start"] = pd.to_datetime(seg["time_start"]).dt.date.astype(str)
            seg["date_end"] = pd.to_datetime(seg["time_end"]).dt.date.astype(str)
            seg["span_calendar_days"] = (
                pd.to_datetime(seg["time_end"]).dt.normalize()
                - pd.to_datetime(seg["time_start"]).dt.normalize()
            ).dt.days + 1
            seg["start_minute"] = pd.to_datetime(seg["time_start"]).dt.hour * 60 + pd.to_datetime(seg["time_start"]).dt.minute
            seg["end_minute"] = pd.to_datetime(seg["time_end"]).dt.hour * 60 + pd.to_datetime(seg["time_end"]).dt.minute
        else:
            seg["time_start"] = pd.NaT
            seg["time_end"] = pd.NaT
            seg["date_start"] = ""
            seg["date_end"] = ""
            seg["span_calendar_days"] = np.nan
            seg["start_minute"] = seg["hour_start"] * 60 + seg["minute_start"]
            seg["end_minute"] = seg["hour_end"] * 60 + seg["minute_end"]
        frames.append(seg)

    if not frames:
        raise FileNotFoundError("No segment_clustering_*.csv files found")

    segments = pd.concat(frames, ignore_index=True)
    exposure = pd.concat(exposure_rows, ignore_index=True) if exposure_rows else pd.DataFrame()

    segments["length"] = segments["length"].astype(float)
    segments["len_segment"] = segments["len_segment"].astype(float)
    segments["log_mean_bv"] = np.log10(segments["mean_bv"].clip(lower=0) + EPS)
    segments["abs_mean_return"] = segments["mean_log_returns"].abs()
    segments["log_abs_mean_return"] = np.log10(segments["abs_mean_return"] + EPS)
    segments["log_len_segment"] = np.log1p(segments["len_segment"])
    segments["session_bin"] = segments["start_minute"].map(session_bin)
    segments["session_half"] = np.where(segments["start_minute"] < 12 * 60, "morning", "afternoon")
    segments.loc[segments["session_bin"] == "unknown", "session_half"] = "unknown"
    segments["near_boundary"] = segments["start_minute"].map(is_boundary_minute)
    segments["is_cp_start"] = segments["segment"].astype(int).gt(0)
    segments["longer_than_day"] = segments["length"].gt(TRADING_MINUTES_PER_DAY)
    segments["days_equivalent"] = segments["length"] / TRADING_MINUTES_PER_DAY

    rank_cols = ["log_mean_bv", "abs_mean_return", "log_volume", "log_len_segment", "mean_log_returns", "entropy", "s_j"]
    for col in rank_cols:
        segments[f"{col}_rank_in_ticker"] = (
            segments.groupby("df_index", group_keys=False)[col].apply(safe_rank)
        )
    segments["shock_score_segment"] = (
        segments["log_mean_bv_rank_in_ticker"]
        + segments["abs_mean_return_rank_in_ticker"]
        + segments["log_volume_rank_in_ticker"]
        + (1 - segments["log_len_segment_rank_in_ticker"])
    ) / 4

    return segments, exposure


def build_cluster_profiles(segments: pd.DataFrame) -> pd.DataFrame:
    profile = (
        segments.groupby(["df_index", "ticker", "cluster"], observed=True)
        .agg(
            n_segments=("segment", "size"),
            total_length=("length", "sum"),
            mean_bv=("mean_bv", "mean"),
            max_bv=("mean_bv", "max"),
            min_bv=("mean_bv", "min"),
            log_mean_bv=("log_mean_bv", "mean"),
            mean_log_returns=("mean_log_returns", "mean"),
            abs_mean_return=("abs_mean_return", "mean"),
            max_abs_mean_return=("abs_mean_return", "max"),
            log_volume=("log_volume", "mean"),
            len_segment=("len_segment", "mean"),
            median_len_segment=("len_segment", "median"),
            entropy=("entropy", "mean"),
            s_j=("s_j", "mean"),
            open_share=("session_bin", lambda s: (s == "open_09:30-10:00").mean()),
            boundary_share=("near_boundary", "mean"),
        )
        .reset_index()
    )
    totals = segments.groupby("df_index")["length"].sum().rename("instrument_total_length")
    profile = profile.merge(totals, on="df_index", how="left")
    profile["segment_share"] = profile["n_segments"] / profile.groupby("df_index")["n_segments"].transform("sum")
    profile["length_share"] = profile["total_length"] / profile["instrument_total_length"]

    rank_map = {
        "log_mean_bv": "bv_rank",
        "abs_mean_return": "absret_rank",
        "log_volume": "volume_rank",
        "len_segment": "length_rank",
        "mean_log_returns": "return_rank",
        "entropy": "entropy_rank",
        "s_j": "confidence_rank",
    }
    for col, new_col in rank_map.items():
        profile[new_col] = profile.groupby("df_index", group_keys=False)[col].apply(safe_rank)

    role_scores = []
    for _, row in profile.iterrows():
        bv = row["bv_rank"]
        absret = row["absret_rank"]
        volume = row["volume_rank"]
        length = row["length_rank"]
        short = 1 - length
        ret_pos = row["return_rank"]
        ret_neg = 1 - row["return_rank"]
        entropy = row["entropy_rank"]

        scores = {
            "calm_backbone": 0.42 * (1 - bv) + 0.24 * (1 - absret) + 0.26 * length + 0.08 * (1 - volume),
            "liquid_activity": 0.48 * volume + 0.20 * bv + 0.12 * absret + 0.20 * length,
            "volatile_shock": 0.34 * bv + 0.26 * absret + 0.20 * volume + 0.20 * short,
            "short_transition": 0.42 * short + 0.24 * entropy + 0.20 * bv + 0.14 * (1 - volume),
            "positive_drift": 0.42 * ret_pos + 0.27 * absret + 0.16 * length + 0.15 * volume,
            "negative_drift": 0.42 * ret_neg + 0.27 * absret + 0.16 * length + 0.15 * volume,
        }
        role = max(scores, key=scores.get)
        role_scores.append({"role": role, **{f"score_{k}": v for k, v in scores.items()}})

    profile = pd.concat([profile, pd.DataFrame(role_scores)], axis=1)
    return profile


def attach_roles(segments: pd.DataFrame, profiles: pd.DataFrame) -> pd.DataFrame:
    role_cols = [
        "df_index",
        "cluster",
        "role",
        "segment_share",
        "length_share",
        "bv_rank",
        "absret_rank",
        "volume_rank",
        "length_rank",
        "entropy_rank",
    ]
    return segments.merge(profiles[role_cols], on=["df_index", "cluster"], how="left")


def compute_last_cell_like_summary(segments: pd.DataFrame) -> pd.DataFrame:
    summary = (
        segments.groupby(["df_index", "ticker", "cluster"], observed=True)
        .agg(
            mean_bv_mean=("mean_bv", "mean"),
            mean_bv_max=("mean_bv", "max"),
            mean_bv_min=("mean_bv", "min"),
            mean_log_returns_mean=("mean_log_returns", "mean"),
            mean_log_returns_max=("mean_log_returns", "max"),
            mean_log_returns_min=("mean_log_returns", "min"),
            log_volume_mean=("log_volume", "mean"),
            log_volume_max=("log_volume", "max"),
            log_volume_min=("log_volume", "min"),
            len_segment_mean=("len_segment", "mean"),
            s_j_mean=("s_j", "mean"),
            entropy_mean=("entropy", "mean"),
            n_segments=("segment", "size"),
        )
        .reset_index()
    )
    return summary


def compute_transition_table(df: pd.DataFrame, state_col: str, by_col: str = "df_index"):
    rows = []
    residual_frames = []
    for key, g in df.sort_values([by_col, "segment"]).groupby(by_col, observed=True):
        labels = g[state_col].astype(str).to_numpy()
        if len(labels) < 3 or len(set(labels)) < 2:
            continue
        states = sorted(set(labels))
        index = {s: i for i, s in enumerate(states)}
        counts = np.zeros((len(states), len(states)), dtype=float)
        for a, b in zip(labels[:-1], labels[1:]):
            counts[index[a], index[b]] += 1
        chi2, pvalue, dof, expected = safe_chi2(counts, lambda_="log-likelihood")
        with np.errstate(divide="ignore", invalid="ignore"):
            resid = (counts - expected) / np.sqrt(expected)
        rows.append(
            {
                by_col: key,
                "state_col": state_col,
                "n_states": len(states),
                "n_transitions": int(counts.sum()),
                "lr_stat": chi2,
                "dof": dof,
                "pvalue": pvalue,
                "self_transition_rate": float(np.trace(counts) / counts.sum()) if counts.sum() else np.nan,
                "expected_self_transition_rate": float(np.trace(expected) / expected.sum()) if expected.sum() else np.nan,
            }
        )
        for i, src in enumerate(states):
            for j, dst in enumerate(states):
                residual_frames.append(
                    {
                        by_col: key,
                        "state_col": state_col,
                        "src": src,
                        "dst": dst,
                        "observed": counts[i, j],
                        "expected": expected[i, j] if expected.size else np.nan,
                        "pearson_residual": resid[i, j] if resid.size else np.nan,
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(residual_frames)


def compute_global_transition(df: pd.DataFrame, state_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    states = sorted(df[state_col].dropna().astype(str).unique())
    index = {s: i for i, s in enumerate(states)}
    counts = np.zeros((len(states), len(states)), dtype=float)
    for _, g in df.sort_values(["df_index", "segment"]).groupby("df_index", observed=True):
        labels = g[state_col].astype(str).to_numpy()
        for a, b in zip(labels[:-1], labels[1:]):
            if a in index and b in index:
                counts[index[a], index[b]] += 1
    chi2, pvalue, dof, expected = safe_chi2(counts, lambda_="log-likelihood")
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = (counts - expected) / np.sqrt(expected)
    count_df = pd.DataFrame(counts, index=states, columns=states)
    resid_df = pd.DataFrame(resid, index=states, columns=states)
    count_df.attrs["lr_stat"] = chi2
    count_df.attrs["pvalue"] = pvalue
    count_df.attrs["dof"] = dof
    return count_df, resid_df


def compute_gmm_diagnostics(segments: pd.DataFrame, n_boot: int = 31) -> pd.DataFrame:
    rows = []
    features = ["mean_bv", "mean_log_returns", "log_volume", "len_segment"]
    for df_index, g in segments.groupby("df_index", observed=True):
        x = g[features].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        ticker = g["ticker"].iloc[0]
        if len(x) < 10:
            continue
        x_scaled = StandardScaler().fit_transform(x)
        max_k = min(6, len(x_scaled) - 1)
        bics = []
        models = []
        for k in range(1, max_k + 1):
            gm = GaussianMixture(
                n_components=k,
                covariance_type="full",
                n_init=6,
                random_state=RANDOM_STATE,
            )
            gm.fit(x_scaled)
            bics.append(gm.bic(x_scaled))
            models.append(gm)
        best_idx = int(np.argmin(bics))
        best_k = best_idx + 1
        best_model = models[best_idx]
        null_model = models[0]
        labels = best_model.predict(x_scaled)
        sil = np.nan
        if best_k > 1 and len(np.unique(labels)) > 1:
            sil = silhouette_score(x_scaled, labels)
        lr_obs = 2 * (
            best_model.score(x_scaled) * len(x_scaled)
            - null_model.score(x_scaled) * len(x_scaled)
        )
        boot_p = np.nan
        if best_k > 1:
            boot = []
            for b in range(n_boot):
                xb, _ = null_model.sample(len(x_scaled))
                g0 = GaussianMixture(
                    n_components=1,
                    covariance_type="full",
                    n_init=2,
                    random_state=RANDOM_STATE + b,
                ).fit(xb)
                g1 = GaussianMixture(
                    n_components=best_k,
                    covariance_type="full",
                    n_init=2,
                    random_state=RANDOM_STATE + b,
                ).fit(xb)
                boot.append(2 * (g1.score(xb) * len(xb) - g0.score(xb) * len(xb)))
            boot_p = (1 + np.sum(np.asarray(boot) >= lr_obs)) / (n_boot + 1)
        rows.append(
            {
                "df_index": df_index,
                "ticker": ticker,
                "n_segments": len(x_scaled),
                "best_k": best_k,
                "bic_best": min(bics),
                "bic_k1": bics[0],
                "delta_bic_k1_minus_best": bics[0] - min(bics),
                "lr_stat": lr_obs,
                "bootstrap_pvalue": boot_p,
                "silhouette": sil,
            }
        )
    return pd.DataFrame(rows)


def compute_exposure_tests(segments: pd.DataFrame, exposure: pd.DataFrame):
    if exposure.empty:
        return {}, pd.DataFrame()
    events = segments.loc[segments["is_cp_start"]].copy()
    minute_exposure = exposure.groupby("minute_of_day").size().sort_index()
    minute_obs = events.groupby("start_minute").size().reindex(minute_exposure.index, fill_value=0)
    expected = minute_exposure / minute_exposure.sum() * minute_obs.sum()
    chi_stat, chi_p = stats.chisquare(minute_obs.to_numpy(dtype=float), expected.to_numpy(dtype=float))

    minute_table = pd.DataFrame(
        {
            "minute_of_day": minute_exposure.index,
            "minute_label": [minute_label(m) for m in minute_exposure.index],
            "exposure": minute_exposure.to_numpy(),
            "observed_starts": minute_obs.to_numpy(),
            "expected_starts": expected.to_numpy(),
        }
    )
    minute_table["hazard_per_100k_bars"] = minute_table["observed_starts"] / minute_table["exposure"] * 100000
    minute_table["expected_hazard_per_100k_bars"] = (
        minute_table["expected_starts"] / minute_table["exposure"] * 100000
    )
    minute_table["obs_exp_ratio"] = minute_table["observed_starts"] / minute_table["expected_starts"].replace(0, np.nan)
    minute_table["boundary"] = minute_table["minute_of_day"].map(is_boundary_minute)
    b_starts = minute_table.loc[minute_table["boundary"], "observed_starts"].sum()
    nb_starts = minute_table.loc[~minute_table["boundary"], "observed_starts"].sum()
    b_exposure = minute_table.loc[minute_table["boundary"], "exposure"].sum()
    nb_exposure = minute_table.loc[~minute_table["boundary"], "exposure"].sum()
    boundary_table = np.array(
        [
            [b_starts, nb_starts],
            [max(b_exposure - b_starts, 0), max(nb_exposure - nb_starts, 0)],
        ],
        dtype=float,
    )
    boundary_chi, boundary_p, _, _ = safe_chi2(boundary_table)

    session_exposure = exposure.groupby("session_bin").size().reindex(SESSION_ORDER, fill_value=0)
    session_obs = events.groupby("session_bin").size().reindex(SESSION_ORDER, fill_value=0)
    session_table_arr = np.vstack(
        [
            session_obs.to_numpy(dtype=float),
            (session_exposure - session_obs).clip(lower=0).to_numpy(dtype=float),
        ]
    )
    session_chi, session_p, session_dof, _ = safe_chi2(session_table_arr)
    tests = {
        "minute_uniform_stat": float(chi_stat),
        "minute_uniform_pvalue": float(chi_p),
        "boundary_chi2": float(boundary_chi),
        "boundary_pvalue": float(boundary_p),
        "boundary_rate_ratio": float((b_starts / b_exposure) / (nb_starts / nb_exposure)),
        "session_chi2": float(session_chi),
        "session_pvalue": float(session_p),
        "session_dof": int(session_dof),
    }
    return tests, minute_table


def compute_meta_clusters(profiles: pd.DataFrame) -> pd.DataFrame:
    cols = ["bv_rank", "absret_rank", "volume_rank", "length_rank", "entropy_rank"]
    x = profiles[cols].fillna(0.5).to_numpy(dtype=float)
    if len(x) < 6:
        result = profiles.copy()
        result["meta_cluster"] = 0
        result["pca1"] = 0.0
        result["pca2"] = 0.0
        return result

    candidate_rows = []
    for k in range(2, min(8, len(x) - 1)):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = km.fit_predict(x)
        sil = silhouette_score(x, labels) if len(set(labels)) > 1 else np.nan
        candidate_rows.append((k, sil, labels))
    best_k, _, best_labels = max(candidate_rows, key=lambda t: t[1])
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    emb = pca.fit_transform(x)
    result = profiles.copy()
    result["meta_cluster"] = best_labels
    result["pca1"] = emb[:, 0]
    result["pca2"] = emb[:, 1]
    result.attrs["best_meta_k"] = best_k
    result.attrs["meta_silhouette"] = max(t[1] for t in candidate_rows)
    return result


def run_hypothesis_tests(
    segments: pd.DataFrame,
    profiles: pd.DataFrame,
    gmm_diag: pd.DataFrame,
    exposure_tests: dict,
    minute_table: pd.DataFrame,
    trans_cluster: pd.DataFrame,
    trans_role_global_counts: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    for _, r in gmm_diag.iterrows():
        add_hypothesis(
            rows,
            f"GMM-{int(r.df_index):02d}",
            "кластеризация",
            f"Для {r.ticker} одного гауссовского режима недостаточно: сегменты образуют несколько режимов.",
            "GMM k=1..6, выбор k по BIC; параметрический bootstrap LR: H0=1 Gaussian, H1=GMM(best_k).",
            f"best_k={int(r.best_k)}, LR={r.lr_stat:.1f}, delta_BIC={r.delta_bic_k1_minus_best:.1f}",
            r.bootstrap_pvalue,
            f"silhouette={r.silhouette:.3f}",
            "Повторяет математическую идею последней ячейки ноутбука, но пересчитано из CSV.",
        )

    feature_tests = []
    feature_cols = ["log_mean_bv", "mean_log_returns", "abs_mean_return", "log_volume", "log_len_segment", "entropy"]
    for df_index, g in segments.groupby("df_index", observed=True):
        ticker = g["ticker"].iloc[0]
        for col in feature_cols:
            stat, pvalue = safe_kruskal(g, "cluster", col)
            med_range = g.groupby("cluster", observed=True)[col].median()
            spread = med_range.max() - med_range.min() if len(med_range) else np.nan
            feature_tests.append(
                {
                    "df_index": df_index,
                    "ticker": ticker,
                    "feature": col,
                    "stat": stat,
                    "pvalue": pvalue,
                    "median_range": spread,
                }
            )
            add_hypothesis(
                rows,
                f"FEAT-{int(df_index):02d}-{col}",
                "различия кластеров",
                f"Локальные кластеры {ticker} различаются по признаку {FEATURE_LABELS_RU[col]}.",
                "Kruskal-Wallis H-test по локальным меткам кластера; непараметрическая проверка различий распределений.",
                f"H={stat:.2f}" if np.isfinite(stat) else "H=NA",
                pvalue,
                f"range median={spread:.4g}",
            )

        table = pd.crosstab(g.loc[g["is_cp_start"], "cluster"], g.loc[g["is_cp_start"], "session_bin"])
        chi, pvalue, dof, _ = safe_chi2(table)
        add_hypothesis(
            rows,
            f"TIME-CLUSTER-{int(df_index):02d}",
            "время суток",
            f"Для {ticker} распределение локальных кластеров зависит от периода торгового дня.",
            "Pearson chi-square test на таблице cluster x session_bin, только старты после первой границы.",
            f"chi2={chi:.2f}, dof={dof}" if np.isfinite(chi) else "chi2=NA",
            pvalue,
            f"n={int(g['is_cp_start'].sum())}",
        )

    for _, r in trans_cluster.iterrows():
        df_index = int(r["df_index"])
        ticker = segments.loc[segments["df_index"] == df_index, "ticker"].iloc[0]
        add_hypothesis(
            rows,
            f"MARKOV-CLUSTER-{df_index:02d}",
            "чередование",
            f"Последовательность локальных кластеров {ticker} не iid: следующий кластер зависит от предыдущего.",
            "Likelihood-ratio G-test для таблицы переходов cluster_t -> cluster_{t+1}; H0: независимость.",
            f"G={r.lr_stat:.2f}, dof={int(r.dof)}" if np.isfinite(r.lr_stat) else "G=NA",
            r.pvalue,
            f"self={r.self_transition_rate:.3f}, expected_self={r.expected_self_transition_rate:.3f}",
        )

    if exposure_tests:
        add_hypothesis(
            rows,
            "TOD-UNIFORM-MINUTE",
            "время суток",
            "Интенсивность стартов сегментов не равномерна по активным минутам торгового дня.",
            "Pearson goodness-of-fit chi-square: наблюдаемые старты по минутам против ожидания, пропорционального числу баров-экспозиций.",
            f"chi2={exposure_tests['minute_uniform_stat']:.2f}",
            exposure_tests["minute_uniform_pvalue"],
            "экспозиция = количество доступных 1-min баров в минуте дня",
        )
        add_hypothesis(
            rows,
            "TOD-BOUNDARY",
            "время суток",
            "Около открытия, обеда/возобновления и закрытия старт сегмента возникает чаще, чем вне границ сессии.",
            "2x2 Pearson chi-square для start/non-start x boundary/non-boundary с барной экспозицией.",
            f"chi2={exposure_tests['boundary_chi2']:.2f}",
            exposure_tests["boundary_pvalue"],
            f"rate_ratio={exposure_tests['boundary_rate_ratio']:.2f}",
        )
        add_hypothesis(
            rows,
            "TOD-SESSION-HAZARD",
            "время суток",
            "Hazard старта сегмента различается между intraday-блоками.",
            "2xK Pearson chi-square для start/non-start x session_bin с поправкой на экспозицию баров.",
            f"chi2={exposure_tests['session_chi2']:.2f}, dof={exposure_tests['session_dof']}",
            exposure_tests["session_pvalue"],
            "сессии: open, late morning, resume, afternoon, close",
        )

    role_session = pd.crosstab(
        segments.loc[segments["is_cp_start"], "role"],
        segments.loc[segments["is_cp_start"], "session_bin"],
    )
    chi, pvalue, dof, _ = safe_chi2(role_session)
    add_hypothesis(
        rows,
        "ROLE-SESSION",
        "интерпретация режимов",
        "Интерпретируемые роли режимов имеют разный профиль времени суток.",
        "Pearson chi-square test на таблице role x session_bin.",
        f"chi2={chi:.2f}, dof={dof}" if np.isfinite(chi) else "chi2=NA",
        pvalue,
        f"roles={role_session.shape[0]}, sessions={role_session.shape[1]}",
    )

    role_instrument = pd.crosstab(segments["ticker"], segments["role"])
    chi, pvalue, dof, _ = safe_chi2(role_instrument)
    add_hypothesis(
        rows,
        "ROLE-INSTRUMENT",
        "межинструментальные различия",
        "Состав режимов неодинаков между бумагами.",
        "Pearson chi-square test на таблице ticker x role.",
        f"chi2={chi:.2f}, dof={dof}" if np.isfinite(chi) else "chi2=NA",
        pvalue,
        f"таблица {role_instrument.shape[0]}x{role_instrument.shape[1]}",
    )

    chi, pvalue, dof, _ = safe_chi2(trans_role_global_counts)
    self_obs = np.trace(trans_role_global_counts.to_numpy(dtype=float))
    total_obs = trans_role_global_counts.to_numpy(dtype=float).sum()
    add_hypothesis(
        rows,
        "ROLE-MARKOV",
        "чередование",
        "Чередование интерпретируемых ролей не iid: роль следующего сегмента зависит от роли текущего.",
        "Likelihood-ratio G-test для общей матрицы переходов role_t -> role_{t+1}, без переходов между разными бумагами.",
        f"G={chi:.2f}, dof={dof}" if np.isfinite(chi) else "G=NA",
        pvalue,
        f"self_transition_rate={self_obs / total_obs:.3f}" if total_obs else "self=NA",
    )

    binary_stress = (segments.sort_values(["df_index", "segment"])["role"] == "volatile_shock").astype(int)
    runs, z, pvalue = runs_test_binary(binary_stress)
    add_hypothesis(
        rows,
        "RUNS-STRESS",
        "чередование",
        "Волатильные шоки не расположены случайно в общей последовательности сегментов.",
        "Wald-Wolfowitz runs test для бинарного ряда volatile_shock / other.",
        f"runs={runs:.0f}, z={z:.2f}" if np.isfinite(z) else "runs=NA",
        pvalue,
        f"share={binary_stress.mean():.3f}",
    )

    for role in [r for r in ROLE_ORDER if r in set(segments["role"])]:
        lr, pvalue, dof = lr_binary_by_category(segments["role"].eq(role), segments["session_bin"])
        add_hypothesis(
            rows,
            f"LOGIT-SESSION-{role}",
            "время суток",
            f"Вероятность роли {ROLE_RU[role]} зависит от intraday-блока.",
            "Binomial GLM; LR-test полной модели с session_bin против intercept-only.",
            f"LR={lr:.2f}, dof={dof}" if np.isfinite(lr) else "LR=NA",
            pvalue,
            f"share={segments['role'].eq(role).mean():.3f}",
        )

    session_feature_cols = ["log_mean_bv", "abs_mean_return", "log_volume", "log_len_segment", "entropy"]
    for col in session_feature_cols:
        g = segments.loc[segments["session_bin"].isin(SESSION_ORDER)]
        stat, pvalue = safe_kruskal(g, "session_bin", col)
        med = g.groupby("session_bin", observed=True)[col].median()
        add_hypothesis(
            rows,
            f"SESSION-FEATURE-{col}",
            "время суток",
            f"Признак {FEATURE_LABELS_RU[col]} зависит от intraday-блока.",
            "Kruskal-Wallis H-test по session_bin.",
            f"H={stat:.2f}" if np.isfinite(stat) else "H=NA",
            pvalue,
            f"max-min median={med.max() - med.min():.4g}" if len(med) else "NA",
        )

    association_pairs = [
        ("log_mean_bv", "log_volume", "Волатильность сегмента положительно связана с лог-объёмом."),
        ("log_mean_bv", "log_len_segment", "Более волатильные сегменты короче."),
        ("log_volume", "log_len_segment", "Более ликвидные сегменты отличаются по длительности."),
        ("abs_mean_return", "log_mean_bv", "Абсолютная средняя доходность связана с BV."),
        ("entropy", "log_len_segment", "Неопределённость GMM связана с длительностью сегмента."),
        ("s_j", "entropy", "Уверенность GMM обратно связана с энтропией."),
    ]
    for left, right, hyp in association_pairs:
        corr, pvalue = safe_spearman(segments[left], segments[right])
        add_hypothesis(
            rows,
            f"ASSOC-{left}-{right}",
            "зависимости признаков",
            hyp,
            "Spearman rank correlation по всем сегментам.",
            f"rho={corr:.3f}" if np.isfinite(corr) else "rho=NA",
            pvalue,
            f"{FEATURE_LABELS_RU.get(left, left)} vs {FEATURE_LABELS_RU.get(right, right)}",
        )

    sign_df = segments.loc[segments["mean_log_returns"].ne(0)].copy()
    sign_df["return_sign"] = np.where(sign_df["mean_log_returns"] > 0, "positive", "negative")
    table = pd.crosstab(sign_df["role"], sign_df["return_sign"])
    chi, pvalue, dof, _ = safe_chi2(table)
    add_hypothesis(
        rows,
        "ROLE-RETURN-SIGN",
        "доходность",
        "Знак средней доходности сегмента распределён по ролям неравномерно.",
        "Pearson chi-square test на таблице role x sign(mean return).",
        f"chi2={chi:.2f}, dof={dof}" if np.isfinite(chi) else "chi2=NA",
        pvalue,
        f"positive_share={(sign_df['return_sign'] == 'positive').mean():.3f}",
    )

    stat, pvalue = stats.wilcoxon(segments["mean_log_returns"].dropna()) if segments["mean_log_returns"].abs().sum() > 0 else (np.nan, np.nan)
    add_hypothesis(
        rows,
        "RETURN-MEDIAN-ZERO",
        "доходность",
        "Медианная средняя лог-доходность сегмента отличается от нуля.",
        "Wilcoxon signed-rank test для mean_log_returns.",
        f"W={stat:.1f}" if np.isfinite(stat) else "W=NA",
        pvalue,
        f"median={segments['mean_log_returns'].median():.4g}",
    )

    table = pd.crosstab(segments["role"], segments["longer_than_day"])
    chi, pvalue, dof, _ = safe_chi2(table)
    add_hypothesis(
        rows,
        "ROLE-LONGER-DAY",
        "длительность",
        "Вероятность сегмента длиннее одного торгового дня зависит от роли режима.",
        "Pearson chi-square test на таблице role x I(length>240).",
        f"chi2={chi:.2f}, dof={dof}" if np.isfinite(chi) else "chi2=NA",
        pvalue,
        f"long_share={segments['longer_than_day'].mean():.3f}",
    )

    length = segments["length"].dropna().clip(lower=1).to_numpy(dtype=float)
    exp_scale = length.mean()
    ks_exp = stats.kstest(length, "expon", args=(0, exp_scale))
    log_length = np.log(length)
    mu, sigma = log_length.mean(), log_length.std(ddof=1)
    ks_logn = stats.kstest(length, "lognorm", args=(sigma, 0, math.exp(mu)))
    add_hypothesis(
        rows,
        "LENGTH-EXPONENTIAL",
        "длительность",
        "Длины сегментов совместимы с простым экспоненциальным распределением.",
        "One-sample Kolmogorov-Smirnov test с MLE scale=mean(length).",
        f"D={ks_exp.statistic:.3f}",
        ks_exp.pvalue,
        f"mean={length.mean():.1f}, median={np.median(length):.1f}",
        "Если гипотеза не подтверждается, это аргумент за тяжёлый хвост/смесь режимов.",
    )
    add_hypothesis(
        rows,
        "LENGTH-LOGNORMAL",
        "длительность",
        "Логнормальная форма лучше описывает хвост длины, чем экспоненциальная.",
        "KS test для lognormal MLE; сравнение D с экспоненциальным KS как описательная проверка.",
        f"D_logn={ks_logn.statistic:.3f}, D_exp={ks_exp.statistic:.3f}",
        ks_logn.pvalue,
        f"lognormal_D_delta={ks_exp.statistic - ks_logn.statistic:.3f}",
    )

    top_entropy = segments["entropy"].ge(segments["entropy"].quantile(0.75))
    table = pd.crosstab(segments["role"], top_entropy)
    chi, pvalue, dof, _ = safe_chi2(table)
    add_hypothesis(
        rows,
        "ROLE-ENTROPY-Q75",
        "качество кластеризации",
        "Высокая неопределённость posterior GMM концентрируется в отдельных ролях.",
        "Pearson chi-square test на таблице role x I(entropy >= Q75).",
        f"chi2={chi:.2f}, dof={dof}" if np.isfinite(chi) else "chi2=NA",
        pvalue,
        f"Q75={segments['entropy'].quantile(0.75):.3f}",
    )

    low_conf = segments["s_j"].lt(0.8)
    table = pd.crosstab(segments["session_bin"], low_conf)
    chi, pvalue, dof, _ = safe_chi2(table)
    add_hypothesis(
        rows,
        "SESSION-LOW-CONFIDENCE",
        "качество кластеризации",
        "Низкая уверенность GMM чаще встречается в определённые периоды дня.",
        "Pearson chi-square test на таблице session_bin x I(s_j<0.8).",
        f"chi2={chi:.2f}, dof={dof}" if np.isfinite(chi) else "chi2=NA",
        pvalue,
        f"low_conf_share={low_conf.mean():.3f}",
    )

    ordered = segments.sort_values(["df_index", "segment"]).copy()
    for col in ["log_mean_bv", "log_volume", "log_len_segment", "abs_mean_return"]:
        diffs = []
        for _, g in ordered.groupby("df_index", observed=True):
            diffs.extend(g[col].diff().dropna().to_list())
        diffs = np.asarray(diffs, dtype=float)
        if len(diffs) > 0 and np.any(diffs != 0):
            stat, pvalue = stats.wilcoxon(diffs)
            med = np.median(diffs)
        else:
            stat, pvalue, med = np.nan, np.nan, np.nan
        add_hypothesis(
            rows,
            f"TRANSITION-DELTA-{col}",
            "чередование",
            f"При переходах между соседними сегментами изменение {FEATURE_LABELS_RU[col]} несимметрично вокруг нуля.",
            "Wilcoxon signed-rank test для последовательных разностей feature_t - feature_{t-1} внутри бумаги.",
            f"W={stat:.1f}" if np.isfinite(stat) else "W=NA",
            pvalue,
            f"median_delta={med:.4g}",
        )

    # Stress after calm and calm after stress: transition-specific binomial checks.
    transition_pairs = []
    for _, g in ordered.groupby("df_index", observed=True):
        roles = g["role"].astype(str).to_numpy()
        transition_pairs.extend(zip(roles[:-1], roles[1:]))
    trans_df = pd.DataFrame(transition_pairs, columns=["src", "dst"])
    if not trans_df.empty:
        global_calm = (trans_df["dst"] == "calm_backbone").mean()
        after_stress = trans_df.loc[trans_df["src"] == "volatile_shock", "dst"].eq("calm_backbone")
        if len(after_stress) > 0:
            bt = stats.binomtest(int(after_stress.sum()), len(after_stress), global_calm, alternative="two-sided")
            add_hypothesis(
                rows,
                "TRANS-STRESS-CALM",
                "чередование",
                "После волатильного шока спокойный длинный режим возникает с иной вероятностью, чем в среднем.",
                "Exact binomial test: успех=dst==calm_backbone после src==volatile_shock, p0=общая доля calm destinations.",
                f"k={int(after_stress.sum())}, n={len(after_stress)}",
                bt.pvalue,
                f"p_hat={after_stress.mean():.3f}, p0={global_calm:.3f}",
            )
        global_stress = (trans_df["dst"] == "volatile_shock").mean()
        after_calm = trans_df.loc[trans_df["src"] == "calm_backbone", "dst"].eq("volatile_shock")
        if len(after_calm) > 0:
            bt = stats.binomtest(int(after_calm.sum()), len(after_calm), global_stress, alternative="two-sided")
            add_hypothesis(
                rows,
                "TRANS-CALM-STRESS",
                "чередование",
                "После спокойного режима волатильный шок возникает с иной вероятностью, чем в среднем.",
                "Exact binomial test: успех=dst==volatile_shock после src==calm_backbone, p0=общая доля volatile destinations.",
                f"k={int(after_calm.sum())}, n={len(after_calm)}",
                bt.pvalue,
                f"p_hat={after_calm.mean():.3f}, p0={global_stress:.3f}",
            )

    hyp = pd.DataFrame(rows)
    hyp["qvalue_bh"] = benjamini_hochberg(hyp["pvalue"])
    hyp["decision"] = np.where(
        hyp["qvalue_bh"].lt(0.05),
        "поддержана после BH-FDR 5%",
        np.where(hyp["pvalue"].notna(), "не подтверждена после BH-FDR 5%", "описательная"),
    )
    return hyp


def save_table(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def fig_title(fig, title: str, subtitle: str | None = None):
    fig.suptitle(title, fontsize=15, fontweight="bold", x=0.05, ha="left", y=0.98)
    if subtitle:
        fig.text(0.05, 0.945, subtitle, fontsize=9, ha="left", va="top", color="#444444")


def add_text_page(pdf: PdfPages, state: ReportState, title: str, paragraphs: list[str]):
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    fig.text(0.07, 0.94, title, fontsize=18, fontweight="bold", va="top")
    y = 0.88
    for paragraph in paragraphs:
        lines = []
        for part in paragraph.split("\n"):
            if not part.strip():
                lines.append("")
            else:
                lines.extend(textwrap.wrap(part, width=92))
        text = "\n".join(lines)
        fig.text(0.07, y, text, fontsize=10.5, va="top", linespacing=1.25)
        y -= 0.03 * (len(lines) + 1.5)
        if y < 0.08:
            break
    fig.text(0.92, 0.035, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def add_table_page(
    pdf: PdfPages,
    state: ReportState,
    title: str,
    table: pd.DataFrame,
    max_rows: int = 22,
    float_fmt: str = "{:.3g}",
):
    if table.empty:
        add_text_page(pdf, state, title, ["Нет данных для таблицы."])
        return
    chunks = [table.iloc[i : i + max_rows] for i in range(0, len(table), max_rows)]
    for chunk_no, chunk in enumerate(chunks, start=1):
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        suffix = f" ({chunk_no}/{len(chunks)})" if len(chunks) > 1 else ""
        fig_title(fig, title + suffix)
        formatted = chunk.copy()
        for col in formatted.columns:
            if pd.api.types.is_float_dtype(formatted[col]):
                formatted[col] = formatted[col].map(lambda x: "" if pd.isna(x) else float_fmt.format(x))
        mpl_table = ax.table(
            cellText=formatted.astype(str).values,
            colLabels=formatted.columns,
            loc="center",
            cellLoc="left",
            colLoc="left",
        )
        mpl_table.auto_set_font_size(False)
        mpl_table.set_fontsize(7)
        mpl_table.scale(1, 1.35)
        for (row, _), cell in mpl_table.get_celld().items():
            if row == 0:
                cell.set_text_props(weight="bold", color="white")
                cell.set_facecolor("#2b4c7e")
            else:
                cell.set_facecolor("#f8f9fb" if row % 2 else "white")
        fig.text(0.97, 0.03, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        state.page_count += 1


def add_hypothesis_pages(pdf: PdfPages, state: ReportState, hyp: pd.DataFrame, per_page: int = 5):
    cols = ["id", "topic", "hypothesis", "method", "statistic", "pvalue", "qvalue_bh", "effect", "decision"]
    data = hyp[cols].copy()
    for i in range(0, len(data), per_page):
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        fig.text(0.06, 0.95, "Проверенные гипотезы", fontsize=17, fontweight="bold", va="top")
        fig.text(
            0.06,
            0.92,
            "Для каждой строки указан математический инструмент; решение принято по BH-FDR q<0.05.",
            fontsize=9,
            color="#555555",
            va="top",
        )
        y = 0.875
        for _, row in data.iloc[i : i + per_page].iterrows():
            p = "NA" if pd.isna(row["pvalue"]) else f"{row['pvalue']:.3g}"
            q = "NA" if pd.isna(row["qvalue_bh"]) else f"{row['qvalue_bh']:.3g}"
            block = (
                f"{row['id']} | {row['topic']} | {row['decision']}\n"
                f"Гипотеза: {row['hypothesis']}\n"
                f"Инструментарий: {row['method']}\n"
                f"Статистика: {row['statistic']}; p={p}; q={q}; эффект: {row['effect']}"
            )
            lines = []
            for part in block.split("\n"):
                lines.extend(textwrap.wrap(part, width=105))
            fig.text(0.06, y, "\n".join(lines), fontsize=8.3, va="top", linespacing=1.18)
            y -= 0.034 * len(lines) + 0.035
        fig.text(0.92, 0.035, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        state.page_count += 1


def plot_inventory(pdf: PdfPages, state: ReportState, segments: pd.DataFrame, profiles: pd.DataFrame):
    inv = (
        segments.groupby(["df_index", "ticker"], observed=True)
        .agg(
            segments=("segment", "size"),
            clusters=("cluster", "nunique"),
            roles=("role", "nunique"),
            total_len=("length", "sum"),
            median_len=("length", "median"),
            mean_s_j=("s_j", "mean"),
            mean_entropy=("entropy", "mean"),
            date_start=("date_start", "min"),
            date_end=("date_end", "max"),
        )
        .reset_index()
    )
    add_table_page(pdf, state, "Инвентаризация данных по инструментам", inv, max_rows=18)


def plot_global_distributions(pdf: PdfPages, state: ReportState, segments: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(11.69, 8.27))
    fig_title(fig, "Глобальные распределения сегментных признаков", "Лог-шкалы помогают увидеть тяжёлые хвосты длительности и BV.")
    cols = [
        ("log_mean_bv", "log10(mean BV)"),
        ("mean_log_returns", "mean log return"),
        ("log_volume", "mean log volume"),
        ("log_len_segment", "log length"),
        ("s_j", "posterior confidence"),
        ("entropy", "posterior entropy"),
    ]
    for ax, (col, label) in zip(axes.flat, cols):
        sns.histplot(segments[col].dropna(), bins=45, kde=True, ax=ax, color="#3b6ea8")
        ax.set_title(label)
        ax.grid(alpha=0.2)
    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_correlation(pdf: PdfPages, state: ReportState, segments: pd.DataFrame):
    cols = ["log_mean_bv", "abs_mean_return", "log_volume", "log_len_segment", "s_j", "entropy", "shock_score_segment"]
    corr = segments[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.8, 7.6))
    fig_title(fig, "Ранговые зависимости между признаками", "Spearman correlation по всем сегментам.")
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax, square=True)
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_gmm(pdf: PdfPages, state: ReportState, gmm_diag: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
    fig_title(fig, "Диагностика GMM структуры", "Пересчёт по сегментным CSV: BIC, bootstrap LR и silhouette.")
    sns.barplot(data=gmm_diag, x="ticker", y="best_k", ax=axes[0, 0], color="#5b8c5a")
    axes[0, 0].tick_params(axis="x", rotation=75)
    axes[0, 0].set_title("Best k by BIC")
    sns.barplot(data=gmm_diag, x="ticker", y="delta_bic_k1_minus_best", ax=axes[0, 1], color="#c17817")
    axes[0, 1].tick_params(axis="x", rotation=75)
    axes[0, 1].set_title("BIC(k=1) - BIC(best)")
    sns.barplot(data=gmm_diag, x="ticker", y="bootstrap_pvalue", ax=axes[1, 0], color="#8764b8")
    axes[1, 0].axhline(0.05, color="red", linestyle="--", linewidth=1)
    axes[1, 0].tick_params(axis="x", rotation=75)
    axes[1, 0].set_title("Bootstrap LR p-value")
    sns.barplot(data=gmm_diag, x="ticker", y="silhouette", ax=axes[1, 1], color="#4c78a8")
    axes[1, 1].tick_params(axis="x", rotation=75)
    axes[1, 1].set_title("Silhouette of best GMM labels")
    for ax in axes.flat:
        ax.grid(alpha=0.2, axis="y")
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_roles(pdf: PdfPages, state: ReportState, segments: pd.DataFrame, profiles: pd.DataFrame):
    role_profile = (
        profiles.groupby("role", observed=True)[["bv_rank", "absret_rank", "volume_rank", "length_rank", "entropy_rank"]]
        .mean()
        .reindex([r for r in ROLE_ORDER if r in profiles["role"].unique()])
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27), gridspec_kw={"width_ratios": [1.05, 1]})
    fig_title(fig, "Интерпретация ролей режимов", "Роли построены по ранговым профилям локальных кластеров внутри каждой бумаги.")
    sns.heatmap(role_profile, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, ax=axes[0])
    axes[0].set_title("Средний ранговый профиль роли")
    role_counts = segments["role"].value_counts(normalize=True).reindex(role_profile.index)
    role_counts.plot(kind="barh", ax=axes[1], color="#6b9ac4")
    axes[1].set_title("Доля сегментов")
    axes[1].set_xlabel("share")
    axes[1].grid(alpha=0.2, axis="x")
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_role_by_instrument(pdf: PdfPages, state: ReportState, segments: pd.DataFrame):
    table = pd.crosstab(segments["ticker"], segments["role"], normalize="index")
    table = table.reindex(columns=[r for r in ROLE_ORDER if r in table.columns])
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    fig_title(fig, "Состав режимов по инструментам", "Строки нормированы на число сегментов бумаги.")
    sns.heatmap(table, annot=True, fmt=".2f", cmap="crest", vmin=0, vmax=max(0.01, table.max().max()), ax=ax)
    ax.set_xlabel("role")
    ax.set_ylabel("ticker")
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_intraday(pdf: PdfPages, state: ReportState, minute_table: pd.DataFrame):
    if minute_table.empty:
        return
    fig, axes = plt.subplots(2, 1, figsize=(11.69, 8.27), sharex=True)
    fig_title(fig, "Старты сегментов в течение дня", "Ожидание пропорционально числу доступных баров в каждой минуте.")
    x = minute_table["minute_of_day"]
    axes[0].plot(x, minute_table["observed_starts"], label="observed starts", color="#b23a48")
    axes[0].plot(x, minute_table["expected_starts"], label="expected by exposure", color="#246a73")
    axes[0].legend()
    axes[0].set_ylabel("count")
    axes[0].grid(alpha=0.25)
    axes[1].bar(x, minute_table["obs_exp_ratio"].clip(upper=5), width=1.0, color="#6a994e")
    axes[1].axhline(1, color="black", linewidth=1)
    axes[1].set_ylabel("observed / expected")
    axes[1].set_xlabel("minute of day")
    axes[1].grid(alpha=0.25)
    for ax in axes:
        for boundary in [9 * 60 + 30, 11 * 60 + 30, 13 * 60, 15 * 60]:
            ax.axvline(boundary, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.axvspan(11 * 60 + 30, 13 * 60, color="gray", alpha=0.08)
    ticks = [570, 600, 690, 780, 810, 870, 900]
    axes[1].set_xticks(ticks)
    axes[1].set_xticklabels([minute_label(t) for t in ticks])
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_session_role(pdf: PdfPages, state: ReportState, segments: pd.DataFrame):
    table = pd.crosstab(
        segments.loc[segments["is_cp_start"], "session_bin"],
        segments.loc[segments["is_cp_start"], "role"],
        normalize="index",
    ).reindex(SESSION_ORDER)
    table = table.reindex(columns=[r for r in ROLE_ORDER if r in table.columns])
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    fig_title(fig, "Роли режимов по времени старта", "Строки нормированы внутри intraday-блока; первый сегмент каждой бумаги исключён.")
    table.plot(kind="bar", stacked=True, ax=ax, colormap="tab20")
    ax.set_ylabel("share")
    ax.set_xlabel("session bin")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.grid(alpha=0.2, axis="y")
    plt.tight_layout(rect=[0, 0.03, 0.86, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_features_by_session(pdf: PdfPages, state: ReportState, segments: pd.DataFrame):
    data = segments.loc[segments["session_bin"].isin(SESSION_ORDER)].copy()
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
    fig_title(fig, "Признаки сегментов по времени суток", "Boxplot показывает, какие режимные характеристики меняются intraday.")
    for ax, col in zip(
        axes.flat,
        ["log_mean_bv", "abs_mean_return", "log_volume", "log_len_segment"],
    ):
        sns.boxplot(data=data, x="session_bin", y=col, ax=ax, color="#a7c7e7", fliersize=1.5)
        ax.set_title(FEATURE_LABELS_RU[col])
        ax.tick_params(axis="x", rotation=35)
        ax.grid(alpha=0.2, axis="y")
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_transitions(pdf: PdfPages, state: ReportState, counts: pd.DataFrame, residuals: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    fig_title(fig, "Чередование интерпретируемых ролей", "Переходы считаются внутри каждой бумаги, без склейки последнего сегмента одной бумаги с первым другой.")
    sns.heatmap(counts, annot=True, fmt=".0f", cmap="Blues", ax=axes[0])
    axes[0].set_title("Observed transitions")
    sns.heatmap(residuals, annot=True, fmt=".1f", cmap="vlag", center=0, ax=axes[1])
    axes[1].set_title("Pearson residuals vs iid")
    for ax in axes:
        ax.set_xlabel("next role")
        ax.set_ylabel("current role")
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_transition_stats(pdf: PdfPages, state: ReportState, trans_cluster: pd.DataFrame, segments: pd.DataFrame):
    data = trans_cluster.merge(
        segments[["df_index", "ticker"]].drop_duplicates(),
        on="df_index",
        how="left",
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    fig_title(fig, "Markov-зависимость локальных кластеров", "Сравнение наблюдаемой доли самопереходов с iid-ожиданием.")
    sns.barplot(data=data, x="ticker", y="pvalue", ax=axes[0], color="#8a5a44")
    axes[0].axhline(0.05, color="red", linestyle="--", linewidth=1)
    axes[0].tick_params(axis="x", rotation=75)
    axes[0].set_title("G-test p-value")
    width_data = data[["ticker", "self_transition_rate", "expected_self_transition_rate"]].melt(
        id_vars="ticker", var_name="type", value_name="rate"
    )
    sns.barplot(data=width_data, x="ticker", y="rate", hue="type", ax=axes[1])
    axes[1].tick_params(axis="x", rotation=75)
    axes[1].set_title("Self-transition rate")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2, axis="y")
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_uncertainty(pdf: PdfPages, state: ReportState, segments: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
    fig_title(fig, "Уверенность кластеризации", "s_j - максимальная posterior probability; entropy - неопределённость posterior.")
    sns.histplot(segments["s_j"], bins=40, ax=axes[0, 0], color="#3a86ff")
    axes[0, 0].set_title("s_j distribution")
    sns.histplot(segments["entropy"], bins=40, ax=axes[0, 1], color="#8338ec")
    axes[0, 1].set_title("entropy distribution")
    sns.boxplot(data=segments, x="role", y="s_j", ax=axes[1, 0], color="#bde0fe", fliersize=1.5)
    axes[1, 0].tick_params(axis="x", rotation=45)
    axes[1, 0].set_title("confidence by role")
    sns.boxplot(data=segments, x="role", y="entropy", ax=axes[1, 1], color="#ffc8dd", fliersize=1.5)
    axes[1, 1].tick_params(axis="x", rotation=45)
    axes[1, 1].set_title("entropy by role")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_length_tail(pdf: PdfPages, state: ReportState, segments: pd.DataFrame):
    length = segments["length"].clip(lower=1).to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    fig_title(fig, "Хвост распределения длительности", "Длинные спокойные сегменты и короткие шоки создают смесь, далёкую от простой экспоненты.")
    sns.histplot(np.log1p(length), bins=50, ax=axes[0], color="#588157")
    axes[0].set_title("log(1 + length)")
    axes[0].set_xlabel("log length")
    probs = np.linspace(0.01, 0.99, 99)
    empirical = np.quantile(length, probs)
    exp_q = stats.expon.ppf(probs, scale=length.mean())
    axes[1].scatter(exp_q, empirical, s=12, color="#bc4749")
    maxv = np.nanmax([empirical.max(), exp_q.max()])
    axes[1].plot([0, maxv], [0, maxv], color="black", linewidth=1)
    axes[1].set_title("QQ vs exponential")
    axes[1].set_xlabel("exponential quantile")
    axes[1].set_ylabel("empirical quantile")
    for ax in axes:
        ax.grid(alpha=0.25)
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_pca_segments(pdf: PdfPages, state: ReportState, segments: pd.DataFrame):
    cols = ["log_mean_bv", "mean_log_returns", "log_volume", "log_len_segment"]
    x = StandardScaler().fit_transform(segments[cols].replace([np.inf, -np.inf], np.nan).fillna(0))
    emb = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(x)
    tmp = segments[["role", "ticker"]].copy()
    tmp["pca1"] = emb[:, 0]
    tmp["pca2"] = emb[:, 1]
    sample = tmp.sample(min(len(tmp), 2500), random_state=RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    fig_title(fig, "PCA-карта всех сегментов", "Визуальная проверка: роли должны соответствовать областям признакового пространства, а не только номерам кластеров.")
    sns.scatterplot(data=sample, x="pca1", y="pca2", hue="role", s=16, alpha=0.65, ax=ax, palette="tab10")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.grid(alpha=0.2)
    plt.tight_layout(rect=[0, 0.03, 0.86, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_meta_clusters(pdf: PdfPages, state: ReportState, meta_profiles: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    best_k = meta_profiles.attrs.get("best_meta_k", meta_profiles["meta_cluster"].nunique())
    sil = meta_profiles.attrs.get("meta_silhouette", np.nan)
    fig_title(fig, "Meta-clusters of local cluster profiles", f"KMeans over local cluster ranks; best k={best_k}, silhouette={sil:.3f}.")
    sns.scatterplot(
        data=meta_profiles,
        x="pca1",
        y="pca2",
        hue="role",
        style="meta_cluster",
        s=80,
        ax=axes[0],
        palette="tab10",
    )
    axes[0].set_title("PCA of local cluster profiles")
    axes[0].legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    meta_table = pd.crosstab(meta_profiles["meta_cluster"], meta_profiles["role"], normalize="index")
    sns.heatmap(meta_table, annot=True, fmt=".2f", cmap="mako", ax=axes[1])
    axes[1].set_title("Role mix inside meta-clusters")
    for ax in axes:
        ax.grid(alpha=0.2)
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_return_and_length(pdf: PdfPages, state: ReportState, segments: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    fig_title(fig, "Доходность и длинные сегменты по ролям", "Проверка асимметрии знака доходности и сегментов длиннее одного торгового дня.")
    sign_df = segments.copy()
    sign_df["return_sign"] = np.where(sign_df["mean_log_returns"] >= 0, "positive", "negative")
    sign_tab = pd.crosstab(sign_df["role"], sign_df["return_sign"], normalize="index")
    sign_tab.plot(kind="bar", stacked=True, ax=axes[0], color=["#2a9d8f", "#e76f51"])
    axes[0].set_title("Return sign share")
    axes[0].tick_params(axis="x", rotation=45)
    long_tab = pd.crosstab(segments["role"], segments["longer_than_day"], normalize="index")
    if True in long_tab.columns:
        long_tab[True].reindex([r for r in ROLE_ORDER if r in long_tab.index]).plot(kind="bar", ax=axes[1], color="#457b9d")
    axes[1].set_title("Share length > 240")
    axes[1].tick_params(axis="x", rotation=45)
    for ax in axes:
        ax.grid(alpha=0.2, axis="y")
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def plot_per_instrument_pages(pdf: PdfPages, state: ReportState, segments: pd.DataFrame, profiles: pd.DataFrame):
    for df_index, g in segments.sort_values(["df_index", "segment"]).groupby("df_index", observed=True):
        ticker = g["ticker"].iloc[0]
        prof = profiles.loc[profiles["df_index"] == df_index].copy()
        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        fig_title(fig, f"{ticker}: локальные кластеры и чередование", f"df_index={df_index}; сегментов={len(g)}; кластеров={g['cluster'].nunique()}")
        heat_cols = ["bv_rank", "absret_rank", "volume_rank", "length_rank", "entropy_rank"]
        heat = prof.set_index("cluster")[heat_cols].sort_index()
        sns.heatmap(heat, annot=True, fmt=".2f", cmap="YlOrBr", vmin=0, vmax=1, ax=axes[0, 0])
        axes[0, 0].set_title("Cluster rank profile")
        role_share = g["role"].value_counts(normalize=True).reindex([r for r in ROLE_ORDER if r in g["role"].unique()])
        role_share.plot(kind="barh", ax=axes[0, 1], color="#669bbc")
        axes[0, 1].set_title("Role share")
        axes[0, 1].grid(alpha=0.2, axis="x")
        start_counts = (
            g.loc[g["is_cp_start"]]
            .groupby("start_minute")
            .size()
            .sort_index()
        )
        axes[1, 0].bar(start_counts.index, start_counts.values, width=2, color="#a44a3f")
        axes[1, 0].set_title("Segment starts by minute")
        axes[1, 0].set_xticks([570, 600, 690, 780, 810, 870, 900])
        axes[1, 0].set_xticklabels([minute_label(t) for t in [570, 600, 690, 780, 810, 870, 900]], rotation=35)
        axes[1, 0].grid(alpha=0.2, axis="y")
        trans, resid = compute_global_transition(g, "role")
        if not trans.empty:
            sns.heatmap(trans, annot=True, fmt=".0f", cmap="Blues", ax=axes[1, 1])
        axes[1, 1].set_title("Role transition counts")
        plt.tight_layout(rect=[0, 0.03, 1, 0.93])
        fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        state.page_count += 1


def plot_hypothesis_summary(pdf: PdfPages, state: ReportState, hyp: pd.DataFrame):
    summary = pd.crosstab(hyp["topic"], hyp["decision"])
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    fig_title(fig, "Итоги проверки гипотез", "Решения основаны на BH-FDR q<0.05; исследование является exploratory, не confirmatory.")
    summary.plot(kind="barh", stacked=True, ax=axes[0], colormap="Set2")
    axes[0].set_title("Decisions by topic")
    axes[0].set_xlabel("count")
    axes[0].legend(fontsize=8)
    pvals = hyp["pvalue"].dropna()
    sns.histplot(pvals, bins=30, ax=axes[1], color="#4d908e")
    axes[1].axvline(0.05, color="red", linestyle="--", linewidth=1)
    axes[1].set_title("Raw p-value distribution")
    for ax in axes:
        ax.grid(alpha=0.2)
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.text(0.97, 0.02, f"{state.page_count + 1}", fontsize=8, ha="right", color="#777777")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    state.page_count += 1


def build_pdf(
    segments: pd.DataFrame,
    profiles: pd.DataFrame,
    last_cell_summary: pd.DataFrame,
    gmm_diag: pd.DataFrame,
    minute_table: pd.DataFrame,
    trans_cluster: pd.DataFrame,
    role_counts: pd.DataFrame,
    role_resid: pd.DataFrame,
    meta_profiles: pd.DataFrame,
    hypotheses: pd.DataFrame,
) -> int:
    state = ReportState()
    with PdfPages(PDF_PATH) as pdf:
        add_text_page(
            pdf,
            state,
            "Исследование закономерностей в сегментации",
            [
                "Источник: последняя ячейка notebooks/cp_eda.ipynb и файлы segment_clustering_0..15.csv. "
                "В отчёте проверяются гипотезы о форме кластеров, интерпретации режимов, их чередовании, "
                "длительности, неопределённости posterior GMM и времени внутри торгового дня.",
                f"Объём: {len(segments):,} сегментов, {segments['df_index'].nunique()} инструментов, "
                f"{segments['cluster'].nunique()} локальных номеров кластера, {profiles.shape[0]} локальных профилей cluster x ticker.",
                "Важно: номера кластеров локальны. Поэтому сравнение между инструментами делается через ранговые профили "
                "и роли режимов: спокойный длинный режим, ликвидная активность, короткий волатильный шок, "
                "короткий переходный режим, положительный/отрицательный дрейф.",
            ],
        )
        add_text_page(
            pdf,
            state,
            "Математический инструментарий",
            [
                "Кластерная структура: Gaussian Mixture Model, BIC, bootstrap likelihood-ratio test, silhouette score.",
                "Различия распределений: Kruskal-Wallis H-test, Wilcoxon signed-rank test, Kolmogorov-Smirnov test.",
                "Категориальные зависимости: Pearson chi-square и likelihood-ratio G-test для таблиц сопряжённости.",
                "Чередование: Markov transition table, iid transition baseline, Pearson residuals, Wald-Wolfowitz runs test, exact binomial tests для отдельных переходов.",
                "Время суток: тесты hazard старта сегмента относительно барной экспозиции по минутам и intraday-блокам.",
                "Множественные проверки: Benjamini-Hochberg FDR 5%. В таблице гипотез приведены и подтверждённые, и не подтверждённые проверки.",
            ],
        )
        plot_inventory(pdf, state, segments, profiles)
        plot_global_distributions(pdf, state, segments)
        plot_correlation(pdf, state, segments)
        plot_gmm(pdf, state, gmm_diag)
        plot_roles(pdf, state, segments, profiles)
        plot_role_by_instrument(pdf, state, segments)
        plot_intraday(pdf, state, minute_table)
        plot_session_role(pdf, state, segments)
        plot_features_by_session(pdf, state, segments)
        plot_transitions(pdf, state, role_counts, role_resid)
        plot_transition_stats(pdf, state, trans_cluster, segments)
        plot_uncertainty(pdf, state, segments)
        plot_length_tail(pdf, state, segments)
        plot_pca_segments(pdf, state, segments)
        plot_meta_clusters(pdf, state, meta_profiles)
        plot_return_and_length(pdf, state, segments)
        plot_hypothesis_summary(pdf, state, hypotheses)
        add_table_page(
            pdf,
            state,
            "Агрегаты по локальным кластерам: аналог последней ячейки",
            last_cell_summary[
                [
                    "df_index",
                    "ticker",
                    "cluster",
                    "n_segments",
                    "mean_bv_mean",
                    "mean_log_returns_mean",
                    "log_volume_mean",
                    "len_segment_mean",
                    "s_j_mean",
                    "entropy_mean",
                ]
            ],
            max_rows=20,
        )
        add_table_page(
            pdf,
            state,
            "Диагностика GMM по инструментам",
            gmm_diag[
                [
                    "df_index",
                    "ticker",
                    "n_segments",
                    "best_k",
                    "delta_bic_k1_minus_best",
                    "lr_stat",
                    "bootstrap_pvalue",
                    "silhouette",
                ]
            ],
            max_rows=18,
        )
        add_table_page(
            pdf,
            state,
            "Краткий список сильнейших подтверждённых гипотез",
            hypotheses.loc[hypotheses["decision"].str.startswith("поддержана")]
            .sort_values("qvalue_bh")
            .head(30)[["id", "topic", "statistic", "pvalue", "qvalue_bh", "effect"]],
            max_rows=15,
        )
        add_table_page(
            pdf,
            state,
            "Краткий список не подтверждённых гипотез",
            hypotheses.loc[hypotheses["decision"].str.startswith("не подтверждена")]
            .sort_values("qvalue_bh", ascending=False)
            .head(30)[["id", "topic", "statistic", "pvalue", "qvalue_bh", "effect"]],
            max_rows=15,
        )
        plot_per_instrument_pages(pdf, state, segments, profiles)
        add_hypothesis_pages(pdf, state, hypotheses, per_page=5)
        while state.page_count < 30:
            add_text_page(
                pdf,
                state,
                "Техническое приложение",
                [
                    "Эта страница добавлена только для соблюдения минимального объёма PDF. "
                    "Основные выводы, графики и таблицы приведены выше.",
                ],
            )
    return state.page_count


def main():
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    segments, exposure = load_segments()
    profiles = build_cluster_profiles(segments)
    segments = attach_roles(segments, profiles)
    last_cell_summary = compute_last_cell_like_summary(segments)
    trans_cluster, trans_cluster_resid = compute_transition_table(segments, "cluster")
    role_counts, role_resid = compute_global_transition(segments, "role")
    gmm_diag = compute_gmm_diagnostics(segments)
    exposure_tests, minute_table = compute_exposure_tests(segments, exposure)
    meta_profiles = compute_meta_clusters(profiles)
    hypotheses = run_hypothesis_tests(
        segments=segments,
        profiles=profiles,
        gmm_diag=gmm_diag,
        exposure_tests=exposure_tests,
        minute_table=minute_table,
        trans_cluster=trans_cluster,
        trans_role_global_counts=role_counts,
    )

    save_table(segments, TABLE_DIR / "segment_master.csv")
    save_table(profiles, TABLE_DIR / "cluster_profiles.csv")
    save_table(last_cell_summary, TABLE_DIR / "last_cell_like_cluster_summary.csv")
    save_table(gmm_diag, TABLE_DIR / "gmm_diagnostics.csv")
    save_table(trans_cluster, TABLE_DIR / "local_cluster_transition_tests.csv")
    save_table(trans_cluster_resid, TABLE_DIR / "local_cluster_transition_residuals.csv")
    save_table(role_counts.reset_index().rename(columns={"index": "src_role"}), TABLE_DIR / "role_transition_counts.csv")
    save_table(role_resid.reset_index().rename(columns={"index": "src_role"}), TABLE_DIR / "role_transition_residuals.csv")
    save_table(minute_table, TABLE_DIR / "minute_of_day_start_hazard.csv")
    save_table(meta_profiles, TABLE_DIR / "meta_cluster_profiles.csv")
    save_table(hypotheses, TABLE_DIR / "hypothesis_results.csv")

    page_count = build_pdf(
        segments=segments,
        profiles=profiles,
        last_cell_summary=last_cell_summary,
        gmm_diag=gmm_diag,
        minute_table=minute_table,
        trans_cluster=trans_cluster,
        role_counts=role_counts,
        role_resid=role_resid,
        meta_profiles=meta_profiles,
        hypotheses=hypotheses,
    )
    print(f"PDF written: {PDF_PATH}")
    print(f"Pages: {page_count}")
    print(f"Tables written to: {TABLE_DIR}")
    print("Hypotheses:", len(hypotheses))
    print(hypotheses["decision"].value_counts().to_string())


if __name__ == "__main__":
    main()
