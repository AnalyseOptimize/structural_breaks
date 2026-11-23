#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Empirical feature-importance research for CatBoost CPI and Logistic Regression.

The script is intentionally self-contained. It:

* selects the freshest non-empty input files by filename pattern;
* writes diagnostics for table schemas and ranges before doing interpretation;
* reconstructs per-dataset/per-fold Logistic Regression coefficients from saved
  joblib models when those artifacts are available;
* computes global, dataset-level, fold-level, family-level, lag-level, sign,
  significance, similarity, divergence-typology, and robust-ranking summaries;
* saves all intermediate tables, figures, a Markdown report, a PDF report, and a
  machine-readable JSON summary.

Run from the repository root:

    .venv/bin/python run_feature_importance_research.py
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import textwrap
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from statsmodels.stats.multitest import multipletests


sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


REQUIRED_TABLES = {
    "catboost_cpi_summary": "catboost_cpi_summary_0005.csv",
    "catboost_cpi_by_fold": "catboost_cpi_by_fold_0005.csv",
    "catboost_cpi_errors": "catboost_cpi_errors_0005.csv",
    "catboost_cpi_signed_extremes": "catboost_cpi_signed_extremes_0005.csv",
    "ranked_joint": "feature_importance_ranked_logreg_0006_catboost_cpi_0005.csv",
    "logreg_odds_summary": "logreg_odds_summary_0006.csv",
    "logreg_signed_extremes": "logreg_signed_extremes_0006.csv",
}

SOURCE_FILES = {
    "cpi_py": "cpi.py",
    "features_py": "features.py",
}

LOGREG_RUN = "0006"
CATBOOST_RUN = "0005"
TARGET_NAME = "cp"
CP_TEMPLATE = "HFT_cp_{df_index}_1000_0.0001.npy"
LAGS = 5
H = 1
K_FOLDS = 5
EXCLUDED_FEATURES = ["prev_day_close", "price_upper_limit", "price_lower_limit", "zero_returns"]

TOP_KS = [5, 10, 15, 20]


@dataclass
class SelectedFile:
    key: str
    path: Path | None
    candidates: list[Path]
    error: str | None = None


def find_repo_root(start: Path | None = None) -> Path:
    start = Path(start or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "src").exists() and (candidate / "data").exists():
            return candidate
    return start


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "outputs": output_dir,
        "tables": output_dir / "tables",
        "figures": output_dir / "figures",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def rel(path: Path | None, root: Path) -> str:
    if path is None:
        return ""
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except Exception:
        return str(path)


def normalized_name_for_duplicate_matching(filename: str) -> str:
    path = Path(filename)
    stem = re.sub(r"\(\d+\)$", "", path.stem)
    return stem + path.suffix


def iter_candidate_files(root: Path, wanted_name: str) -> list[Path]:
    wanted_norm = normalized_name_for_duplicate_matching(wanted_name)
    ignored = {".git", ".venv", "__pycache__", "outputs"}
    candidates: list[Path] = []
    for path in root.rglob("*"):
        if any(part in ignored for part in path.parts):
            continue
        if not path.is_file():
            continue
        if normalized_name_for_duplicate_matching(path.name) == wanted_norm:
            candidates.append(path)
    return sorted(candidates)


def choose_best_file(root: Path, key: str, wanted_name: str) -> SelectedFile:
    candidates = iter_candidate_files(root, wanted_name)
    if not candidates:
        return SelectedFile(key=key, path=None, candidates=[], error=f"No file matching {wanted_name}")

    def score(path: Path) -> tuple[int, float, int]:
        stat = path.stat()
        return (int(stat.st_size > 0), stat.st_mtime, stat.st_size)

    best = sorted(candidates, key=score, reverse=True)[0]
    return SelectedFile(key=key, path=best, candidates=candidates)


def read_csv_safely(selected: SelectedFile) -> tuple[pd.DataFrame, str | None]:
    if selected.path is None:
        return pd.DataFrame(), selected.error or "Missing file"
    try:
        df = pd.read_csv(selected.path)
        return df, None
    except Exception as exc:
        return pd.DataFrame(), f"{type(exc).__name__}: {exc}"


def compact_json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.ndarray, list, tuple)):
        return [compact_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): compact_json_value(v) for k, v in value.items()}
    if pd.isna(value) if not isinstance(value, (str, bytes, dict, list, tuple)) else False:
        return None
    return value


def save_table(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    return path


def finite_numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values[np.isfinite(values)]


def safe_corr(
    x: Iterable[float],
    y: Iterable[float],
    method: str = "spearman",
) -> float:
    xx = pd.to_numeric(pd.Series(x), errors="coerce")
    yy = pd.to_numeric(pd.Series(y), errors="coerce")
    mask = np.isfinite(xx) & np.isfinite(yy)
    xx = xx[mask]
    yy = yy[mask]
    if len(xx) < 3 or xx.nunique(dropna=True) < 2 or yy.nunique(dropna=True) < 2:
        return float("nan")
    if method == "spearman":
        return float(stats.spearmanr(xx, yy).correlation)
    if method == "kendall":
        return float(stats.kendalltau(xx, yy).correlation)
    if method == "pearson":
        return float(stats.pearsonr(xx, yy)[0])
    raise ValueError(method)


def minmax(values: Iterable[float]) -> pd.Series:
    s = pd.to_numeric(pd.Series(values), errors="coerce")
    finite = s[np.isfinite(s)]
    out = pd.Series(np.zeros(len(s), dtype=float), index=s.index)
    if finite.empty:
        out[:] = np.nan
        return out
    lo, hi = finite.min(), finite.max()
    if np.isclose(hi, lo):
        out[np.isfinite(s)] = 1.0
        out[~np.isfinite(s)] = 0.0
        return out
    out = (s - lo) / (hi - lo)
    return out.fillna(0.0)


def rank_desc(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").rank(ascending=False, method="average")


def top_features(df: pd.DataFrame, value_col: str, k: int, ascending: bool = False) -> list[str]:
    if df.empty or value_col not in df.columns or "feature" not in df.columns:
        return []
    values = pd.to_numeric(df[value_col], errors="coerce")
    ordered = df.assign(_value=values).dropna(subset=["_value"]).sort_values("_value", ascending=ascending)
    return ordered["feature"].astype(str).head(k).tolist()


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    a, b = set(left), set(right)
    if not a and not b:
        return float("nan")
    return len(a & b) / len(a | b)


def overlap_fraction(left: Iterable[str], right: Iterable[str], denom: int | None = None) -> float:
    a, b = set(left), set(right)
    denom = denom or min(len(a), len(b))
    if denom == 0:
        return float("nan")
    return len(a & b) / denom


def rbo_score(left: list[str], right: list[str], p: float = 0.9) -> float:
    """Finite-depth rank-biased overlap approximation."""
    if not left or not right:
        return float("nan")
    depth = max(len(left), len(right))
    left_seen: set[str] = set()
    right_seen: set[str] = set()
    total = 0.0
    for d in range(1, depth + 1):
        if d <= len(left):
            left_seen.add(left[d - 1])
        if d <= len(right):
            right_seen.add(right[d - 1])
        total += (p ** (d - 1)) * len(left_seen & right_seen) / d
    return float((1.0 - p) * total)


def sign_entropy(positive_share: float) -> float:
    p = float(positive_share)
    if not np.isfinite(p):
        return float("nan")
    p = min(max(p, 0.0), 1.0)
    if p in {0.0, 1.0}:
        return 0.0
    return float(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)))


def coefficient_of_variation(mean: float, std: float) -> float:
    if not np.isfinite(mean) or abs(mean) < 1e-12 or not np.isfinite(std):
        return float("nan")
    return float(abs(std / mean))


def parse_lag(feature: str) -> tuple[str, int | None]:
    match = re.match(r"^(.*)_lag([1-9]\d*)$", str(feature))
    if match:
        return match.group(1), int(match.group(2))
    return str(feature), None


def feature_family(feature: str) -> str:
    base, lag = parse_lag(feature)
    f = base

    if f in {"hour", "minute"}:
        family = "Time-of-day"
    elif f in {
        "rv",
        "bv",
        "abs_log_returns",
        "log_returns",
        "std_close",
        "bv_std",
    }:
        family = "Volatility / realized variation"
    elif f in {
        "historical_bv_max",
        "historical_bv_min",
        "historical_abs_log_returns_max",
        "historical_abs_log_returns_min",
        "historical_bv_quantile_99",
        "historical_bv_quantile_999",
    }:
        family = "Historical extremes"
    elif "quantile_" in f and "breach" in f:
        family = "Quantile breaches"
    elif f in {"cp_last_5", "cp_last_10"}:
        family = "Recent structural breaks"
    elif f in {
        "range",
        "close_location",
        "close_minus_open",
        "high_minus_close",
        "close_minus_low",
    }:
        family = "Price geometry / candle structure"
    elif f in {
        "log_volume",
        "volume",
        "nonzero_volume",
        "zero_returns",
        "zero__returns_frac_3",
        "zero__returns_frac_5",
        "zero__returns_frac_10",
        "amihud",
    }:
        family = "Liquidity / volume"
    elif f in {
        "prev_day_close",
        "price_upper_limit",
        "price_lower_limit",
        "distance_up",
        "distance_low",
    }:
        family = "Price limits"
    elif f == "gap":
        family = "Gaps"
    elif f in {"mom_2", "mom_5", "mom_10", "acc_2_5", "acc_5_10"}:
        family = "Momentum / acceleration"
    elif f in {
        "close_ewma12",
        "close_ewma26",
        "bv_ewma12",
        "bv_ewma26",
        "macd_price",
        "signal_price",
        "macd_bv",
        "signal_bv",
    }:
        family = "EWMA / MACD"
    elif f in {
        "upper_bollinger_bound",
        "lower_bollinger_bound",
        "close_bollinger",
        "bollinger_width",
    }:
        family = "Bollinger / range position"
    elif f in {"k_14", "slow_k14", "rs_5", "rs_10", "rsi_5", "rsi_10", "g", "d", "low_min_last14", "high_max_last14"}:
        family = "Oscillators / RSI"
    elif f in {"rolling_breach_rate3", "rolling_breach_rate5", "tailcount3", "tailcount5"}:
        family = "Tailcount / local exceedance"
    else:
        family = "Other / unclassified"
    return family


def add_feature_metadata(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "feature" not in df.columns:
        return df.copy()
    out = df.copy()
    parsed = out["feature"].astype(str).map(parse_lag)
    out["base_feature"] = parsed.map(lambda x: x[0])
    out["lag"] = parsed.map(lambda x: x[1])
    out["is_lagged"] = out["lag"].notna()
    out["family"] = out["feature"].astype(str).map(feature_family)
    return out


def normalize_within_group(
    df: pd.DataFrame,
    group_cols: list[str],
    value_col: str,
    out_col: str,
) -> pd.DataFrame:
    out = df.copy()
    values = pd.to_numeric(out[value_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    denom = values.groupby([out[c] for c in group_cols]).transform("sum")
    out[out_col] = np.where(denom > 0, values / denom, 0.0)
    return out


def column_match(columns: Iterable[str], keywords: list[str], anti_keywords: list[str] | None = None) -> str | None:
    anti_keywords = anti_keywords or []
    cols = list(columns)
    scored: list[tuple[int, int, str]] = []
    for col in cols:
        low = col.lower()
        if any(anti in low for anti in anti_keywords):
            continue
        score = sum(1 for keyword in keywords if keyword.lower() in low)
        if score:
            scored.append((score, -len(col), col))
    if not scored:
        return None
    return sorted(scored, reverse=True)[0][2]


def build_column_mapping(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    role_patterns = {
        "feature": (["feature"], []),
        "dataset": (["df_index"], []),
        "fold": (["fold"], []),
        "catboost_cpi": (["cpi"], ["abs", "rank"]),
        "catboost_cpi_abs": (["cpi", "abs"], ["rank"]),
        "catboost_cpi_rank": (["rank", "cpi"], []),
        "catboost_se": (["se"], []),
        "catboost_p_value": (["p_value"], []),
        "catboost_positive_share": (["positive", "share"], []),
        "logreg_coef": (["coef"], ["std"]),
        "logreg_odds_ratio": (["odds_ratio"], []),
        "logreg_log_odds_1sd": (["log_odds_1sd"], ["abs"]),
        "logreg_abs_effect": (["log_odds_1sd", "abs"], []),
        "logreg_rank": (["rank", "logreg"], []),
        "logreg_positive_share": (["positive_share"], []),
        "adjusted_p_value": (["adjusted", "p"], []),
    }
    rows = []
    for table_name, df in tables.items():
        for role, (keywords, anti_keywords) in role_patterns.items():
            rows.append(
                {
                    "table": table_name,
                    "role": role,
                    "matched_column": column_match(df.columns, keywords, anti_keywords) if not df.empty else None,
                    "available_columns": ", ".join(map(str, df.columns)) if not df.empty else "",
                }
            )
    return pd.DataFrame(rows)


def build_diagnostics(
    root: Path,
    selections: dict[str, SelectedFile],
    tables: dict[str, pd.DataFrame],
    read_errors: dict[str, str | None],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    file_rows = []
    schema_rows = []
    missing_rows = []
    range_rows = []

    for key, selected in selections.items():
        chosen = selected.path
        file_rows.append(
            {
                "key": key,
                "selected_path": rel(chosen, root) if chosen else "",
                "selected_size_bytes": chosen.stat().st_size if chosen and chosen.exists() else np.nan,
                "selected_mtime": pd.to_datetime(chosen.stat().st_mtime, unit="s").isoformat() if chosen and chosen.exists() else "",
                "n_candidates": len(selected.candidates),
                "candidates": "; ".join(rel(path, root) for path in selected.candidates),
                "read_error": read_errors.get(key) or selected.error or "",
            }
        )

    for key, df in tables.items():
        schema_rows.append(
            {
                "table": key,
                "rows": int(df.shape[0]),
                "columns": int(df.shape[1]),
                "column_names": ", ".join(map(str, df.columns)),
                "duplicate_rows": int(df.duplicated().sum()) if not df.empty else 0,
                "unique_features": int(df["feature"].nunique()) if "feature" in df.columns else np.nan,
                "unique_datasets": int(df["df_index"].nunique()) if "df_index" in df.columns else np.nan,
                "unique_folds": int(df["fold"].nunique()) if "fold" in df.columns else np.nan,
                "head_json": df.head(5).to_json(orient="records", force_ascii=False) if not df.empty else "[]",
            }
        )
        if not df.empty:
            for col in df.columns:
                missing_rows.append(
                    {
                        "table": key,
                        "column": col,
                        "missing": int(df[col].isna().sum()),
                        "missing_share": float(df[col].isna().mean()),
                        "dtype": str(df[col].dtype),
                    }
                )
            for col in df.select_dtypes(include=[np.number]).columns:
                values = finite_numeric(df[col])
                range_rows.append(
                    {
                        "table": key,
                        "column": col,
                        "count_finite": int(values.size),
                        "min": float(values.min()) if not values.empty else np.nan,
                        "p01": float(values.quantile(0.01)) if not values.empty else np.nan,
                        "median": float(values.median()) if not values.empty else np.nan,
                        "mean": float(values.mean()) if not values.empty else np.nan,
                        "p99": float(values.quantile(0.99)) if not values.empty else np.nan,
                        "max": float(values.max()) if not values.empty else np.nan,
                    }
                )

    return (
        pd.DataFrame(file_rows),
        pd.DataFrame(schema_rows),
        pd.DataFrame(missing_rows),
        pd.DataFrame(range_rows),
    )


def exp_clip(values: Any, clip: float = 50.0) -> Any:
    return np.exp(np.clip(values, -clip, clip))


def build_can_cp(cp: np.ndarray, min_segment: int = 5) -> np.ndarray:
    cp = np.asarray(cp, dtype=int)
    can_cp = np.zeros(cp.size, dtype=int)
    last_cp = 0
    for idx, is_cp in enumerate(cp):
        can_cp[idx] = int(idx - last_cp >= min_segment)
        if is_cp:
            last_cp = idx
    return can_cp


def add_cp_target(df: pd.DataFrame, change_points: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    out[TARGET_NAME] = 0
    cp_indices = np.asarray(change_points, dtype=int) + 1
    cp_indices = cp_indices[(0 <= cp_indices) & (cp_indices < len(out))]
    out.loc[cp_indices, TARGET_NAME] = 1
    out["can_cp"] = build_can_cp(out[TARGET_NAME].to_numpy())
    return out


def exclude_features(dataset: Any, excluded_features: list[str]) -> Any:
    excluded_set = set(excluded_features)
    dataset.available_features = [name for name in dataset.available_features if name not in excluded_set]
    return dataset


def compact_dataset(dataset: Any) -> Any:
    keep_columns = list(dict.fromkeys([*dataset.available_features, dataset.target_name, "can_cp"]))
    dataset.data = dataset.data.loc[:, keep_columns].copy()
    return dataset


def subset_to_numpy(dataset: Any, subset: Any) -> tuple[np.ndarray, np.ndarray]:
    idx = np.asarray(list(subset.indices), dtype=int)
    x = dataset.data.iloc[idx][dataset.available_features].to_numpy(dtype=float)
    y = dataset.data.iloc[idx + dataset.h][dataset.target_name].to_numpy(dtype=int)
    return x, y


def subset_targets_and_can_cp(dataset: Any, subset: Any) -> tuple[np.ndarray, np.ndarray]:
    idx = np.asarray(list(subset.indices), dtype=int)
    target_idx = idx + dataset.h
    y = dataset.data.iloc[target_idx][dataset.target_name].to_numpy(dtype=int)
    can_cp = dataset.data.iloc[target_idx]["can_cp"].to_numpy(dtype=bool)
    return y, can_cp


def get_fold_data_from_dataset(dataset: Any, purged_cv_factory: Callable, fold_id: int) -> dict[str, Any]:
    for current_fold_id, (train_data, test_data) in enumerate(purged_cv_factory(K_FOLDS, LAGS, dataset), start=1):
        if current_fold_id != fold_id:
            continue
        x_train, y_train = subset_to_numpy(dataset, train_data)
        y_train, train_can_cp = subset_targets_and_can_cp(dataset, train_data)
        train_mask = np.isfinite(x_train).all(axis=1) & np.isfinite(y_train) & train_can_cp
        return {
            "feature_names": list(dataset.available_features),
            "X_train": x_train[train_mask],
            "y_train": y_train[train_mask],
        }
    raise KeyError(f"fold_id={fold_id} not found")


def load_project_dataset(root: Path, df_index: int, data_files: list[Path], data_cls: Callable) -> tuple[Any, Path]:
    from utils.utils import calculate_returns

    csv_path = data_files[df_index]
    raw = pd.read_csv(csv_path, encoding="utf-8-sig")
    if "time" in raw.columns:
        raw["time"] = pd.to_datetime(raw["time"])
        raw = raw.sort_values("time").reset_index(drop=True)
    returns = calculate_returns(raw)
    cp_path = root / "out" / CP_TEMPLATE.format(df_index=df_index)
    if not cp_path.exists():
        raise FileNotFoundError(cp_path)
    returns = add_cp_target(returns, np.load(cp_path).astype(int))
    dataset = data_cls(returns, lags=LAGS, target_name=TARGET_NAME, h=H)
    exclude_features(dataset, EXCLUDED_FEATURES)
    compact_dataset(dataset)
    return dataset, csv_path


def discover_model_artifacts(root: Path) -> tuple[Path, list[int], list[int]]:
    logreg_dir = root / "src" / "prediction" / "out" / f"logreg_classification_{LOGREG_RUN}"
    df_indices = []
    fold_ids = set()
    if logreg_dir.exists():
        for df_dir in sorted(logreg_dir.glob("df_*")):
            match = re.match(r"df_(\d+)$", df_dir.name)
            if not match:
                continue
            df_indices.append(int(match.group(1)))
            for fold_path in df_dir.glob("fold_*.joblib"):
                fold_match = re.match(r"fold_(\d+)\.joblib$", fold_path.name)
                if fold_match:
                    fold_ids.add(int(fold_match.group(1)))
    return logreg_dir, sorted(df_indices), sorted(fold_ids)


def reconstruct_logreg_odds(
    root: Path,
    tables_dir: Path,
    *,
    reuse_cache: bool = False,
    sample_rows_per_dataset: int = 3000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Rebuild per-fold logreg coefficient table from saved joblib artifacts.

    Returns raw odds rows, dataset info, sampled feature values, and limitations.
    """
    cache_path = tables_dir / "logreg_odds_by_model.csv"
    sample_cache_path = tables_dir / "feature_value_sample.csv"
    info_cache_path = tables_dir / "logreg_reconstruction_dataset_info.csv"
    if reuse_cache and cache_path.exists():
        raw = pd.read_csv(cache_path)
        sample = pd.read_csv(sample_cache_path) if sample_cache_path.exists() else pd.DataFrame()
        info = pd.read_csv(info_cache_path) if info_cache_path.exists() else pd.DataFrame()
        return raw, info, sample, []

    limitations: list[str] = []
    try:
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from utils.data import Data, PurgedCV
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), [f"Cannot import local data pipeline: {exc}"]

    logreg_dir, df_indices, fold_ids = discover_model_artifacts(root)
    data_files = sorted((root / "data").glob("*.csv"))
    if not logreg_dir.exists():
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), [f"Missing logreg model directory: {logreg_dir}"]
    if not df_indices or not fold_ids:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), ["No df_*/fold_*.joblib artifacts found for logreg."]
    if len(data_files) <= max(df_indices):
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), ["Not enough data/*.csv files to rebuild fold features."]

    rows: list[dict[str, Any]] = []
    info_rows: list[dict[str, Any]] = []
    sample_frames: list[pd.DataFrame] = []
    rng = np.random.default_rng(random_state)

    for df_index in df_indices:
        try:
            dataset, csv_path = load_project_dataset(root, df_index, data_files, Data)
        except Exception as exc:
            limitations.append(f"Failed to load dataset {df_index}: {type(exc).__name__}: {exc}")
            continue

        feature_names = list(dataset.available_features)
        data_matrix = dataset.data[feature_names].replace([np.inf, -np.inf], np.nan)
        finite_mask = np.isfinite(data_matrix.to_numpy(dtype=float)).all(axis=1)
        finite_idx = np.flatnonzero(finite_mask)
        if finite_idx.size:
            chosen = finite_idx if finite_idx.size <= sample_rows_per_dataset else rng.choice(finite_idx, sample_rows_per_dataset, replace=False)
            sample = data_matrix.iloc[chosen].copy()
            sample.insert(0, "df_index", df_index)
            sample_frames.append(sample)

        info_rows.append(
            {
                "df_index": df_index,
                "csv_path": rel(csv_path, root),
                "rows_after_feature_engineering": int(len(dataset.data)),
                "n_features": int(len(feature_names)),
                "sampled_feature_rows": int(min(finite_idx.size, sample_rows_per_dataset)),
            }
        )

        for fold_id in fold_ids:
            model_path = logreg_dir / f"df_{df_index}" / f"fold_{fold_id:04d}.joblib"
            if not model_path.exists():
                limitations.append(f"Missing model file: {rel(model_path, root)}")
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = joblib.load(model_path)
            except Exception as exc:
                limitations.append(f"Failed to load {rel(model_path, root)}: {type(exc).__name__}: {exc}")
                continue
            if not hasattr(model, "coef_"):
                limitations.append(f"Model has no coef_: {rel(model_path, root)}")
                continue
            try:
                fold_data = get_fold_data_from_dataset(dataset, PurgedCV, fold_id)
                coef = np.asarray(model.coef_, dtype=float).reshape(-1)
                classes = np.asarray(getattr(model, "classes_", [0, 1]))
                if len(classes) == 2 and classes[1] != 1 and classes[0] == 1:
                    coef = -coef
                fold_features = fold_data["feature_names"]
                if len(coef) != len(fold_features):
                    raise ValueError(f"coef length {len(coef)} != n_features {len(fold_features)}")
                train_std = np.nanstd(fold_data["X_train"], axis=0)
                train_std[~np.isfinite(train_std)] = np.nan
                train_std[train_std == 0] = np.nan
                log_odds_1sd = coef * train_std
                for feature, beta, std, beta_1sd in zip(fold_features, coef, train_std, log_odds_1sd):
                    rows.append(
                        {
                            "df_index": df_index,
                            "fold": fold_id,
                            "feature": feature,
                            "coef": float(beta),
                            "train_std": float(std) if np.isfinite(std) else np.nan,
                            "odds_ratio_unit": float(exp_clip(beta)),
                            "log_odds_1sd": float(beta_1sd) if np.isfinite(beta_1sd) else np.nan,
                            "abs_log_odds_1sd": float(abs(beta_1sd)) if np.isfinite(beta_1sd) else np.nan,
                            "odds_ratio_1sd": float(exp_clip(beta_1sd)) if np.isfinite(beta_1sd) else np.nan,
                        }
                    )
            except Exception as exc:
                limitations.append(f"Failed coefficient extraction for df={df_index}, fold={fold_id}: {type(exc).__name__}: {exc}")
            finally:
                del model
                gc.collect()

        del dataset
        gc.collect()

    raw = add_feature_metadata(pd.DataFrame(rows))
    info = pd.DataFrame(info_rows)
    sample_values = pd.concat(sample_frames, ignore_index=True) if sample_frames else pd.DataFrame()
    if not raw.empty:
        save_table(raw, cache_path)
    if not info.empty:
        save_table(info, info_cache_path)
    if not sample_values.empty:
        save_table(sample_values, sample_cache_path)
    return raw, info, sample_values, limitations


def nanmean_abs(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce")
    values = values[np.isfinite(values)]
    return float(np.mean(np.abs(values))) if len(values) else np.nan


def summarize_logreg_raw(logreg_raw: pd.DataFrame) -> pd.DataFrame:
    if logreg_raw.empty:
        return pd.DataFrame()
    raw = logreg_raw.copy()
    raw["positive"] = pd.to_numeric(raw["coef"], errors="coerce") > 0
    summary = (
        raw.groupby("feature")
        .agg(
            coef_mean=("coef", "mean"),
            coef_median=("coef", "median"),
            coef_std=("coef", "std"),
            odds_ratio_unit_median=("odds_ratio_unit", "median"),
            log_odds_1sd_mean=("log_odds_1sd", "mean"),
            log_odds_1sd_median=("log_odds_1sd", "median"),
            log_odds_1sd_abs_mean=("log_odds_1sd", nanmean_abs),
            log_odds_1sd_abs_median=("abs_log_odds_1sd", "median"),
            odds_ratio_1sd_median=("odds_ratio_1sd", "median"),
            positive_share=("positive", "mean"),
            n_models=("coef", "size"),
        )
        .reset_index()
    )
    summary["negative_share"] = 1.0 - summary["positive_share"]
    summary["direction"] = np.where(summary["coef_mean"] >= 0, "odds up", "odds down")
    summary["direction_stability"] = np.maximum(summary["positive_share"], summary["negative_share"])
    summary["sign_entropy"] = summary["positive_share"].map(sign_entropy)
    summary["coef_dispersion"] = [
        coefficient_of_variation(mean, std) for mean, std in zip(summary["coef_mean"], summary["coef_std"])
    ]
    summary = add_feature_metadata(summary)
    summary["rank_logreg_abs"] = rank_desc(summary["log_odds_1sd_abs_mean"])
    return summary.sort_values("log_odds_1sd_abs_mean", ascending=False).reset_index(drop=True)


def prepare_catboost(cat_summary: pd.DataFrame, cat_fold: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cat_summary = add_feature_metadata(cat_summary.copy())
    cat_fold = add_feature_metadata(cat_fold.copy())
    if not cat_summary.empty:
        if "cpi_abs_mean" not in cat_summary.columns and "cpi_mean" in cat_summary.columns:
            cat_summary["cpi_abs_mean"] = pd.to_numeric(cat_summary["cpi_mean"], errors="coerce").abs()
        cat_summary["cpi_mean"] = pd.to_numeric(cat_summary.get("cpi_mean"), errors="coerce")
        cat_summary["cpi_abs_mean"] = pd.to_numeric(cat_summary.get("cpi_abs_mean"), errors="coerce")
        cat_summary["rank_cpi_abs"] = rank_desc(cat_summary["cpi_abs_mean"])
        cat_summary["rank_cpi_signed"] = rank_desc(cat_summary["cpi_mean"])
    if not cat_fold.empty:
        cat_fold["cpi"] = pd.to_numeric(cat_fold.get("cpi"), errors="coerce")
        cat_fold["cpi_abs"] = cat_fold["cpi"].abs()
        cat_fold["cpi_positive"] = cat_fold["cpi"] > 0
        cat_fold["rank_cpi"] = cat_fold.groupby(["df_index", "fold"])["cpi"].rank(ascending=False, method="average")
        cat_fold["rank_cpi_abs"] = cat_fold.groupby(["df_index", "fold"])["cpi_abs"].rank(ascending=False, method="average")
    return cat_summary, cat_fold


def merge_global_importance(cat_summary: pd.DataFrame, logreg_summary: pd.DataFrame) -> pd.DataFrame:
    merged = pd.merge(
        cat_summary,
        logreg_summary,
        on="feature",
        how="outer",
        suffixes=("_catboost", "_logreg"),
    )
    # Reconcile metadata after merge.
    merged = add_feature_metadata(merged[["feature", *[c for c in merged.columns if c != "feature"]]].copy())
    for col in [
        "cpi_mean",
        "cpi_abs_mean",
        "rank_cpi_abs",
        "rank_cpi_signed",
        "log_odds_1sd_mean",
        "log_odds_1sd_abs_mean",
        "odds_ratio_1sd_median",
        "positive_share_logreg",
        "direction_stability",
    ]:
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")
    if "positive_share" in merged.columns and "positive_share_logreg" not in merged.columns:
        merged["positive_share_logreg"] = pd.to_numeric(merged["positive_share"], errors="coerce")
    if "odds_ratio_1sd_median" in merged.columns:
        merged["odds_effect_1sd_median"] = pd.to_numeric(merged["odds_ratio_1sd_median"], errors="coerce") - 1.0
        merged["odds_effect_1sd_abs"] = merged["odds_effect_1sd_median"].abs()
    else:
        merged["odds_effect_1sd_median"] = np.nan
        merged["odds_effect_1sd_abs"] = np.nan
    if "rank_logreg_abs" not in merged.columns and "log_odds_1sd_abs_mean" in merged.columns:
        merged["rank_logreg_abs"] = rank_desc(merged["log_odds_1sd_abs_mean"])
    merged["catboost_norm"] = minmax(merged.get("cpi_abs_mean", pd.Series(dtype=float)))
    merged["logreg_norm"] = minmax(merged.get("log_odds_1sd_abs_mean", pd.Series(dtype=float)))
    return merged


def compute_global_agreement(merged: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if merged.empty:
        return pd.DataFrame(), pd.DataFrame()
    metrics = [
        {
            "metric": "Spearman rank agreement: CatBoost CPI rank vs logreg abs-effect rank",
            "value": safe_corr(merged["rank_cpi_abs"], merged["rank_logreg_abs"], "spearman"),
            "n_features": int(merged[["rank_cpi_abs", "rank_logreg_abs"]].dropna().shape[0]),
        },
        {
            "metric": "Kendall rank agreement: CatBoost CPI rank vs logreg abs-effect rank",
            "value": safe_corr(merged["rank_cpi_abs"], merged["rank_logreg_abs"], "kendall"),
            "n_features": int(merged[["rank_cpi_abs", "rank_logreg_abs"]].dropna().shape[0]),
        },
        {
            "metric": "Pearson: CatBoost CPI abs mean vs abs(logreg coefficient)",
            "value": safe_corr(merged.get("cpi_abs_mean"), merged.get("coef_mean", pd.Series(dtype=float)).abs(), "pearson"),
            "n_features": int(merged[["cpi_abs_mean", "coef_mean"]].dropna().shape[0]) if "coef_mean" in merged.columns else 0,
        },
        {
            "metric": "Pearson: CatBoost CPI abs mean vs abs(odds ratio - 1)",
            "value": safe_corr(merged.get("cpi_abs_mean"), merged.get("odds_effect_1sd_abs"), "pearson"),
            "n_features": int(merged[["cpi_abs_mean", "odds_effect_1sd_abs"]].dropna().shape[0]) if "odds_effect_1sd_abs" in merged.columns else 0,
        },
        {
            "metric": "Pearson: CatBoost CPI rank vs logreg abs-effect rank",
            "value": safe_corr(merged["rank_cpi_abs"], merged["rank_logreg_abs"], "pearson"),
            "n_features": int(merged[["rank_cpi_abs", "rank_logreg_abs"]].dropna().shape[0]),
        },
    ]
    metric_df = pd.DataFrame(metrics)
    top_rows = []
    cat_ranked = merged.sort_values("rank_cpi_abs")
    log_ranked = merged.sort_values("rank_logreg_abs")
    cat_full = cat_ranked["feature"].dropna().astype(str).tolist()
    log_full = log_ranked["feature"].dropna().astype(str).tolist()
    for k in TOP_KS:
        cat_top = cat_full[:k]
        log_top = log_full[:k]
        top_rows.append(
            {
                "k": k,
                "overlap_count": len(set(cat_top) & set(log_top)),
                "overlap_fraction": overlap_fraction(cat_top, log_top, denom=k),
                "jaccard": jaccard(cat_top, log_top),
                "rank_biased_overlap_p09_depth_k": rbo_score(cat_top, log_top, p=0.9),
                "shared_features": ", ".join(sorted(set(cat_top) & set(log_top))),
            }
        )
    top_rows.append(
        {
            "k": len(cat_full),
            "overlap_count": len(set(cat_full) & set(log_full)),
            "overlap_fraction": overlap_fraction(cat_full, log_full, denom=min(len(cat_full), len(log_full))),
            "jaccard": jaccard(cat_full, log_full),
            "rank_biased_overlap_p09_depth_k": rbo_score(cat_full, log_full, p=0.9),
            "shared_features": "all comparable features",
        }
    )
    return metric_df, pd.DataFrame(top_rows)


def compute_dataset_agreement(cat_fold: pd.DataFrame, logreg_raw: pd.DataFrame, merged_global: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    limitations: list[str] = []
    if cat_fold.empty:
        return pd.DataFrame(), pd.DataFrame(), ["CatBoost fold table is missing; dataset-level agreement unavailable."]

    cat_ds = (
        cat_fold.groupby(["df_index", "feature"], as_index=False)
        .agg(
            cpi_mean=("cpi", "mean"),
            cpi_abs_mean=("cpi_abs", "mean"),
            cpi_positive_share=("cpi_positive", "mean"),
        )
    )
    cat_ds = add_feature_metadata(cat_ds)
    cat_ds["rank_cpi_abs_ds"] = cat_ds.groupby("df_index")["cpi_abs_mean"].rank(ascending=False, method="average")
    cat_ds["rank_cpi_signed_ds"] = cat_ds.groupby("df_index")["cpi_mean"].rank(ascending=False, method="average")

    if not logreg_raw.empty and {"df_index", "feature", "abs_log_odds_1sd"}.issubset(logreg_raw.columns):
        log_ds = (
            logreg_raw.groupby(["df_index", "feature"], as_index=False)
            .agg(
                log_odds_1sd_mean=("log_odds_1sd", "mean"),
                log_odds_1sd_abs_mean=("abs_log_odds_1sd", "mean"),
                coef_mean=("coef", "mean"),
                positive_share=("coef", lambda s: float(np.mean(pd.to_numeric(s, errors="coerce") > 0))),
            )
        )
        log_ds["source"] = "per-dataset reconstructed logreg coefficients"
    else:
        limitations.append("Per-dataset logreg coefficients unavailable; dataset agreement uses global logreg summary for every dataset.")
        log_ds = merged_global[
            ["feature", "log_odds_1sd_mean", "log_odds_1sd_abs_mean", "coef_mean", "positive_share_logreg"]
        ].rename(columns={"positive_share_logreg": "positive_share"})
        log_ds = pd.concat([log_ds.assign(df_index=df_index) for df_index in sorted(cat_ds["df_index"].dropna().unique())], ignore_index=True)
        log_ds["source"] = "global logreg summary broadcast to datasets"

    log_ds = add_feature_metadata(log_ds)
    log_ds["rank_logreg_abs_ds"] = log_ds.groupby("df_index")["log_odds_1sd_abs_mean"].rank(ascending=False, method="average")
    joined = pd.merge(cat_ds, log_ds, on=["df_index", "feature"], how="inner", suffixes=("_catboost", "_logreg"))
    joined = add_feature_metadata(joined)

    rows = []
    for df_index, group in joined.groupby("df_index"):
        cat_top10 = top_features(group, "cpi_abs_mean", 10)
        log_top10 = top_features(group, "log_odds_1sd_abs_mean", 10)
        cat_top20 = top_features(group, "cpi_abs_mean", 20)
        log_top20 = top_features(group, "log_odds_1sd_abs_mean", 20)
        cat_fam10 = set(group[group["feature"].isin(cat_top10)]["family"])
        log_fam10 = set(group[group["feature"].isin(log_top10)]["family"])
        top_log = group[group["feature"].isin(log_top20)].copy()
        pos_share_top = float((pd.to_numeric(top_log["log_odds_1sd_mean"], errors="coerce") > 0).mean()) if len(top_log) else np.nan
        rows.append(
            {
                "df_index": df_index,
                "n_features": int(len(group)),
                "spearman_rank": safe_corr(group["rank_cpi_abs_ds"], group["rank_logreg_abs_ds"], "spearman"),
                "kendall_rank": safe_corr(group["rank_cpi_abs_ds"], group["rank_logreg_abs_ds"], "kendall"),
                "pearson_abs_importance": safe_corr(group["cpi_abs_mean"], group["log_odds_1sd_abs_mean"], "pearson"),
                "top10_overlap": len(set(cat_top10) & set(log_top10)),
                "top10_overlap_fraction": overlap_fraction(cat_top10, log_top10, denom=10),
                "top20_overlap": len(set(cat_top20) & set(log_top20)),
                "top20_overlap_fraction": overlap_fraction(cat_top20, log_top20, denom=20),
                "top10_family_overlap": len(cat_fam10 & log_fam10),
                "top10_family_jaccard": jaccard(cat_fam10, log_fam10),
                "mean_sign_logreg_top20": float(pd.to_numeric(top_log["log_odds_1sd_mean"], errors="coerce").mean()) if len(top_log) else np.nan,
                "share_positive_logreg_top20": pos_share_top,
                "share_negative_logreg_top20": 1 - pos_share_top if np.isfinite(pos_share_top) else np.nan,
                "logreg_source": str(group["source"].iloc[0]) if "source" in group.columns and len(group) else "",
            }
        )
    return pd.DataFrame(rows), joined, limitations


def pairwise_fold_stats(pivot: pd.DataFrame, value_name: str = "cpi") -> pd.DataFrame:
    rows = []
    folds = list(pivot.columns)
    for i, left in enumerate(folds):
        for right in folds[i + 1 :]:
            left_values = pivot[left]
            right_values = pivot[right]
            rows.append(
                {
                    "fold_left": left,
                    "fold_right": right,
                    f"spearman_{value_name}": safe_corr(left_values.rank(ascending=False), right_values.rank(ascending=False), "spearman"),
                    f"kendall_{value_name}": safe_corr(left_values.rank(ascending=False), right_values.rank(ascending=False), "kendall"),
                    f"pearson_{value_name}": safe_corr(left_values, right_values, "pearson"),
                    "n_features": int(pd.concat([left_values, right_values], axis=1).dropna().shape[0]),
                }
            )
    return pd.DataFrame(rows)


def compute_catboost_fold_stability(cat_fold: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if cat_fold.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    pairwise_rows = []
    top_rows = []
    for df_index, group in cat_fold.groupby("df_index"):
        pivot = group.pivot_table(index="feature", columns="fold", values="cpi", aggfunc="mean")
        pair = pairwise_fold_stats(pivot, "cpi")
        if not pair.empty:
            pair.insert(0, "df_index", df_index)
            pairwise_rows.append(pair)
        folds = sorted(group["fold"].dropna().unique())
        for i, left in enumerate(folds):
            left_top10 = set(group[group["fold"] == left].sort_values("cpi", ascending=False)["feature"].head(10))
            left_top20 = set(group[group["fold"] == left].sort_values("cpi", ascending=False)["feature"].head(20))
            for right in folds[i + 1 :]:
                right_top10 = set(group[group["fold"] == right].sort_values("cpi", ascending=False)["feature"].head(10))
                right_top20 = set(group[group["fold"] == right].sort_values("cpi", ascending=False)["feature"].head(20))
                top_rows.append(
                    {
                        "df_index": df_index,
                        "fold_left": left,
                        "fold_right": right,
                        "top10_overlap": len(left_top10 & right_top10),
                        "top10_overlap_fraction": overlap_fraction(left_top10, right_top10, denom=10),
                        "top20_overlap": len(left_top20 & right_top20),
                        "top20_overlap_fraction": overlap_fraction(left_top20, right_top20, denom=20),
                    }
                )
    pairwise = pd.concat(pairwise_rows, ignore_index=True) if pairwise_rows else pd.DataFrame()
    top_pairwise = pd.DataFrame(top_rows)
    by_dataset = (
        pairwise.merge(top_pairwise, on=["df_index", "fold_left", "fold_right"], how="outer")
        .groupby("df_index", as_index=False)
        .agg(
            mean_pairwise_spearman=("spearman_cpi", "mean"),
            min_pairwise_spearman=("spearman_cpi", "min"),
            max_pairwise_spearman=("spearman_cpi", "max"),
            std_pairwise_spearman=("spearman_cpi", "std"),
            mean_pairwise_kendall=("kendall_cpi", "mean"),
            mean_top10_overlap=("top10_overlap", "mean"),
            mean_top10_overlap_fraction=("top10_overlap_fraction", "mean"),
            mean_top20_overlap=("top20_overlap", "mean"),
            mean_top20_overlap_fraction=("top20_overlap_fraction", "mean"),
        )
    )

    top10_set = set()
    top20_set = set()
    for _, group in cat_fold.groupby(["df_index", "fold"]):
        top10_set.update(group.sort_values("cpi", ascending=False).head(10).index.tolist())
        top20_set.update(group.sort_values("cpi", ascending=False).head(20).index.tolist())
    ranked = cat_fold.copy()
    ranked["top10"] = ranked["rank_cpi"] <= 10
    ranked["top20"] = ranked["rank_cpi"] <= 20
    feature = (
        ranked.groupby("feature")
        .agg(
            mean_cpi=("cpi", "mean"),
            median_cpi=("cpi", "median"),
            std_cpi=("cpi", "std"),
            mean_abs_cpi=("cpi_abs", "mean"),
            median_abs_cpi=("cpi_abs", "median"),
            positive_cpi_share=("cpi_positive", "mean"),
            top10_frequency=("top10", "mean"),
            top20_frequency=("top20", "mean"),
            mean_rank=("rank_cpi", "mean"),
            median_rank=("rank_cpi", "median"),
            rank_std=("rank_cpi", "std"),
            n_models=("cpi", "size"),
            dataset_coverage_positive=("df_index", lambda s: np.nan),
        )
        .reset_index()
    )
    coverage = (
        ranked.groupby(["df_index", "feature"], as_index=False)
        .agg(ds_mean_cpi=("cpi", "mean"), ds_top20=("top20", "max"))
        .groupby("feature")
        .agg(
            dataset_positive_coverage=("ds_mean_cpi", lambda s: float(np.mean(pd.to_numeric(s, errors="coerce") > 0))),
            dataset_top20_coverage=("ds_top20", "mean"),
            datasets_seen=("df_index", "size"),
        )
        .reset_index()
    )
    feature = feature.drop(columns=["dataset_coverage_positive"]).merge(coverage, on="feature", how="left")
    feature["cv_cpi"] = [coefficient_of_variation(m, s) for m, s in zip(feature["mean_cpi"], feature["std_cpi"])]
    feature = add_feature_metadata(feature).sort_values("median_abs_cpi", ascending=False).reset_index(drop=True)
    return pairwise.merge(top_pairwise, on=["df_index", "fold_left", "fold_right"], how="outer"), by_dataset, feature


def compute_logreg_stability(logreg_raw: pd.DataFrame, logreg_summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if logreg_raw.empty:
        return logreg_summary.copy(), pd.DataFrame(), pd.DataFrame()
    raw = logreg_raw.copy()
    raw["rank_logreg_abs"] = raw.groupby(["df_index", "fold"])["abs_log_odds_1sd"].rank(ascending=False, method="average")
    raw["top10"] = raw["rank_logreg_abs"] <= 10
    raw["top20"] = raw["rank_logreg_abs"] <= 20
    feature = summarize_logreg_raw(raw)
    rank_disp = (
        raw.groupby("feature")
        .agg(
            rank_mean=("rank_logreg_abs", "mean"),
            rank_median=("rank_logreg_abs", "median"),
            rank_std=("rank_logreg_abs", "std"),
            top10_frequency=("top10", "mean"),
            top20_frequency=("top20", "mean"),
        )
        .reset_index()
    )
    coverage = (
        raw.groupby(["df_index", "feature"], as_index=False)
        .agg(ds_abs=("abs_log_odds_1sd", "mean"), ds_top20=("top20", "max"))
        .groupby("feature")
        .agg(
            dataset_top20_coverage=("ds_top20", "mean"),
            dataset_nonzero_coverage=("ds_abs", lambda s: float(np.mean(pd.to_numeric(s, errors="coerce") > 0))),
        )
        .reset_index()
    )
    feature = feature.merge(rank_disp, on="feature", how="left").merge(coverage, on="feature", how="left")

    ds_rows = []
    pair_rows = []
    for df_index, group in raw.groupby("df_index"):
        pos_share = float((pd.to_numeric(group["coef"], errors="coerce") > 0).mean())
        sign_stability = (
            group.groupby("feature")["coef"]
            .agg(lambda s: max(np.mean(pd.to_numeric(s, errors="coerce") > 0), np.mean(pd.to_numeric(s, errors="coerce") <= 0)))
            .mean()
        )
        folds = sorted(group["fold"].unique())
        for i, left in enumerate(folds):
            left_group = group[group["fold"] == left]
            left_top10 = set(left_group.sort_values("abs_log_odds_1sd", ascending=False)["feature"].head(10))
            left_rank = left_group.set_index("feature")["rank_logreg_abs"]
            for right in folds[i + 1 :]:
                right_group = group[group["fold"] == right]
                right_top10 = set(right_group.sort_values("abs_log_odds_1sd", ascending=False)["feature"].head(10))
                right_rank = right_group.set_index("feature")["rank_logreg_abs"]
                pair = pd.concat([left_rank, right_rank], axis=1, keys=["left", "right"]).dropna()
                pair_rows.append(
                    {
                        "df_index": df_index,
                        "fold_left": left,
                        "fold_right": right,
                        "spearman_rank": safe_corr(pair["left"], pair["right"], "spearman"),
                        "kendall_rank": safe_corr(pair["left"], pair["right"], "kendall"),
                        "top10_overlap": len(left_top10 & right_top10),
                        "top10_overlap_fraction": overlap_fraction(left_top10, right_top10, denom=10),
                    }
                )
        ds_pair = pd.DataFrame([r for r in pair_rows if r["df_index"] == df_index])
        ds_rows.append(
            {
                "df_index": df_index,
                "positive_coef_share": pos_share,
                "negative_coef_share": 1 - pos_share,
                "mean_feature_sign_stability_across_folds": float(sign_stability),
                "mean_pairwise_rank_spearman": float(ds_pair["spearman_rank"].mean()) if not ds_pair.empty else np.nan,
                "mean_top10_overlap_fraction": float(ds_pair["top10_overlap_fraction"].mean()) if not ds_pair.empty else np.nan,
            }
        )
    return feature, pd.DataFrame(ds_rows), pd.DataFrame(pair_rows)


def compute_family_analysis(
    cat_fold: pd.DataFrame,
    logreg_raw: pd.DataFrame,
    cat_summary: pd.DataFrame,
    logreg_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cat_feature_global = cat_summary[["feature", "family", "cpi_mean", "cpi_abs_mean", "rank_cpi_abs"]].copy()
    cat_feature_global["model"] = "CatBoost CPI"
    log_feature_global = logreg_summary[["feature", "family", "log_odds_1sd_mean", "log_odds_1sd_abs_mean", "rank_logreg_abs"]].copy()
    log_feature_global["model"] = "Logistic Regression"

    family_rows = []
    if not cat_feature_global.empty:
        tmp = cat_feature_global.copy()
        tmp["top_feature"] = tmp["rank_cpi_abs"] <= 20
        family_rows.append(
            tmp.groupby("family")
            .agg(
                catboost_sum_cpi=("cpi_mean", "sum"),
                catboost_sum_abs_cpi=("cpi_abs_mean", "sum"),
                catboost_mean_cpi=("cpi_mean", "mean"),
                catboost_mean_abs_cpi=("cpi_abs_mean", "mean"),
                catboost_max_abs_cpi=("cpi_abs_mean", "max"),
                catboost_top20_count=("top_feature", "sum"),
                n_features_catboost=("feature", "nunique"),
            )
            .reset_index()
        )
    if not log_feature_global.empty:
        tmp = log_feature_global.copy()
        tmp["top_feature"] = tmp["rank_logreg_abs"] <= 20
        log_family = (
            tmp.groupby("family")
            .agg(
                logreg_sum_abs_effect=("log_odds_1sd_abs_mean", "sum"),
                logreg_mean_abs_effect=("log_odds_1sd_abs_mean", "mean"),
                logreg_max_abs_effect=("log_odds_1sd_abs_mean", "max"),
                logreg_sign_weighted_mean_effect=("log_odds_1sd_mean", "mean"),
                logreg_top20_count=("top_feature", "sum"),
                n_features_logreg=("feature", "nunique"),
            )
            .reset_index()
        )
        family_rows.append(log_family)
    if family_rows:
        family_global = family_rows[0]
        for part in family_rows[1:]:
            family_global = family_global.merge(part, on="family", how="outer")
    else:
        family_global = pd.DataFrame()
    if not family_global.empty:
        for col in ["catboost_sum_abs_cpi", "logreg_sum_abs_effect"]:
            if col in family_global.columns:
                total = pd.to_numeric(family_global[col], errors="coerce").sum()
                family_global[col + "_normalized"] = pd.to_numeric(family_global[col], errors="coerce") / total if total > 0 else np.nan
        if {"catboost_sum_abs_cpi_normalized", "logreg_sum_abs_effect_normalized"}.issubset(family_global.columns):
            family_global["catboost_minus_logreg_normalized"] = (
                family_global["catboost_sum_abs_cpi_normalized"] - family_global["logreg_sum_abs_effect_normalized"]
            )
        family_global = family_global.sort_values(
            [c for c in ["catboost_sum_abs_cpi_normalized", "logreg_sum_abs_effect_normalized"] if c in family_global.columns],
            ascending=False,
        ).reset_index(drop=True)

    by_dataset_parts = []
    if not cat_fold.empty:
        cat_ds_feature = (
            cat_fold.groupby(["df_index", "feature", "family"], as_index=False)
            .agg(cpi_mean=("cpi", "mean"), cpi_abs_mean=("cpi_abs", "mean"), rank_mean=("rank_cpi", "mean"))
        )
        cat_ds_feature["top10"] = cat_ds_feature.groupby("df_index")["cpi_mean"].rank(ascending=False) <= 10
        cat_family_ds = (
            cat_ds_feature.groupby(["df_index", "family"], as_index=False)
            .agg(
                catboost_sum_cpi=("cpi_mean", "sum"),
                catboost_sum_abs_cpi=("cpi_abs_mean", "sum"),
                catboost_mean_cpi=("cpi_mean", "mean"),
                catboost_max_abs_cpi=("cpi_abs_mean", "max"),
                catboost_top10_feature_count=("top10", "sum"),
            )
        )
        by_dataset_parts.append(cat_family_ds)
    if not logreg_raw.empty:
        log_ds_feature = (
            logreg_raw.groupby(["df_index", "feature", "family"], as_index=False)
            .agg(
                log_odds_1sd_mean=("log_odds_1sd", "mean"),
                log_odds_1sd_abs_mean=("abs_log_odds_1sd", "mean"),
            )
        )
        log_ds_feature["top10"] = log_ds_feature.groupby("df_index")["log_odds_1sd_abs_mean"].rank(ascending=False) <= 10
        log_family_ds = (
            log_ds_feature.groupby(["df_index", "family"], as_index=False)
            .agg(
                logreg_sum_abs_effect=("log_odds_1sd_abs_mean", "sum"),
                logreg_mean_abs_effect=("log_odds_1sd_abs_mean", "mean"),
                logreg_max_abs_effect=("log_odds_1sd_abs_mean", "max"),
                logreg_sign_weighted_mean_effect=("log_odds_1sd_mean", "mean"),
                logreg_top10_feature_count=("top10", "sum"),
            )
        )
        by_dataset_parts.append(log_family_ds)
    if by_dataset_parts:
        family_ds = by_dataset_parts[0]
        for part in by_dataset_parts[1:]:
            family_ds = family_ds.merge(part, on=["df_index", "family"], how="outer")
    else:
        family_ds = pd.DataFrame()
    if not family_ds.empty:
        family_ds = normalize_within_group(family_ds, ["df_index"], "catboost_sum_abs_cpi", "catboost_family_norm")
        family_ds = normalize_within_group(family_ds, ["df_index"], "logreg_sum_abs_effect", "logreg_family_norm")
        family_ds["catboost_minus_logreg_norm"] = family_ds["catboost_family_norm"] - family_ds["logreg_family_norm"]

    agreement_rows = []
    if not family_ds.empty and {"catboost_family_norm", "logreg_family_norm"}.issubset(family_ds.columns):
        for df_index, group in family_ds.groupby("df_index"):
            cat_top = group.sort_values("catboost_family_norm", ascending=False)["family"].head(5).tolist()
            log_top = group.sort_values("logreg_family_norm", ascending=False)["family"].head(5).tolist()
            group = group.copy()
            group["cat_rank"] = group["catboost_family_norm"].rank(ascending=False)
            group["log_rank"] = group["logreg_family_norm"].rank(ascending=False)
            agreement_rows.append(
                {
                    "df_index": df_index,
                    "spearman_family_rank": safe_corr(group["cat_rank"], group["log_rank"], "spearman"),
                    "kendall_family_rank": safe_corr(group["cat_rank"], group["log_rank"], "kendall"),
                    "top5_family_overlap": len(set(cat_top) & set(log_top)),
                    "top5_family_jaccard": jaccard(cat_top, log_top),
                    "catboost_top_families": ", ".join(cat_top),
                    "logreg_top_families": ", ".join(log_top),
                }
            )
    return family_global, family_ds, pd.DataFrame(agreement_rows)


def compute_lag_analysis(merged: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if merged.empty:
        return pd.DataFrame(), pd.DataFrame()
    lagged = merged[merged["is_lagged"]].copy()
    if lagged.empty:
        return pd.DataFrame(), pd.DataFrame()
    lagged["lag"] = pd.to_numeric(lagged["lag"], errors="coerce")
    lag_profile = (
        lagged.groupby(["base_feature", "family", "lag"], as_index=False)
        .agg(
            catboost_cpi_abs_mean=("cpi_abs_mean", "mean"),
            catboost_cpi_mean=("cpi_mean", "mean"),
            logreg_abs_effect_mean=("log_odds_1sd_abs_mean", "mean"),
            logreg_signed_effect_mean=("log_odds_1sd_mean", "mean"),
            n_features=("feature", "size"),
        )
        .sort_values(["family", "base_feature", "lag"])
    )
    rows = []
    for (base, family), group in lag_profile.groupby(["base_feature", "family"]):
        group = group.sort_values("lag")
        cat_max = pd.to_numeric(group["catboost_cpi_abs_mean"], errors="coerce").max()
        log_max = pd.to_numeric(group["logreg_abs_effect_mean"], errors="coerce").max()
        rows.append(
            {
                "base_feature": base,
                "family": family,
                "n_lags": int(group["lag"].nunique()),
                "catboost_lag_spearman": safe_corr(group["lag"], group["catboost_cpi_abs_mean"], "spearman"),
                "logreg_lag_spearman": safe_corr(group["lag"], group["logreg_abs_effect_mean"], "spearman"),
                "catboost_memory_horizon_lag_ge_50pct_max": float(group.loc[group["catboost_cpi_abs_mean"] >= 0.5 * cat_max, "lag"].max()) if np.isfinite(cat_max) and cat_max > 0 else np.nan,
                "logreg_memory_horizon_lag_ge_50pct_max": float(group.loc[group["logreg_abs_effect_mean"] >= 0.5 * log_max, "lag"].max()) if np.isfinite(log_max) and log_max > 0 else np.nan,
                "catboost_lag1_to_lag5_ratio": float(
                    group.loc[group["lag"].eq(1), "catboost_cpi_abs_mean"].mean()
                    / group.loc[group["lag"].eq(5), "catboost_cpi_abs_mean"].mean()
                )
                if (group["lag"].eq(1).any() and group["lag"].eq(5).any() and group.loc[group["lag"].eq(5), "catboost_cpi_abs_mean"].mean() != 0)
                else np.nan,
                "logreg_lag1_to_lag5_ratio": float(
                    group.loc[group["lag"].eq(1), "logreg_abs_effect_mean"].mean()
                    / group.loc[group["lag"].eq(5), "logreg_abs_effect_mean"].mean()
                )
                if (group["lag"].eq(1).any() and group["lag"].eq(5).any() and group.loc[group["lag"].eq(5), "logreg_abs_effect_mean"].mean() != 0)
                else np.nan,
            }
        )
    return lag_profile, pd.DataFrame(rows).sort_values("catboost_memory_horizon_lag_ge_50pct_max", ascending=False)


def compute_significance(cat_summary: pd.DataFrame, cat_fold: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    summary = pd.DataFrame()
    fold = pd.DataFrame()
    stats_out: dict[str, Any] = {}
    if not cat_summary.empty and "p_value_one_sided_median" in cat_summary.columns:
        summary = cat_summary[["feature", "family", "cpi_mean", "cpi_abs_mean", "p_value_one_sided_median"]].copy()
        p = pd.to_numeric(summary["p_value_one_sided_median"], errors="coerce")
        mask = np.isfinite(p)
        summary["raw_p_lt_005"] = p < 0.05
        summary["holm_p"] = np.nan
        summary["bh_fdr_p"] = np.nan
        if mask.sum() > 0:
            summary.loc[mask, "holm_p"] = multipletests(p[mask], alpha=0.05, method="holm")[1]
            summary.loc[mask, "bh_fdr_p"] = multipletests(p[mask], alpha=0.05, method="fdr_bh")[1]
        summary["holm_p_lt_005"] = summary["holm_p"] < 0.05
        summary["bh_fdr_p_lt_005"] = summary["bh_fdr_p"] < 0.05
        stats_out["catboost_summary_raw_p_lt_005"] = int(summary["raw_p_lt_005"].sum())
        stats_out["catboost_summary_holm_p_lt_005"] = int(summary["holm_p_lt_005"].sum())
        stats_out["catboost_summary_bh_fdr_p_lt_005"] = int(summary["bh_fdr_p_lt_005"].sum())
    if not cat_fold.empty and "p_value_one_sided" in cat_fold.columns:
        fold = cat_fold[["df_index", "fold", "feature", "family", "cpi", "cpi_abs", "p_value_one_sided"]].copy()
        p = pd.to_numeric(fold["p_value_one_sided"], errors="coerce")
        mask = np.isfinite(p)
        fold["raw_p_lt_005"] = p < 0.05
        fold["holm_p"] = np.nan
        fold["bh_fdr_p"] = np.nan
        if mask.sum() > 0:
            fold.loc[mask, "holm_p"] = multipletests(p[mask], alpha=0.05, method="holm")[1]
            fold.loc[mask, "bh_fdr_p"] = multipletests(p[mask], alpha=0.05, method="fdr_bh")[1]
        fold["holm_p_lt_005"] = fold["holm_p"] < 0.05
        fold["bh_fdr_p_lt_005"] = fold["bh_fdr_p"] < 0.05
        stats_out["catboost_fold_raw_p_lt_005"] = int(fold["raw_p_lt_005"].sum())
        stats_out["catboost_fold_holm_p_lt_005"] = int(fold["holm_p_lt_005"].sum())
        stats_out["catboost_fold_bh_fdr_p_lt_005"] = int(fold["bh_fdr_p_lt_005"].sum())
    return summary, fold, stats_out


def compute_similarity_tables(
    cat_fold: pd.DataFrame,
    logreg_raw: pd.DataFrame,
    feature_value_sample: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matrices = []
    if not cat_fold.empty:
        cat_profile = cat_fold.pivot_table(index="feature", columns=["df_index", "fold"], values="cpi_abs", aggfunc="mean").fillna(0)
        matrices.append(cat_profile.add_prefix("catboost_"))
    if not logreg_raw.empty:
        log_profile = logreg_raw.pivot_table(index="feature", columns=["df_index", "fold"], values="abs_log_odds_1sd", aggfunc="mean").fillna(0)
        matrices.append(log_profile.add_prefix("logreg_"))
    if matrices:
        profile = pd.concat(matrices, axis=1).fillna(0)
        corr = profile.T.corr(method="spearman")
    else:
        profile = pd.DataFrame()
        corr = pd.DataFrame()

    value_corr = pd.DataFrame()
    if not feature_value_sample.empty:
        numeric = feature_value_sample.drop(columns=[c for c in ["df_index"] if c in feature_value_sample.columns], errors="ignore")
        numeric = numeric.apply(pd.to_numeric, errors="coerce")
        # Filter constants and very sparse columns.
        nunique = numeric.nunique(dropna=True)
        numeric = numeric.loc[:, nunique > 1]
        if numeric.shape[1] >= 2:
            value_corr = numeric.corr(method="spearman")
    return profile, corr, value_corr


def classify_typology(merged: pd.DataFrame, cat_feature_stability: pd.DataFrame, logreg_feature_stability: pd.DataFrame) -> pd.DataFrame:
    if merged.empty:
        return pd.DataFrame()
    out = merged.copy()
    cat_extra = cat_feature_stability[
        [
            "feature",
            "top10_frequency",
            "top20_frequency",
            "dataset_top20_coverage",
            "rank_std",
            "positive_cpi_share",
            "median_abs_cpi",
        ]
    ].rename(
        columns={
            "top10_frequency": "catboost_top10_frequency",
            "top20_frequency": "catboost_top20_frequency",
            "dataset_top20_coverage": "catboost_dataset_top20_coverage",
            "rank_std": "catboost_rank_std",
            "median_abs_cpi": "catboost_median_abs_cpi",
        }
    )
    log_extra = logreg_feature_stability[
        [
            "feature",
            "top10_frequency",
            "top20_frequency",
            "dataset_top20_coverage",
            "rank_std",
            "direction_stability",
            "sign_entropy",
            "log_odds_1sd_abs_median",
        ]
    ].rename(
        columns={
            "top10_frequency": "logreg_top10_frequency",
            "top20_frequency": "logreg_top20_frequency",
            "dataset_top20_coverage": "logreg_dataset_top20_coverage",
            "rank_std": "logreg_rank_std",
            "log_odds_1sd_abs_median": "logreg_abs_effect_median",
        }
    )
    if not cat_extra.empty:
        out = out.merge(cat_extra, on="feature", how="left")
    if not log_extra.empty:
        out = out.merge(log_extra, on="feature", how="left")

    def coalesce_columns(frame: pd.DataFrame, target: str, candidates: list[str]) -> pd.Series:
        result = pd.Series(np.nan, index=frame.index, dtype="float64")
        for name in candidates:
            if name in frame.columns:
                result = result.combine_first(pd.to_numeric(frame[name], errors="coerce"))
        frame[target] = result
        return result

    coalesce_columns(out, "direction_stability", ["direction_stability", "direction_stability_y", "direction_stability_x"])
    coalesce_columns(out, "sign_entropy", ["sign_entropy", "sign_entropy_y", "sign_entropy_x"])
    coalesce_columns(out, "positive_cpi_share", ["positive_cpi_share", "positive_cpi_share_y", "positive_cpi_share_x"])

    cpi_threshold = out["cpi_abs_mean"].quantile(0.75)
    log_threshold = out["log_odds_1sd_abs_mean"].quantile(0.75)
    cpi_median = out["cpi_abs_mean"].median()
    log_median = out["log_odds_1sd_abs_mean"].median()
    unstable_rank_threshold = pd.concat(
        [pd.to_numeric(out.get("catboost_rank_std"), errors="coerce"), pd.to_numeric(out.get("logreg_rank_std"), errors="coerce")]
    ).quantile(0.75)

    labels = []
    reasons = []
    for _, row in out.iterrows():
        cpi_high = row.get("cpi_abs_mean", np.nan) >= cpi_threshold
        log_high = row.get("log_odds_1sd_abs_mean", np.nan) >= log_threshold
        log_moderate = row.get("log_odds_1sd_abs_mean", np.nan) >= log_median
        cpi_low = row.get("cpi_abs_mean", np.nan) < cpi_median
        sign_stable = row.get("direction_stability", np.nan) >= 0.75
        sign_unstable = row.get("direction_stability", np.nan) < 0.65
        asset_specific = max(
            row.get("catboost_dataset_top20_coverage", 0) if np.isfinite(row.get("catboost_dataset_top20_coverage", np.nan)) else 0,
            row.get("logreg_dataset_top20_coverage", 0) if np.isfinite(row.get("logreg_dataset_top20_coverage", np.nan)) else 0,
        ) < 0.25 and (cpi_high or log_high)
        fold_unstable = (
            (np.isfinite(row.get("catboost_rank_std", np.nan)) and row.get("catboost_rank_std", np.nan) >= unstable_rank_threshold)
            or (np.isfinite(row.get("logreg_rank_std", np.nan)) and row.get("logreg_rank_std", np.nan) >= unstable_rank_threshold)
        ) and (cpi_high or log_high)

        if cpi_high and log_high and sign_stable:
            label = "Both models agree"
            reason = "high CatBoost CPI, high abs logreg effect, and stable logreg direction"
        elif cpi_high and not log_high:
            label = "CatBoost-only nonlinear predictor"
            reason = "high conditional predictive relevance with weaker linear odds effect"
        elif log_high and not cpi_high:
            label = "Logreg-only linear predictor"
            reason = "large signed linear effect but lower conditional CPI"
        elif (cpi_high or log_high) and sign_unstable:
            label = "Directionally unstable predictor"
            reason = "importance is nontrivial, but logreg sign is unstable"
        elif cpi_low and log_moderate:
            label = "Redundant predictor"
            reason = "moderate linear coefficient with low conditional CPI"
        elif asset_specific:
            label = "Asset-specific predictor"
            reason = "top-feature coverage is concentrated in a small subset of datasets"
        elif fold_unstable:
            label = "Fold-unstable predictor"
            reason = "ranking dispersion across folds is high"
        else:
            label = "Low or mixed evidence"
            reason = "no strong global pattern under the chosen empirical thresholds"
        labels.append(label)
        reasons.append(reason)
    out["divergence_type"] = labels
    out["divergence_reason"] = reasons
    return add_feature_metadata(out)


def compute_robust_ranking(typology: pd.DataFrame) -> pd.DataFrame:
    if typology.empty:
        return pd.DataFrame()
    out = typology.copy()
    out["score_catboost"] = minmax(out.get("catboost_median_abs_cpi", out.get("cpi_abs_mean")))
    out["score_logreg"] = minmax(out.get("logreg_abs_effect_median", out.get("log_odds_1sd_abs_mean")))
    out["topk_frequency_bonus"] = (
        pd.to_numeric(out.get("catboost_top10_frequency"), errors="coerce").fillna(0)
        + pd.to_numeric(out.get("logreg_top10_frequency"), errors="coerce").fillna(0)
    ) / 2
    out["dataset_coverage_bonus"] = (
        pd.to_numeric(out.get("catboost_dataset_top20_coverage"), errors="coerce").fillna(0)
        + pd.to_numeric(out.get("logreg_dataset_top20_coverage"), errors="coerce").fillna(0)
    ) / 2
    if "direction_stability" in out.columns:
        direction_stability = pd.to_numeric(out["direction_stability"], errors="coerce")
    else:
        direction_stability = pd.Series(np.nan, index=out.index)
        for candidate in ["direction_stability_y", "direction_stability_x"]:
            if candidate in out.columns:
                direction_stability = direction_stability.combine_first(pd.to_numeric(out[candidate], errors="coerce"))
    out["direction_stability"] = direction_stability
    out["sign_stability_bonus"] = direction_stability.fillna(0.5)
    rank_std = (
        pd.to_numeric(out.get("catboost_rank_std"), errors="coerce").fillna(out.get("catboost_rank_std", pd.Series([0])).median())
        + pd.to_numeric(out.get("logreg_rank_std"), errors="coerce").fillna(out.get("logreg_rank_std", pd.Series([0])).median())
    ) / 2
    out["fold_instability_penalty"] = minmax(rank_std)
    out["robust_score"] = (
        out["score_catboost"]
        + out["score_logreg"]
        + 0.5 * out["topk_frequency_bonus"]
        + 0.4 * out["sign_stability_bonus"]
        + 0.5 * out["dataset_coverage_bonus"]
        - 0.35 * out["fold_instability_penalty"]
    )
    out["logreg_sign"] = np.where(pd.to_numeric(out.get("log_odds_1sd_mean"), errors="coerce") >= 0, "positive", "negative")
    out["interpretation"] = out["divergence_type"] + "; family: " + out["family"]
    columns = [
        "feature",
        "family",
        "robust_score",
        "cpi_abs_mean",
        "rank_cpi_abs",
        "catboost_top10_frequency",
        "catboost_dataset_top20_coverage",
        "log_odds_1sd_abs_mean",
        "rank_logreg_abs",
        "logreg_sign",
        "direction_stability",
        "logreg_dataset_top20_coverage",
        "fold_instability_penalty",
        "divergence_type",
        "interpretation",
    ]
    return out[[c for c in columns if c in out.columns]].sort_values("robust_score", ascending=False).reset_index(drop=True)


def savefig_both(fig: plt.Figure, figures_dir: Path, name: str, created: list[Path]) -> tuple[Path, Path]:
    png = figures_dir / f"{name}.png"
    pdf = figures_dir / f"{name}.pdf"
    fig.tight_layout()
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    created.extend([png, pdf])
    return png, pdf


def annotate_top_points(ax: plt.Axes, data: pd.DataFrame, x: str, y: str, label_col: str = "feature", n: int = 12) -> None:
    if data.empty:
        return
    score = minmax(data[x]) + minmax(data[y])
    for idx in score.sort_values(ascending=False).head(n).index:
        row = data.loc[idx]
        if np.isfinite(row[x]) and np.isfinite(row[y]):
            ax.annotate(str(row[label_col]), (row[x], row[y]), fontsize=7, xytext=(3, 3), textcoords="offset points")


def make_figures(
    figures_dir: Path,
    cat_summary: pd.DataFrame,
    logreg_summary: pd.DataFrame,
    merged: pd.DataFrame,
    topk_overlap: pd.DataFrame,
    dataset_agreement: pd.DataFrame,
    cat_fold_pairwise: pd.DataFrame,
    cat_fold_by_dataset: pd.DataFrame,
    cat_feature_stability: pd.DataFrame,
    logreg_feature_stability: pd.DataFrame,
    family_global: pd.DataFrame,
    family_ds: pd.DataFrame,
    lag_profile: pd.DataFrame,
    typology: pd.DataFrame,
    robust_ranking: pd.DataFrame,
    similarity_corr: pd.DataFrame,
) -> list[Path]:
    created: list[Path] = []
    palette = sns.color_palette("deep")

    if not cat_summary.empty:
        top = cat_summary.sort_values("cpi_abs_mean", ascending=False).head(20).sort_values("cpi_abs_mean")
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(top["feature"], top["cpi_abs_mean"], color=palette[0], alpha=0.85)
        ax.set_title("Top-20 CatBoost CPI features")
        ax.set_xlabel("Mean absolute CPI (log loss increase)")
        ax.set_ylabel("")
        savefig_both(fig, figures_dir, "01_top20_catboost_cpi", created)

    if not logreg_summary.empty:
        top = logreg_summary.sort_values("log_odds_1sd_abs_mean", ascending=False).head(20).sort_values("log_odds_1sd_abs_mean")
        colors = np.where(top["log_odds_1sd_mean"] >= 0, "#2f7d57", "#b54a4a")
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(top["feature"], top["log_odds_1sd_abs_mean"], color=colors, alpha=0.85)
        ax.set_title("Top-20 Logistic Regression features")
        ax.set_xlabel("Mean absolute 1-SD log-odds effect")
        ax.set_ylabel("")
        savefig_both(fig, figures_dir, "02_top20_logreg_effect", created)

    if not merged.empty:
        fig, ax = plt.subplots(figsize=(7, 6))
        plot_data = merged.dropna(subset=["rank_logreg_abs", "rank_cpi_abs"]).copy()
        sns.scatterplot(data=plot_data, x="rank_logreg_abs", y="rank_cpi_abs", hue="family", legend=False, s=35, ax=ax)
        annotate_top_points(ax, plot_data, "rank_logreg_abs", "rank_cpi_abs", n=12)
        ax.invert_xaxis()
        ax.invert_yaxis()
        ax.set_title("CatBoost vs Logistic Regression ranks")
        ax.set_xlabel("Logreg abs-effect rank (best on left)")
        ax.set_ylabel("CatBoost CPI rank (best at top)")
        savefig_both(fig, figures_dir, "03_rank_scatter", created)

        fig, ax = plt.subplots(figsize=(7, 6))
        plot_data = merged.dropna(subset=["log_odds_1sd_abs_mean", "cpi_abs_mean"]).copy()
        sns.scatterplot(data=plot_data, x="log_odds_1sd_abs_mean", y="cpi_abs_mean", hue="family", legend=False, s=35, ax=ax)
        annotate_top_points(ax, plot_data, "log_odds_1sd_abs_mean", "cpi_abs_mean", n=12)
        ax.set_title("CatBoost CPI vs logreg absolute effect")
        ax.set_xlabel("Mean absolute 1-SD log-odds effect")
        ax.set_ylabel("Mean absolute CPI")
        savefig_both(fig, figures_dir, "04_cpi_vs_logreg_effect", created)

    if not topk_overlap.empty:
        fig, ax = plt.subplots(figsize=(7, 4))
        plot = topk_overlap[topk_overlap["k"].isin(TOP_KS)]
        ax.plot(plot["k"], plot["overlap_fraction"], marker="o", label="Overlap fraction")
        ax.plot(plot["k"], plot["jaccard"], marker="s", label="Jaccard")
        ax.set_ylim(0, 1)
        ax.set_title("Top-k overlap curve")
        ax.set_xlabel("k")
        ax.set_ylabel("Similarity")
        ax.legend(frameon=False)
        savefig_both(fig, figures_dir, "05_topk_overlap_curve", created)

    if not dataset_agreement.empty:
        metrics = ["spearman_rank", "kendall_rank", "top10_overlap_fraction", "top20_overlap_fraction", "top10_family_jaccard"]
        heat = dataset_agreement.set_index("df_index")[[m for m in metrics if m in dataset_agreement.columns]]
        fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(heat))))
        sns.heatmap(heat, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax, cbar_kws={"label": "Metric value"})
        ax.set_title("Dataset-level agreement metrics")
        ax.set_xlabel("")
        ax.set_ylabel("Dataset")
        savefig_both(fig, figures_dir, "06_dataset_agreement_heatmap", created)

        fig, ax = plt.subplots(figsize=(7, 4))
        long = heat.reset_index().melt(id_vars="df_index", var_name="metric", value_name="value")
        sns.violinplot(data=long, x="metric", y="value", inner="box", color="#9ecae1", ax=ax)
        ax.tick_params(axis="x", rotation=25)
        ax.set_title("Distribution of dataset-level agreement")
        ax.set_xlabel("")
        ax.set_ylabel("Metric value")
        savefig_both(fig, figures_dir, "06b_dataset_agreement_distribution", created)

    if not cat_fold_pairwise.empty:
        cat_fold_pairwise["pair"] = cat_fold_pairwise["fold_left"].astype(str) + "-" + cat_fold_pairwise["fold_right"].astype(str)
        heat = cat_fold_pairwise.pivot_table(index="df_index", columns="pair", values="spearman_cpi", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(heat))))
        sns.heatmap(heat, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax, cbar_kws={"label": "Spearman"})
        ax.set_title("CatBoost fold-level rank stability")
        ax.set_xlabel("Fold pair")
        ax.set_ylabel("Dataset")
        savefig_both(fig, figures_dir, "07_fold_rank_stability_heatmap", created)

    if not family_global.empty:
        cols = [c for c in ["catboost_sum_abs_cpi_normalized", "logreg_sum_abs_effect_normalized"] if c in family_global.columns]
        heat = family_global.set_index("family")[cols].sort_values(cols[0], ascending=False)
        fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(heat))))
        sns.heatmap(heat, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "Normalized importance"})
        ax.set_title("Feature-family importance comparison")
        ax.set_xlabel("")
        ax.set_ylabel("")
        savefig_both(fig, figures_dir, "08_family_importance_comparison", created)

    if not lag_profile.empty:
        lag_family = (
            lag_profile.groupby(["family", "lag"], as_index=False)
            .agg(
                catboost_cpi_abs_mean=("catboost_cpi_abs_mean", "median"),
                logreg_abs_effect_mean=("logreg_abs_effect_mean", "median"),
            )
        )
        selected_families = (
            lag_family.groupby("family")["catboost_cpi_abs_mean"].max().sort_values(ascending=False).head(6).index.tolist()
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
        plot = lag_family[lag_family["family"].isin(selected_families)]
        sns.lineplot(data=plot, x="lag", y="catboost_cpi_abs_mean", hue="family", marker="o", ax=axes[0])
        axes[0].set_title("CatBoost median importance by lag")
        axes[0].set_xlabel("Lag")
        axes[0].set_ylabel("Median abs CPI")
        axes[0].legend(frameon=False, fontsize=7)
        sns.lineplot(data=plot, x="lag", y="logreg_abs_effect_mean", hue="family", marker="o", ax=axes[1], legend=False)
        axes[1].set_title("Logreg median abs effect by lag")
        axes[1].set_xlabel("Lag")
        axes[1].set_ylabel("Median abs 1-SD log-odds")
        savefig_both(fig, figures_dir, "09_lag_decay_profiles", created)

    if not logreg_feature_stability.empty:
        top = logreg_feature_stability.sort_values("log_odds_1sd_abs_mean", ascending=False).head(30).sort_values("direction_stability")
        fig, ax = plt.subplots(figsize=(8, 8))
        colors = np.where(top["log_odds_1sd_mean"] >= 0, "#2f7d57", "#b54a4a")
        ax.barh(top["feature"], top["direction_stability"], color=colors, alpha=0.85)
        ax.axvline(0.75, color="black", linewidth=1, linestyle="--")
        ax.set_xlim(0.45, 1.0)
        ax.set_title("Logreg sign stability for high-effect features")
        ax.set_xlabel("Sign stability score")
        ax.set_ylabel("")
        savefig_both(fig, figures_dir, "10_logreg_sign_stability", created)

    if not cat_feature_stability.empty:
        top = cat_feature_stability.sort_values("median_abs_cpi", ascending=False).head(25).sort_values("median_abs_cpi")
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.barh(top["feature"], top["median_abs_cpi"], xerr=top["std_cpi"].fillna(0), color=palette[2], alpha=0.8)
        ax.set_title("CatBoost fold stability for top features")
        ax.set_xlabel("Median abs CPI (error bar: std CPI)")
        ax.set_ylabel("")
        savefig_both(fig, figures_dir, "11_catboost_fold_stability_top_features", created)

    if not typology.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.scatterplot(
            data=typology,
            x="logreg_norm",
            y="catboost_norm",
            hue="divergence_type",
            s=42,
            alpha=0.85,
            ax=ax,
        )
        ax.axhline(typology["catboost_norm"].quantile(0.75), color="gray", linestyle="--", linewidth=1)
        ax.axvline(typology["logreg_norm"].quantile(0.75), color="gray", linestyle="--", linewidth=1)
        annotate_top_points(ax, typology, "logreg_norm", "catboost_norm", n=10)
        ax.set_title("Divergence typology quadrants")
        ax.set_xlabel("Normalized logreg absolute effect")
        ax.set_ylabel("Normalized CatBoost CPI")
        ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        savefig_both(fig, figures_dir, "12_typology_quadrants", created)

    if not similarity_corr.empty:
        # Keep a readable top subset for clustering.
        if not robust_ranking.empty:
            top_features_for_cluster = robust_ranking["feature"].head(50).tolist()
        else:
            top_features_for_cluster = list(similarity_corr.index[:50])
        sub = similarity_corr.loc[
            [f for f in top_features_for_cluster if f in similarity_corr.index],
            [f for f in top_features_for_cluster if f in similarity_corr.columns],
        ].fillna(0)
        if sub.shape[0] >= 3:
            try:
                cg = sns.clustermap(sub, cmap="vlag", center=0, figsize=(11, 11), xticklabels=True, yticklabels=True)
                cg.fig.suptitle("Clustered heatmap of feature similarity", y=1.02)
                png = figures_dir / "13_clustered_feature_similarity.png"
                pdf = figures_dir / "13_clustered_feature_similarity.pdf"
                cg.savefig(png, bbox_inches="tight")
                cg.savefig(pdf, bbox_inches="tight")
                plt.close(cg.fig)
                created.extend([png, pdf])
            except Exception:
                fig, ax = plt.subplots(figsize=(10, 9))
                sns.heatmap(sub, cmap="vlag", center=0, ax=ax)
                ax.set_title("Feature similarity heatmap")
                savefig_both(fig, figures_dir, "13_clustered_feature_similarity", created)

    if not robust_ranking.empty:
        top = robust_ranking.head(25).sort_values("robust_score")
        fig, ax = plt.subplots(figsize=(8, 8))
        sns.barplot(data=top, x="robust_score", y="feature", hue="family", dodge=False, ax=ax)
        ax.set_title("Top features by robust summary score")
        ax.set_xlabel("Robust score")
        ax.set_ylabel("")
        ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        savefig_both(fig, figures_dir, "14_robust_score_top_features", created)

    if not family_ds.empty:
        diff = family_ds.pivot_table(index="family", columns="df_index", values="catboost_minus_logreg_norm", aggfunc="mean").fillna(0)
        if diff.shape[0] and diff.shape[1]:
            fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(diff))))
            sns.heatmap(diff, cmap="vlag", center=0, ax=ax, cbar_kws={"label": "CatBoost - logreg normalized importance"})
            ax.set_title("Family-level model difference by dataset")
            ax.set_xlabel("Dataset")
            ax.set_ylabel("")
            savefig_both(fig, figures_dir, "15_family_difference_by_dataset", created)

    return created


def format_float(value: Any, digits: int = 3) -> str:
    try:
        value = float(value)
    except Exception:
        return ""
    if not np.isfinite(value):
        return "NA"
    return f"{value:.{digits}g}"


def md_table(df: pd.DataFrame, max_rows: int = 20, digits: int = 4) -> str:
    if df.empty:
        return "_Нет данных._"
    sub = df.head(max_rows).copy()
    for col in sub.columns:
        if pd.api.types.is_numeric_dtype(sub[col]):
            sub[col] = sub[col].map(lambda x: format_float(x, digits))
        else:
            sub[col] = sub[col].astype(str).str.replace("|", "\\|", regex=False)
    cols = list(sub.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in sub.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    if len(df) > max_rows:
        lines.append(f"\n_Показаны первые {max_rows} строк из {len(df)}._")
    return "\n".join(lines)


def top_list(df: pd.DataFrame, cols: list[str], n: int = 10) -> pd.DataFrame:
    return df[[c for c in cols if c in df.columns]].head(n).copy()


def build_report_markdown(
    root: Path,
    output_dir: Path,
    diagnostics: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame],
    column_mapping: pd.DataFrame,
    cat_summary: pd.DataFrame,
    logreg_summary: pd.DataFrame,
    merged: pd.DataFrame,
    global_agreement: pd.DataFrame,
    topk_overlap: pd.DataFrame,
    dataset_agreement: pd.DataFrame,
    cat_fold_by_dataset: pd.DataFrame,
    cat_feature_stability: pd.DataFrame,
    logreg_feature_stability: pd.DataFrame,
    logreg_dataset_stability: pd.DataFrame,
    family_global: pd.DataFrame,
    family_agreement: pd.DataFrame,
    lag_profile: pd.DataFrame,
    lag_memory: pd.DataFrame,
    significance_summary: pd.DataFrame,
    typology: pd.DataFrame,
    robust_ranking: pd.DataFrame,
    figure_paths: list[Path],
    limitations: list[str],
    summary: dict[str, Any],
) -> str:
    file_diag, schema_diag, missing_diag, range_diag = diagnostics
    figure_links = "\n".join(f"- `{rel(path, root)}`" for path in figure_paths if path.suffix.lower() == ".png")
    limitations_text = "\n".join(f"- {item}" for item in limitations) if limitations else "- Существенных технических ограничений при расчёте не возникло."

    global_metrics_text = md_table(global_agreement, max_rows=10)
    top_overlap_text = md_table(topk_overlap[topk_overlap["k"].isin(TOP_KS)] if not topk_overlap.empty else topk_overlap, max_rows=10)

    top_cat = top_list(cat_summary.sort_values("cpi_abs_mean", ascending=False), ["feature", "family", "cpi_mean", "cpi_abs_mean", "positive_cpi_share", "rank_cpi_abs"], 15)
    top_log = top_list(logreg_summary.sort_values("log_odds_1sd_abs_mean", ascending=False), ["feature", "family", "log_odds_1sd_mean", "log_odds_1sd_abs_mean", "positive_share", "direction_stability", "rank_logreg_abs"], 15)
    top_robust = top_list(robust_ranking, ["feature", "family", "robust_score", "cpi_abs_mean", "log_odds_1sd_abs_mean", "direction_stability", "divergence_type"], 20)
    top_both = typology[typology["divergence_type"].eq("Both models agree")].sort_values(["catboost_norm", "logreg_norm"], ascending=False)
    top_cat_only = typology[typology["divergence_type"].eq("CatBoost-only nonlinear predictor")].sort_values("catboost_norm", ascending=False)
    top_log_only = typology[typology["divergence_type"].eq("Logreg-only linear predictor")].sort_values("logreg_norm", ascending=False)
    top_unstable = typology[typology["divergence_type"].eq("Directionally unstable predictor")].sort_values(["catboost_norm", "logreg_norm"], ascending=False)

    family_text = md_table(
        family_global[
            [
                c
                for c in [
                    "family",
                    "catboost_sum_abs_cpi_normalized",
                    "logreg_sum_abs_effect_normalized",
                    "catboost_minus_logreg_normalized",
                    "catboost_top20_count",
                    "logreg_top20_count",
                ]
                if c in family_global.columns
            ]
        ],
        max_rows=20,
    )

    if not dataset_agreement.empty:
        ds_summary = dataset_agreement[
            ["spearman_rank", "kendall_rank", "top10_overlap_fraction", "top20_overlap_fraction", "top10_family_jaccard"]
        ].agg(["mean", "median", "min", "max"]).reset_index().rename(columns={"index": "stat"})
    else:
        ds_summary = pd.DataFrame()

    if not cat_fold_by_dataset.empty:
        fold_summary = cat_fold_by_dataset[
            ["mean_pairwise_spearman", "min_pairwise_spearman", "mean_top10_overlap_fraction", "mean_top20_overlap_fraction"]
        ].agg(["mean", "median", "min", "max"]).reset_index().rename(columns={"index": "stat"})
    else:
        fold_summary = pd.DataFrame()

    bibliography = """
1. Watson, D. S., & Wright, M. N. (2021). Testing conditional independence in supervised learning algorithms. *Machine Learning*, 110, 2107-2129. DOI: 10.1007/s10994-021-06030-6; arXiv: https://arxiv.org/abs/1901.09917.
2. Fisher, A., Rudin, C., & Dominici, F. (2019). All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously. *Journal of Machine Learning Research*, 20(177), 1-81. https://jmlr.org/papers/v20/18-760.html.
3. Molnar, C., Casalicchio, G., & Bischl, B. (2020). Interpretable Machine Learning: A Brief History, State-of-the-Art and Challenges. *ECML PKDD Workshops*, CCIS 1323, 417-431. DOI: 10.1007/978-3-030-65965-3_28.
4. Hooker, G., Mentch, L., & Zhou, S. (2021). Unrestricted permutation forces extrapolation: variable importance requires at least one more model, or there is no free variable importance. *Statistics and Computing*, 31, 82. DOI: 10.1007/s11222-021-10057-z.
5. Barndorff-Nielsen, O. E., & Shephard, N. (2004). Power and bipower variation with stochastic volatility and jumps. *Journal of Financial Econometrics*, 2(1), 1-37. DOI: 10.1093/jjfinec/nbh001.
6. Andersen, T. G., Bollerslev, T., Diebold, F. X., & Labys, P. (2003). Modeling and forecasting realized volatility. *Econometrica*, 71(2), 579-625. DOI: 10.1111/1468-0262.00418.
7. Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika*, 58(1), 83-90. DOI: 10.2307/2334319.
8. Ait-Sahalia, Y., Cacho-Diaz, J., & Laeven, R. J. A. (2015). Modeling financial contagion using mutually exciting jump processes. *Journal of Financial Economics*, 117(3), 585-606. DOI: 10.1016/j.jfineco.2015.03.002.
9. Wood, R. A., McInish, T. H., & Ord, J. K. (1985). An investigation of transactions data for NYSE stocks. *The Journal of Finance*, 40(3), 723-739. DOI: 10.1111/j.1540-6261.1985.tb04996.x.
10. Dacorogna, M. M., Gençay, R., Müller, U., Olsen, R. B., & Pictet, O. V. (2001). *An Introduction to High-Frequency Finance*. Academic Press.
"""

    report = f"""# Feature importance CatBoost CPI и Logistic Regression

Дата сборки отчёта: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}.

## 1. Title page

**Тема.** Эмпирическое сравнение feature importance для CatBoost и Logistic Regression в задаче прогнозирования structural break на следующей минуте.

**Данные.** Minute-level stock data, 16 датасетов/акций. Целевая переменная бинарная: наличие structural break в следующий момент времени.

**Методы.** CatBoost CPI как loss-based conditional feature relevance и Logistic Regression как signed partial linear effect через коэффициенты, log-odds и odds ratio.

## 2. Executive summary

Главный вывод нужно читать на двух уровнях. На уровне отдельных признаков agreement между CatBoost CPI и Logistic Regression измеряется напрямую через rank correlation и top-k overlap. На уровне economic feature families agreement обычно более содержателен, потому что несколько коррелированных признаков могут описывать один economic mechanism: volatility state, threshold breach, liquidity stress, intraday seasonality, gap/discrete information arrival или short-memory dynamics.

Глобальные метрики agreement:

{global_metrics_text}

Top-k overlap:

{top_overlap_text}

Наиболее robust predictors по итоговому summary-index:

{md_table(top_robust, max_rows=20)}

## 3. Data and files

Скрипт сначала выбирает свежие непустые версии файлов по шаблонам, включая варианты с `(1)`/`(2)`, а затем сохраняет diagnostics до интерпретации.

Файлы:

{md_table(file_diag[['key', 'selected_path', 'selected_size_bytes', 'n_candidates', 'read_error']], max_rows=30)}

Схемы таблиц:

{md_table(schema_diag[['table', 'rows', 'columns', 'unique_features', 'unique_datasets', 'unique_folds', 'duplicate_rows']], max_rows=30)}

Полная диагностика колонок, пропусков, дубликатов и диапазонов сохранена в `outputs/tables`.

## 4. Feature engineering: feature families

Группы восстановлены из `utils/features.py` и фактических имён признаков:

- **Volatility / realized variation:** `rv`, `bv`, `abs_log_returns`, `log_returns`, rolling dispersion and their lags.
- **Historical extremes:** expanding historical maxima/minima and high quantiles for `bv` and `abs_log_returns`.
- **Quantile breaches:** indicators of 0.99/0.999 threshold breaches and recent breach windows.
- **Recent structural breaks:** `cp_last_5`, `cp_last_10`.
- **Price geometry / candle structure:** intrabar range and close/open/high/low geometry.
- **Liquidity / volume:** `log_volume`, `nonzero_volume`, zero-return fractions, `amihud`.
- **Price limits:** previous close, daily limits, distances to upper/lower limits.
- **Gaps:** `gap`.
- **Momentum / acceleration:** `mom_*`, `acc_*`.
- **EWMA / MACD:** price and `bv` EWMA/MACD features.
- **Bollinger / range position:** Bollinger bounds, normalized close location, width.
- **Oscillators / RSI:** stochastic oscillator, RSI, rolling high/low inputs.
- **Tailcount / local exceedance:** local breach-rate and tailcount variables.
- **Time-of-day:** `hour`, `minute`.
- **Lagged features:** suffixes `_lag1` ... `_lag5`; lag decay is analysed separately.

## 5. Methodology

### Logistic Regression odds effects

Logistic Regression estimates signed partial linear effects. Coefficient `beta_j` changes log-odds conditional on the other regressors; `odds ratio = exp(beta_j)`. In the report, the main comparable magnitude is the 1-SD log-odds effect, because raw unit effects are not comparable across features with different scales. The sign is meaningful: positive increases the predicted odds of structural break, negative decreases them, subject to the usual limitations of multicollinearity and non-causal interpretation.

### CatBoost CPI as log loss increase

CatBoost CPI here is computed as:

`CPI_j = mean(log_loss after conditional replacement of feature j) - mean(original log_loss)`.

Positive CPI means conditional replacement worsens log loss, so the feature carries unique predictive information not fully recoverable from the other features. CPI is loss-based conditional relevance; it is not a directional economic effect unless a separate signed direction is estimated.

### Why ranking, sign, and interpretation agreement are separated

CatBoost CPI and Logistic Regression coefficients answer different questions. Therefore this report separates: ranking agreement, sign stability for Logistic Regression, positive-CPI stability for CatBoost, and economic interpretation agreement at feature-family level. It does not compare logreg sign directly with CPI magnitude.

### Formal definitions used in the empirical summaries

Пусть `j` индексирует feature, `d` индексирует dataset, `q` индексирует fold/model, а `F` обозначает feature family.

**CatBoost CPI.** Для одного fold/model:

`CPI_jdq = mean_i log_loss(y_i, p_i after conditional replacement of feature j) - mean_i log_loss(y_i, p_i original)`.

Глобальные агрегаты:

`cpi_mean_j = mean_dq(CPI_jdq)`.

`cpi_abs_mean_j = mean_dq(abs(CPI_jdq))`.

`positive_cpi_share_j = mean_dq(1[CPI_jdq > 0])`.

**Logistic Regression effect.** Для coefficient `beta_jdq` и train standard deviation `s_jdq`:

`log_odds_1sd_jdq = beta_jdq * s_jdq`.

`abs_log_odds_1sd_jdq = abs(log_odds_1sd_jdq)`.

`odds_ratio_unit_jdq = exp(beta_jdq)`.

`odds_ratio_1sd_jdq = exp(log_odds_1sd_jdq)`.

`odds_effect_1sd_j = median_dq(odds_ratio_1sd_jdq) - 1`.

Глобальные агрегаты:

`log_odds_1sd_mean_j = mean_dq(log_odds_1sd_jdq)`.

`log_odds_1sd_abs_mean_j = mean_dq(abs(log_odds_1sd_jdq))`.

`positive_share_j = mean_dq(1[beta_jdq > 0])`.

`negative_share_j = 1 - positive_share_j`.

`direction_stability_j = max(positive_share_j, negative_share_j)`.

`sign_entropy_j = - positive_share_j * log2(positive_share_j) - negative_share_j * log2(negative_share_j)`, with entropy set to zero when one sign has share 1.

**Ranks.** All importance ranks are descending ranks with best feature equal to rank 1. Ties use average rank, matching `pandas.rank(ascending=False, method="average")`.

`rank_cpi_abs_j = rank_desc(cpi_abs_mean_j)`.

`rank_cpi_signed_j = rank_desc(cpi_mean_j)`.

`rank_logreg_abs_j = rank_desc(log_odds_1sd_abs_mean_j)`.

Dataset-level ranks are computed inside each dataset:

`rank_cpi_abs_dj = rank_desc_within_dataset(cpi_abs_mean_dj)`.

`rank_logreg_abs_dj = rank_desc_within_dataset(log_odds_1sd_abs_mean_dj)`.

Fold-level ranks are computed inside each `(dataset, fold)` pair:

`rank_cpi_dqj = rank_desc_within_dataset_fold(CPI_jdq)`.

`rank_logreg_abs_dqj = rank_desc_within_dataset_fold(abs_log_odds_1sd_jdq)`.

**Rank agreement.** Spearman agreement is Pearson correlation between the rank variables. Kendall agreement is Kendall tau between the same rank variables. Pearson effect agreement is computed on raw importance magnitudes, for example `corr(cpi_abs_mean_j, log_odds_1sd_abs_mean_j)`.

**Top-k overlap and Jaccard.** Let `C_k` be the top-k CatBoost feature list and `L_k` be the top-k Logistic Regression feature list.

`topk_overlap_count = size(intersection(C_k, L_k))`.

`topk_overlap_fraction = topk_overlap_count / k`.

`Jaccard_k = size(intersection(C_k, L_k)) / size(union(C_k, L_k))`.

The finite-depth rank-biased overlap approximation uses `p = 0.9`:

`RBO = (1 - p) * sum_over_depth_d p^(d - 1) * overlap_at_depth_d / d`.

**Min-max normalization.** For a nonnegative importance vector `x`:

`norm_i = (x_i - min(x)) / (max(x) - min(x))`.

If `max(x) = min(x)`, all finite values receive `1`; missing values are filled with `0` after normalization. These normalized values are used only for plotting, typology thresholds, family differences, and robust score components.

**Feature-family aggregation.** For CatBoost family `F`:

`catboost_sum_abs_cpi_F = sum over features j in F of cpi_abs_mean_j`.

`catboost_mean_abs_cpi_F = mean over features j in F of cpi_abs_mean_j`.

`catboost_max_abs_cpi_F = max over features j in F of cpi_abs_mean_j`.

`catboost_top20_count_F = sum over features j in F of 1[rank_cpi_abs_j <= 20]`.

For Logistic Regression family `F`:

`logreg_sum_abs_effect_F = sum over features j in F of log_odds_1sd_abs_mean_j`.

`logreg_mean_abs_effect_F = mean over features j in F of log_odds_1sd_abs_mean_j`.

`logreg_max_abs_effect_F = max over features j in F of log_odds_1sd_abs_mean_j`.

`logreg_sign_weighted_mean_effect_F = mean over features j in F of log_odds_1sd_mean_j`.

Family-level normalized shares:

`catboost_family_norm_F = catboost_sum_abs_cpi_F / sum_all_families(catboost_sum_abs_cpi_F)`.

`logreg_family_norm_F = logreg_sum_abs_effect_F / sum_all_families(logreg_sum_abs_effect_F)`.

`family_difference_F = catboost_family_norm_F - logreg_family_norm_F`.

**Fold stability.** Pairwise fold stability is computed as Spearman/Kendall correlation between fold-specific ranks. Feature-level top-k frequency is:

`topk_frequency_j = mean_dq(1[rank_dqj <= k])`.

For CatBoost:

`cv_cpi_j = std_dq(CPI_jdq) / abs(mean_dq(CPI_jdq))`, when the denominator is nonzero.

For dataset coverage:

`dataset_top20_coverage_j = mean_d(1[feature j appears in dataset-level top-20])`.

**Lag structure.** For features named `base_feature_lag1` through `base_feature_lag5`, the script parses `base_feature` and `lag`. For each base feature:

`catboost_lag_spearman = Spearman(lag, catboost_cpi_abs_mean_by_lag)`.

`logreg_lag_spearman = Spearman(lag, logreg_abs_effect_mean_by_lag)`.

`memory_horizon = max lag where importance_lag >= 0.5 * max_lag_importance`.

`lag1_to_lag5_ratio = importance_lag1 / importance_lag5`, when lag 5 importance is nonzero.

**Divergence typology thresholds.** `High` CatBoost CPI and `high` logreg effect mean values above the 75th percentile of their global distributions. `Low` CPI means below the median. Stable sign means `direction_stability >= 0.75`; sign-unstable means `direction_stability < 0.65`. Asset-specific features have top-20 dataset coverage below `0.25`. Fold-unstable features have rank dispersion above the 75th percentile of rank standard deviations.

**Robust score.** The final robust ranking is a descriptive index:

`score_catboost_j = minmax(catboost_median_abs_cpi_j)`.

`score_logreg_j = minmax(logreg_abs_effect_median_j)`.

`topk_frequency_bonus_j = (catboost_top10_frequency_j + logreg_top10_frequency_j) / 2`.

`dataset_coverage_bonus_j = (catboost_dataset_top20_coverage_j + logreg_dataset_top20_coverage_j) / 2`.

`sign_stability_bonus_j = direction_stability_j`, with missing values filled by `0.5`.

`fold_instability_penalty_j = minmax(mean(catboost_rank_std_j, logreg_rank_std_j))`.

`robust_score_j = score_catboost_j + score_logreg_j + 0.5 * topk_frequency_bonus_j + 0.4 * sign_stability_bonus_j + 0.5 * dataset_coverage_bonus_j - 0.35 * fold_instability_penalty_j`.

**Multiple testing.** When CatBoost p-values are present, the report stores raw `p < 0.05`, Holm-adjusted `p < 0.05`, and BH/FDR-adjusted `p < 0.05`. These are reported separately from predictive importance.

**Feature similarity.** The clustered heatmap uses Spearman similarity between feature importance profiles. A feature profile concatenates CatBoost `cpi_abs` values across `(dataset, fold)` and reconstructed logreg `abs_log_odds_1sd` values across `(dataset, fold)`. When sampled source feature values are available, an additional Spearman feature-value correlation matrix is saved separately.

## 6. Global comparison between CatBoost and Logistic Regression

Top CatBoost CPI features:

{md_table(top_cat, max_rows=15)}

Top Logistic Regression features:

{md_table(top_log, max_rows=15)}

The scatter and rank plots are saved as:

- `outputs/figures/03_rank_scatter.png`
- `outputs/figures/04_cpi_vs_logreg_effect.png`

## 7. Dataset-level stability across 16 stocks

Dataset-level agreement is computed from CatBoost fold averages and reconstructed per-dataset/per-fold Logistic Regression coefficients when available.

Summary across datasets:

{md_table(ds_summary, max_rows=10)}

Per-dataset table:

{md_table(dataset_agreement, max_rows=20)}

Interpretation: low individual-feature agreement with stronger family agreement indicates that the two models may use different members of the same correlated economic bundle. High agreement at both levels indicates robust predictive mechanisms rather than a model-specific artifact.

## 8. Fold-level stability

CatBoost fold-level stability:

{md_table(fold_summary, max_rows=10)}

Stable high-CPI features combine high median/mean CPI, frequent top-k inclusion, broad dataset coverage, and high positive-CPI share. Fold-specific features have high rank dispersion or low top-k frequency despite occasional large CPI.

Top CatBoost fold-stability rows:

{md_table(top_list(cat_feature_stability, ['feature', 'family', 'median_abs_cpi', 'mean_cpi', 'positive_cpi_share', 'top10_frequency', 'dataset_top20_coverage', 'rank_std'], 20), max_rows=20)}

## 9. Sign stability

Logistic Regression sign stability is based on the share of positive coefficients across reconstructed models. `sign stability score = max(share positive, share negative)`.

Top logreg stability rows:

{md_table(top_list(logreg_feature_stability, ['feature', 'family', 'log_odds_1sd_mean', 'log_odds_1sd_abs_mean', 'positive_share', 'direction_stability', 'sign_entropy', 'top10_frequency', 'dataset_top20_coverage'], 20), max_rows=20)}

Dataset-level Logistic Regression stability:

{md_table(logreg_dataset_stability, max_rows=20)}

## 10. Feature-family analysis

Family-level comparison:

{family_text}

Dataset-level family agreement:

{md_table(family_agreement, max_rows=20)}

This section is critical because individual features can disagree while economic mechanisms agree. For example, CatBoost may place CPI on a nonlinear threshold member of a volatility bundle, while Logistic Regression assigns signed effect to a smoother proxy from the same family.

## 11. Lag structure

Lagged features are parsed into base feature and lag. Negative Spearman relation between lag and importance is evidence of short-memory decay; flatter or delayed profiles indicate longer memory horizon or interaction effects.

Lag memory summary:

{md_table(top_list(lag_memory, ['base_feature', 'family', 'catboost_lag_spearman', 'logreg_lag_spearman', 'catboost_memory_horizon_lag_ge_50pct_max', 'logreg_memory_horizon_lag_ge_50pct_max', 'catboost_lag1_to_lag5_ratio', 'logreg_lag1_to_lag5_ratio'], 25), max_rows=25)}

## 12. Nonlinear vs linear effects

The typology table separates:

1. Both models agree.
2. CatBoost-only nonlinear predictors.
3. Logreg-only linear predictors.
4. Directionally unstable predictors.
5. Redundant predictors.
6. Asset-specific predictors.
7. Fold-unstable predictors.

Features where both models agree:

{md_table(top_list(top_both, ['feature', 'family', 'cpi_abs_mean', 'log_odds_1sd_abs_mean', 'direction_stability', 'divergence_reason'], 15), max_rows=15)}

CatBoost-only predictors:

{md_table(top_list(top_cat_only, ['feature', 'family', 'cpi_abs_mean', 'log_odds_1sd_abs_mean', 'positive_cpi_share', 'divergence_reason'], 15), max_rows=15)}

Logreg-only predictors:

{md_table(top_list(top_log_only, ['feature', 'family', 'cpi_abs_mean', 'log_odds_1sd_abs_mean', 'direction_stability', 'log_odds_1sd_mean', 'divergence_reason'], 15), max_rows=15)}

Directionally unstable predictors:

{md_table(top_list(top_unstable, ['feature', 'family', 'cpi_abs_mean', 'log_odds_1sd_abs_mean', 'direction_stability', 'positive_share', 'divergence_reason'], 15), max_rows=15)}

## 13. Correlated feature bundles and redundancy

Feature bundles are inferred from similarity of importance profiles across datasets/folds, and from sampled feature-value correlations when source feature values are available. This avoids treating correlated proxies as independent discoveries. Clustered heatmap: `outputs/figures/13_clustered_feature_similarity.png`.

Qualitatively, redundancy is expected among volatility features, breach indicators, volume/liquidity proxies, oscillator variables, and lagged versions of the same base signal. Low conditional CPI with moderate logreg coefficient is consistent with redundancy: the linear partial effect exists, but CatBoost can recover the same information from correlated neighbours.

## 14. Most robust predictors

The robust score is a summary index, not a statistical truth. It combines normalized median CatBoost CPI, normalized median abs logreg effect, top-k frequency, sign stability, dataset coverage, and a fold instability penalty.

{md_table(top_robust, max_rows=25)}

## 15. CatBoost-only predictors

CatBoost-only predictors have high conditional predictive relevance and weaker Logistic Regression effect. These are candidates for nonlinear effects, threshold effects, interactions, or model-specific use of correlated proxies. They should not be interpreted as causal nonlinear mechanisms without additional validation.

## 16. Logreg-only predictors

Logreg-only predictors have high signed linear effect but weak conditional CPI. This can happen when a feature is linearly aligned with the target but redundant after conditional replacement, or when CatBoost prefers a correlated nonlinear proxy.

## 17. Unstable / suspicious predictors

Suspicious predictors include high-magnitude but sign-unstable logreg features, features with positive CPI only in a minority of folds, and features whose rank is driven by a small number of datasets. These are useful diagnostic markers but weak candidates for stable economic interpretation.

## 18. Economic interpretation

The guiding hypothesis is that next-minute structural break prediction is closer to local regime-state recognition than to price-direction prediction. The empirical checks in this report look for concentration around recent instability, volatility extremes, threshold breaches, gap/discrete information arrival, intraday seasonality, liquidity/volume stress, and short-memory momentum/exhaustion. The feature-family tables and lag profiles are the main evidence for or against this hypothesis.

The report avoids causal claims: feature importance is predictive, conditional on the model, data split, engineered features, and replacement/sign-estimation procedure.

## 19. Literature-based discussion

The CPI interpretation follows Watson & Wright: conditional replacement targets unique predictive contribution under feature dependence. This is closer to conditional independence testing than naive permutation importance. Fisher, Rudin & Dominici motivate model reliance and the distinction between predictive reliance and causal importance. Molnar/Casalicchio/Bischl and Hooker/Mentch/Zhou are especially relevant because dependent features can make unconditional permutation importance extrapolate into unrealistic regions.

Financially, realized volatility and bipower variation connect the feature set to high-frequency volatility/jump measurement. Barndorff-Nielsen & Shephard motivate bipower variation as a way to distinguish continuous variation from jumps. Andersen/Bollerslev/Diebold/Labys motivate realized volatility as a core state variable. Hawkes-type and mutually exciting jump-process literature motivates self-excitation and clustering of jump/break risk. Intraday seasonality literature motivates `hour`/`minute`, volume and volatility U-shapes.

Bibliography:

{bibliography}

## 20. Limitations

{limitations_text}

Additional methodological limitations:

- CPI depends on the quality of the conditional replacement model.
- CPI is measured in log loss units and is not a signed price effect.
- Logistic Regression signs can be unstable under multicollinearity and regime shifts.
- The robust score is a descriptive index, not a p-value or causal ranking.
- Dataset-level conclusions depend on the 16 available stocks and the chosen folds.
- Statistical significance and predictive importance are not the same object.

## 21. Conclusions

The correct comparison is not “which model is right,” but where their evidence aligns. Individual feature agreement measures exact proxy agreement; feature-family agreement measures economic-mechanism agreement. Stable predictors are those that survive dataset, fold, rank, sign, and family-level checks.

## 22. Appendix

### Exact column mapping

{md_table(column_mapping[['table', 'role', 'matched_column']], max_rows=80)}

### Multiple testing and significance

{md_table(significance_summary, max_rows=30)}

### Saved figures

{figure_links}

### Reproducibility details

- Script: `run_feature_importance_research.py`
- Output directory: `outputs`
- Tables: `outputs/tables/*.csv`
- Figures: `outputs/figures/*.png` and `outputs/figures/*.pdf`
- JSON summary: `outputs/analysis_summary.json`
- PDF report: `outputs/feature_importance_catboost_logreg_report.pdf`
"""
    return report


def split_text_for_pdf(text: str, width: int = 95, max_lines: int = 42) -> list[list[str]]:
    lines: list[str] = []
    for raw in text.splitlines():
        if not raw.strip():
            lines.append("")
            continue
        prefix = ""
        stripped = raw.lstrip()
        if stripped.startswith("- "):
            prefix = "- "
            raw_text = stripped[2:]
            wrapped = textwrap.wrap(raw_text, width=width - 2) or [""]
            lines.extend([prefix + wrapped[0], *["  " + w for w in wrapped[1:]]])
        else:
            lines.extend(textwrap.wrap(raw, width=width) or [""])
    pages = []
    for i in range(0, len(lines), max_lines):
        pages.append(lines[i : i + max_lines])
    return pages or [[]]


def add_pdf_text_pages(pdf: PdfPages, title: str, body: str) -> None:
    pages = split_text_for_pdf(body)
    for page_idx, lines in enumerate(pages, start=1):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        shown_title = title if page_idx == 1 else f"{title} (continued)"
        ax.text(0.07, 0.955, shown_title, fontsize=14, weight="bold", va="top", ha="left")
        y = 0.91
        for line in lines:
            ax.text(0.07, y, line, fontsize=8.4, va="top", ha="left")
            y -= 0.0205
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


def add_pdf_image_page(pdf: PdfPages, image_path: Path, title: str) -> None:
    if not image_path.exists():
        return
    img = mpimg.imread(image_path)
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.04, 0.05, 0.92, 0.86])
    ax.imshow(img)
    ax.axis("off")
    fig.text(0.04, 0.965, title, fontsize=14, weight="bold", ha="left", va="top")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def build_pdf_report(
    pdf_path: Path,
    markdown_report: str,
    figure_paths: list[Path],
    robust_ranking: pd.DataFrame,
    global_agreement: pd.DataFrame,
    family_global: pd.DataFrame,
    typology: pd.DataFrame,
) -> None:
    # Convert the Markdown into compact text sections for a readable PDF without
    # requiring pandoc/xelatex.
    sections: list[tuple[str, str]] = []
    current_title = "Feature importance report"
    current_lines: list[str] = []
    for line in markdown_report.splitlines():
        if line.startswith("## "):
            if current_lines:
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = line.replace("#", "").strip()
            current_lines = []
        elif line.startswith("# "):
            current_title = line.replace("#", "").strip()
        else:
            # Drop huge markdown tables from text pages; dedicated CSV and
            # selected pages carry the exact rows.
            if line.startswith("|") or line.startswith("_Показаны первые"):
                continue
            current_lines.append(line)
    if current_lines:
        sections.append((current_title, "\n".join(current_lines).strip()))

    with PdfPages(pdf_path) as pdf:
        for title, body in sections[:22]:
            add_pdf_text_pages(pdf, title, body)

        if not global_agreement.empty:
            add_pdf_text_pages(pdf, "Appendix: global agreement table", global_agreement.to_string(index=False))
        if not robust_ranking.empty:
            add_pdf_text_pages(
                pdf,
                "Appendix: robust ranking top rows",
                robust_ranking.head(35).to_string(index=False),
            )
        if not family_global.empty:
            add_pdf_text_pages(
                pdf,
                "Appendix: family importance",
                family_global.head(30).to_string(index=False),
            )
        if not typology.empty:
            counts = typology["divergence_type"].value_counts().reset_index()
            counts.columns = ["divergence_type", "n_features"]
            add_pdf_text_pages(pdf, "Appendix: divergence typology counts", counts.to_string(index=False))

        for image_path in [p for p in figure_paths if p.suffix.lower() == ".png"]:
            title = image_path.stem.replace("_", " ").title()
            add_pdf_image_page(pdf, image_path, title)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs", help="Directory for report outputs.")
    parser.add_argument("--reuse-logreg-cache", action="store_true", help="Reuse outputs/tables/logreg_odds_by_model.csv if it exists.")
    parser.add_argument("--skip-logreg-rebuild", action="store_true", help="Use only logreg_odds_summary CSV; skip joblib reconstruction.")
    args = parser.parse_args()

    root = find_repo_root()
    dirs = ensure_dirs(root / args.output_dir)
    output_dir = dirs["outputs"]
    tables_dir = dirs["tables"]
    figures_dir = dirs["figures"]
    created_files: list[Path] = []
    limitations: list[str] = []

    print(f"Repository root: {root}")
    print(f"Output directory: {output_dir}")

    selections: dict[str, SelectedFile] = {}
    for key, wanted in {**REQUIRED_TABLES, **SOURCE_FILES}.items():
        selections[key] = choose_best_file(root, key, wanted)

    tables: dict[str, pd.DataFrame] = {}
    read_errors: dict[str, str | None] = {}
    for key in REQUIRED_TABLES:
        df, err = read_csv_safely(selections[key])
        tables[key] = df
        read_errors[key] = err
        if err:
            limitations.append(f"Could not read {key}: {err}")

    diagnostics = build_diagnostics(root, selections, tables, read_errors)
    diagnostic_names = [
        "file_diagnostics.csv",
        "schema_diagnostics.csv",
        "missingness_diagnostics.csv",
        "numeric_range_diagnostics.csv",
    ]
    for df, name in zip(diagnostics, diagnostic_names):
        created_files.append(save_table(df, tables_dir / name))

    column_mapping = build_column_mapping(tables)
    created_files.append(save_table(column_mapping, tables_dir / "column_mapping.csv"))

    cat_summary, cat_fold = prepare_catboost(tables["catboost_cpi_summary"], tables["catboost_cpi_by_fold"])
    created_files.append(save_table(cat_summary, tables_dir / "catboost_cpi_summary_prepared.csv"))
    created_files.append(save_table(cat_fold, tables_dir / "catboost_cpi_by_fold_prepared.csv"))

    if args.skip_logreg_rebuild:
        limitations.append("Logistic Regression joblib reconstruction skipped by CLI flag; using summary CSV only.")
        logreg_raw = pd.DataFrame()
        logreg_dataset_info = pd.DataFrame()
        feature_value_sample = pd.DataFrame()
    else:
        print("Reconstructing Logistic Regression per-model odds/effects from joblib artifacts...")
        logreg_raw, logreg_dataset_info, feature_value_sample, rebuild_limitations = reconstruct_logreg_odds(
            root,
            tables_dir,
            reuse_cache=args.reuse_logreg_cache,
        )
        limitations.extend(rebuild_limitations)
        if not logreg_raw.empty:
            created_files.append(tables_dir / "logreg_odds_by_model.csv")
        if not logreg_dataset_info.empty:
            created_files.append(tables_dir / "logreg_reconstruction_dataset_info.csv")
        if not feature_value_sample.empty:
            created_files.append(tables_dir / "feature_value_sample.csv")

    if not logreg_raw.empty:
        logreg_summary = summarize_logreg_raw(logreg_raw)
        created_files.append(save_table(logreg_summary, tables_dir / "logreg_odds_summary_reconstructed.csv"))
    else:
        logreg_summary = add_feature_metadata(tables["logreg_odds_summary"].copy())
        if not logreg_summary.empty:
            if "log_odds_1sd_abs_mean" not in logreg_summary.columns and "log_odds_1sd_mean" in logreg_summary.columns:
                logreg_summary["log_odds_1sd_abs_mean"] = pd.to_numeric(logreg_summary["log_odds_1sd_mean"], errors="coerce").abs()
            logreg_summary["rank_logreg_abs"] = rank_desc(logreg_summary["log_odds_1sd_abs_mean"])
            if "positive_share" in logreg_summary.columns:
                logreg_summary["negative_share"] = 1.0 - pd.to_numeric(logreg_summary["positive_share"], errors="coerce")
                logreg_summary["sign_entropy"] = pd.to_numeric(logreg_summary["positive_share"], errors="coerce").map(sign_entropy)
        limitations.append("Per-fold Logistic Regression raw coefficients are unavailable; some stability tables are summary-only.")
    created_files.append(save_table(logreg_summary, tables_dir / "logreg_odds_summary_prepared.csv"))

    merged = merge_global_importance(cat_summary, logreg_summary)
    created_files.append(save_table(merged, tables_dir / "merged_feature_importance.csv"))

    global_agreement, topk_overlap = compute_global_agreement(merged)
    created_files.append(save_table(global_agreement, tables_dir / "global_agreement_metrics.csv"))
    created_files.append(save_table(topk_overlap, tables_dir / "topk_overlap.csv"))

    dataset_agreement, dataset_joined, ds_limitations = compute_dataset_agreement(cat_fold, logreg_raw, merged)
    limitations.extend(ds_limitations)
    created_files.append(save_table(dataset_agreement, tables_dir / "dataset_level_agreement.csv"))
    created_files.append(save_table(dataset_joined, tables_dir / "dataset_level_joined_importance.csv"))

    cat_fold_pairwise, cat_fold_by_dataset, cat_feature_stability = compute_catboost_fold_stability(cat_fold)
    created_files.append(save_table(cat_fold_pairwise, tables_dir / "catboost_fold_pairwise_stability.csv"))
    created_files.append(save_table(cat_fold_by_dataset, tables_dir / "catboost_fold_stability_by_dataset.csv"))
    created_files.append(save_table(cat_feature_stability, tables_dir / "catboost_feature_fold_stability.csv"))

    logreg_feature_stability, logreg_dataset_stability, logreg_pairwise_stability = compute_logreg_stability(logreg_raw, logreg_summary)
    created_files.append(save_table(logreg_feature_stability, tables_dir / "logreg_feature_stability.csv"))
    created_files.append(save_table(logreg_dataset_stability, tables_dir / "logreg_dataset_stability.csv"))
    created_files.append(save_table(logreg_pairwise_stability, tables_dir / "logreg_fold_pairwise_stability.csv"))

    family_global, family_ds, family_agreement = compute_family_analysis(cat_fold, logreg_raw, cat_summary, logreg_summary)
    created_files.append(save_table(family_global, tables_dir / "family_importance_global.csv"))
    created_files.append(save_table(family_ds, tables_dir / "family_importance_by_dataset.csv"))
    created_files.append(save_table(family_agreement, tables_dir / "family_agreement_by_dataset.csv"))

    lag_profile, lag_memory = compute_lag_analysis(merged)
    created_files.append(save_table(lag_profile, tables_dir / "lag_importance_profiles.csv"))
    created_files.append(save_table(lag_memory, tables_dir / "lag_memory_summary.csv"))

    significance_summary, significance_fold, sig_stats = compute_significance(cat_summary, cat_fold)
    created_files.append(save_table(significance_summary, tables_dir / "catboost_significance_summary.csv"))
    created_files.append(save_table(significance_fold, tables_dir / "catboost_significance_by_fold.csv"))
    if logreg_summary.empty or not any("p_value" in c.lower() for c in logreg_summary.columns):
        limitations.append("Logistic Regression p-values/adjusted p-values are not present in the available tables.")

    profile_matrix, similarity_corr, value_corr = compute_similarity_tables(cat_fold, logreg_raw, feature_value_sample)
    created_files.append(save_table(profile_matrix.reset_index(), tables_dir / "importance_profile_matrix.csv"))
    created_files.append(save_table(similarity_corr.reset_index().rename(columns={"index": "feature"}), tables_dir / "feature_similarity_by_importance_profiles.csv"))
    created_files.append(save_table(value_corr.reset_index().rename(columns={"index": "feature"}), tables_dir / "feature_value_correlation_sampled.csv"))

    feature_mapping = add_feature_metadata(pd.DataFrame({"feature": sorted(merged["feature"].dropna().astype(str).unique())}))
    created_files.append(save_table(feature_mapping, tables_dir / "feature_family_mapping.csv"))

    typology = classify_typology(merged, cat_feature_stability, logreg_feature_stability)
    created_files.append(save_table(typology, tables_dir / "model_divergence_typology.csv"))

    robust_ranking = compute_robust_ranking(typology)
    created_files.append(save_table(robust_ranking, tables_dir / "robust_feature_ranking.csv"))

    signed_tables = {
        "logreg_signed_extremes": add_feature_metadata(tables["logreg_signed_extremes"].copy()),
        "catboost_cpi_signed_extremes": add_feature_metadata(tables["catboost_cpi_signed_extremes"].copy()),
    }
    for name, df in signed_tables.items():
        created_files.append(save_table(df, tables_dir / f"{name}_prepared.csv"))

    print("Creating figures...")
    figure_paths = make_figures(
        figures_dir,
        cat_summary,
        logreg_summary,
        merged,
        topk_overlap,
        dataset_agreement,
        cat_fold_pairwise,
        cat_fold_by_dataset,
        cat_feature_stability,
        logreg_feature_stability,
        family_global,
        family_ds,
        lag_profile,
        typology,
        robust_ranking,
        similarity_corr,
    )
    created_files.extend(figure_paths)

    analysis_summary: dict[str, Any] = {
        "root": str(root),
        "n_features": int(merged["feature"].nunique()) if "feature" in merged.columns else 0,
        "n_catboost_rows_by_fold": int(cat_fold.shape[0]),
        "n_logreg_raw_rows": int(logreg_raw.shape[0]),
        "n_datasets_catboost": int(cat_fold["df_index"].nunique()) if "df_index" in cat_fold.columns else 0,
        "n_folds_catboost": int(cat_fold["fold"].nunique()) if "fold" in cat_fold.columns else 0,
        "global_agreement": global_agreement.to_dict(orient="records"),
        "topk_overlap": topk_overlap.to_dict(orient="records"),
        "significance": sig_stats,
        "top_robust_features": robust_ranking.head(20).to_dict(orient="records") if not robust_ranking.empty else [],
        "typology_counts": typology["divergence_type"].value_counts().to_dict() if not typology.empty else {},
        "limitations": limitations,
        "created_files": [rel(path, root) for path in created_files],
    }
    analysis_summary = compact_json_value(analysis_summary)
    summary_path = output_dir / "analysis_summary.json"
    summary_path.write_text(json.dumps(analysis_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    created_files.append(summary_path)

    markdown_report = build_report_markdown(
        root,
        output_dir,
        diagnostics,
        column_mapping,
        cat_summary,
        logreg_summary,
        merged,
        global_agreement,
        topk_overlap,
        dataset_agreement,
        cat_fold_by_dataset,
        cat_feature_stability,
        logreg_feature_stability,
        logreg_dataset_stability,
        family_global,
        family_agreement,
        lag_profile,
        lag_memory,
        significance_summary,
        typology,
        robust_ranking,
        figure_paths,
        limitations,
        analysis_summary,
    )
    md_path = output_dir / "feature_importance_catboost_logreg_report.md"
    md_path.write_text(markdown_report, encoding="utf-8")
    created_files.append(md_path)

    print("Building PDF report...")
    pdf_path = output_dir / "feature_importance_catboost_logreg_report.pdf"
    build_pdf_report(pdf_path, markdown_report, figure_paths, robust_ranking, global_agreement, family_global, typology)
    created_files.append(pdf_path)

    # Refresh created files list after report creation.
    final_created = sorted({path for path in created_files if path.exists()})
    analysis_summary["created_files"] = [rel(path, root) for path in final_created]
    summary_path.write_text(json.dumps(compact_json_value(analysis_summary), ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nCreated files:")
    for path in final_created:
        print(f"- {rel(path, root)}")


if __name__ == "__main__":
    main()
