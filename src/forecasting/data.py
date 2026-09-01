from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.data import Data
from utils.utils import calculate_returns

from .config import DEFAULT_CP_FILENAME_TEMPLATE, EXCLUDED_FEATURES, ROOT


@dataclass
class FrameBundle:
    df_index: int
    ticker: str
    csv_path: Path
    cp_path: Path
    raw: pd.DataFrame
    features: pd.DataFrame
    feature_names: list[str]
    excluded_applied: list[str]
    excluded_missing: list[str]
    max_lag: int
    segments: pd.DataFrame


def parse_df_indices(value: Iterable[str] | None, default: Iterable[int]) -> list[int]:
    if value is None:
        return list(default)

    result: list[int] = []
    for token in value:
        token = str(token).strip()
        if not token:
            continue
        if ":" in token:
            parts = [part.strip() for part in token.split(":")]
            if len(parts) not in (2, 3):
                raise ValueError(f"Invalid df-index slice expression: {token!r}")
            start = int(parts[0]) if parts[0] else 0
            stop = int(parts[1])
            step = int(parts[2]) if len(parts) == 3 and parts[2] else 1
            result.extend(range(start, stop, step))
        elif "," in token:
            result.extend(parse_df_indices(token.split(","), default=[]))
        else:
            match = re.fullmatch(r"range\((.*)\)", token)
            if match:
                args = [int(part.strip()) for part in match.group(1).split(",") if part.strip()]
                result.extend(range(*args))
            else:
                result.append(int(token))

    seen: set[int] = set()
    unique = []
    for item in result:
        if item not in seen:
            unique.append(item)
            seen.add(item)
    if not unique:
        raise ValueError("At least one df-index must be provided")
    return unique


def list_csv_paths(data_dir: Path | None = None) -> list[Path]:
    data_dir = data_dir or ROOT / "data"
    paths = sorted(data_dir.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    return paths


def ticker_from_path(path: Path) -> str:
    return path.name.split("_1min", maxsplit=1)[0]


def format_cp_filename(template: str, df_index: int) -> str:
    try:
        return template.format(df_index=df_index)
    except KeyError as exc:
        raise ValueError(f"Unsupported placeholder {{{exc.args[0]}}} in cp filename template") from exc


def load_change_points(cp_filename: str | Path) -> tuple[np.ndarray, Path]:
    cp_path = Path(cp_filename)
    if not cp_path.is_absolute():
        cp_path = ROOT / "out" / cp_path
    if not cp_path.exists():
        raise FileNotFoundError(f"Change-points file not found: {cp_path}")

    change_points = np.load(cp_path)
    if change_points.ndim != 1:
        raise ValueError("Change-points file must contain a one-dimensional array")
    return change_points.astype(int), cp_path


def add_change_point_columns(df: pd.DataFrame, change_points: np.ndarray) -> pd.DataFrame:
    df = df.copy()
    df["cp"] = 0
    starts = np.asarray(change_points, dtype=int) + 1
    starts = starts[(starts > 0) & (starts < len(df))]
    df.loc[starts, "cp"] = 1
    df["segment_id"] = df["cp"].cumsum().astype(int)
    return df


def add_base_volatility_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["bv"] = (df["log_returns"] * df["log_returns"].shift(1)).abs()
    df["rv"] = df["log_returns"] ** 2
    df["abs_log_returns"] = df["log_returns"].abs()
    df["log_volume"] = np.log1p(df["volume"])
    df["minute_of_day"] = df["time"].dt.hour * 60 + df["time"].dt.minute
    df["trading_date"] = df["time"].dt.normalize()
    return df


def build_segment_table(df: pd.DataFrame, ticker: str, df_index: int) -> pd.DataFrame:
    rows = []
    for segment_id, segment in df.groupby("segment_id", sort=True):
        if segment.empty:
            continue
        start = int(segment.index.min())
        end = int(segment.index.max()) + 1
        start_time = segment["time"].iloc[0]
        end_time = segment["time"].iloc[-1]
        rows.append(
            {
                "df_index": df_index,
                "ticker": ticker,
                "segment": int(segment_id),
                "segment_start": start,
                "segment_end": end,
                "start_time": start_time,
                "end_time": end_time,
                "segment_length": end - start,
                "mean_bv": float(segment["bv"].mean()),
                "mean_return": float(segment["log_returns"].mean()),
                "mean_volume": float(segment["volume"].mean()),
                "median_volume": float(segment["volume"].median()),
                "log_volume": float(segment["log_volume"].mean()),
            }
        )
    return pd.DataFrame(rows)


def exclude_features(feature_names: Iterable[str], excluded_features: Iterable[str]) -> tuple[list[str], list[str], list[str]]:
    original = list(feature_names)
    excluded = list(dict.fromkeys(excluded_features))
    excluded_set = set(excluded)
    selected = [name for name in original if name not in excluded_set]
    applied = [name for name in excluded if name in original]
    missing = [name for name in excluded if name not in original]
    if not selected:
        raise ValueError("All available features were excluded")
    return selected, applied, missing


def prepare_frame_bundle(
    df_index: int,
    lags: int,
    cp_filename_template: str = DEFAULT_CP_FILENAME_TEMPLATE,
    excluded_features: Iterable[str] = EXCLUDED_FEATURES,
    max_rows: int | None = None,
) -> FrameBundle:
    csv_paths = list_csv_paths()
    if not 0 <= df_index < len(csv_paths):
        raise IndexError(f"df_index={df_index} is out of range for {len(csv_paths)} data files")

    csv_path = csv_paths[df_index]
    ticker = ticker_from_path(csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    df = calculate_returns(df)
    if max_rows is not None:
        if max_rows < 1:
            raise ValueError("max_rows must be positive")
        df = df.iloc[:max_rows].reset_index(drop=True)

    cp_filename = format_cp_filename(cp_filename_template, df_index)
    change_points, cp_path = load_change_points(cp_filename)
    if max_rows is not None:
        change_points = change_points[change_points + 1 < max_rows]

    df = add_change_point_columns(df, change_points)
    df = add_base_volatility_columns(df)
    df.insert(0, "row_id", np.arange(len(df), dtype=int))
    df.insert(1, "ticker", ticker)
    df.insert(2, "df_index", df_index)

    segments = build_segment_table(df, ticker=ticker, df_index=df_index)

    feature_dataset = Data(df, lags=lags, target_name="cp", h=0)
    feature_names, excluded_applied, excluded_missing = exclude_features(feature_dataset.available_features, excluded_features)
    features = feature_dataset.data.copy()
    features["minute_of_day"] = features["time"].dt.hour * 60 + features["time"].dt.minute
    features["timestamp"] = features["time"]
    features["ticker"] = ticker
    features["df_index"] = df_index
    numeric_columns = features.select_dtypes(include=[np.number]).columns
    features.loc[:, numeric_columns] = features.loc[:, numeric_columns].replace([np.inf, -np.inf], np.nan)

    return FrameBundle(
        df_index=df_index,
        ticker=ticker,
        csv_path=csv_path,
        cp_path=cp_path,
        raw=df,
        features=features,
        feature_names=feature_names,
        excluded_applied=excluded_applied,
        excluded_missing=excluded_missing,
        max_lag=feature_dataset.max_lag,
        segments=segments,
    )
