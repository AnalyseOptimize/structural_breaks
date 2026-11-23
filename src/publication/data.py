"""Explicit inputs, index alignment, and provenance for publication analyses."""

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from utils.utils import calculate_returns

ROOT = Path(__file__).resolve().parents[2]
REGIMES = ("Background", "Normal", "Elevated volatility", "Stress")
FEATURES = ("mean_bv", "mean_log_returns", "log_volume", "len_segment")
INTERVALS = ("09:30–09:59", "10:00–10:59", "11:00–11:29", "13:00–13:59", "14:00–15:00")


def load_config(path=None):
    with Path(path or ROOT / "configs/publication.json").open() as stream:
        return json.load(stream)


@dataclass
class Stock:
    ticker: str
    df_index: int
    frame: pd.DataFrame
    change_points: np.ndarray
    csv_path: Path
    cp_path: Path


def validate_change_points(points, n_bv, min_segment=5):
    points = np.asarray(points)
    if points.ndim != 1 or not np.issubdtype(points.dtype, np.integer):
        raise ValueError("Change points must be a one-dimensional integer array")
    if np.any(points <= 0) or np.any(points >= n_bv) or np.any(np.diff(points) <= 0):
        raise ValueError("Change points must be sorted, unique, and inside the BV array")
    if np.any(np.diff(np.r_[0, points, n_bv]) < min_segment):
        raise ValueError("Cached change points violate the minimum segment length")
    return points.astype(int)


def load_stocks(config=None, root=ROOT):
    config = config or load_config()
    paths = sorted((root / "data").glob("*_1min_*.csv"))
    if len(paths) != 16:
        raise FileNotFoundError(f"Expected the manuscript's 16 stock CSVs in {root / 'data'}, found {len(paths)}")
    stocks = {}
    for i, path in enumerate(paths):
        raw = pd.read_csv(path, parse_dates=["time"])
        frame = calculate_returns(raw)
        if frame.time.duplicated().any():
            raise ValueError(f"Duplicate timestamps in {path}")
        if not np.isfinite(frame.log_returns).all():
            raise ValueError(f"Non-finite returns in {path}")
        # BV[0] corresponds to frame row 1. A split c starts at frame row c+1.
        bv = np.abs(frame.log_returns.to_numpy()[1:] * frame.log_returns.to_numpy()[:-1])
        bv = np.minimum(bv, np.quantile(bv, config["bv_clip_quantile"]))
        frame["bv"] = np.r_[np.nan, bv]
        frame["log_volume"] = np.log1p(frame.volume)
        frame["minute_of_day"] = frame.time.dt.hour * 60 + frame.time.dt.minute
        cp_path = root / "out" / config["cp_template"].format(df_index=i)
        if not cp_path.is_file():
            raise FileNotFoundError(f"Missing {cp_path}; generate change points before running publication notebooks")
        cp = validate_change_points(np.load(cp_path, allow_pickle=False), len(bv), config["min_segment"])
        frame["cp"] = 0
        frame.loc[cp + 1, "cp"] = 1
        ticker = path.name.split("_1min_")[0]
        stocks[ticker] = Stock(ticker, i, frame, cp, path, cp_path)
    return stocks


def segment_features(stock):
    frame = stock.frame
    boundaries = np.r_[0, stock.change_points + 1, len(frame)]
    rows = []
    for segment, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        part = frame.iloc[start:end]
        rows.append(dict(ticker=stock.ticker, df_index=stock.df_index, segment=segment,
                         start=int(start), end=int(end), start_time=part.time.iloc[0],
                         end_time=part.time.iloc[-1], mean_bv=part.bv.mean(),
                         mean_log_returns=part.log_returns.mean(), log_volume=part.log_volume.mean(),
                         len_segment=len(part)))
    result = pd.DataFrame(rows)
    if not np.isfinite(result[list(FEATURES)]).all().all():
        raise ValueError(f"Non-finite segment features for {stock.ticker}")
    return result


def sample_tables(stocks):
    coverage, lengths = [], []
    for ticker, stock in stocks.items():
        frame = stock.frame
        coverage.append(dict(ticker=ticker, first=frame.time.min(), last=frame.time.max(),
                             trading_days=frame.time.dt.normalize().nunique(), observations=len(frame)))
        size = segment_features(stock).len_segment
        lengths.append(dict(ticker=ticker, change_points=len(stock.change_points), segments=len(size),
                            q10=size.quantile(.1), q25=size.quantile(.25), mean=size.mean(),
                            median=size.median(), q75=size.quantile(.75), q90=size.quantile(.9)))
    return pd.DataFrame(coverage), pd.DataFrame(lengths)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(directory, config, inputs, name="manifest"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "statsmodels"):
        versions[package] = importlib.metadata.version(package)
    sources = (sorted((ROOT / "src/publication").glob("*.py"))
               + sorted((ROOT / "notebooks/publication").glob("*.ipynb"))
               + [ROOT / "utils/utils.py", ROOT / "utils/data.py", ROOT / "utils/features.py",
                  ROOT / "src/prediction/baseline_train_classification.py",
                  ROOT / "requirements-publication.txt", ROOT / "requirements-placebo.txt"])
    payload = {"config": config, "versions": versions,
               "inputs": {str(Path(p).relative_to(ROOT)): file_digest(p) for p in inputs},
               "source_sha256": {str(p.relative_to(ROOT)): file_digest(p) for p in sources},
               "change_point_provenance": "Legacy arrays: hashes recorded; original generation metadata unavailable."}
    (directory / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")


def export_table(frame, directory, name, index=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_csv(directory / f"{name}.csv", index=index)
    frame.to_latex(directory / f"{name}.tex", index=index, float_format="%.6g", escape=True)


def trading_interval(times):
    minute = times.dt.hour * 60 + times.dt.minute
    codes = np.select([minute.between(570, 599), minute.between(600, 659), minute.between(660, 689),
                       minute.between(780, 839), minute.between(840, 900)], range(5), default=-1)
    if np.any(codes < 0):
        raise ValueError("Observations outside the configured trading intervals")
    return pd.Categorical.from_codes(codes, categories=INTERVALS, ordered=True)
