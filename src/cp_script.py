import argparse
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import ruptures as rpt
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hft_detection import HFTDetector
from utils.utils import calculate_returns, load_data

GRID = [0.3, 0.03, 0.01, 0.001, 0.0005, 0.0001]
K_MAX = 1000
DF_INDEX = 0
MIN_SIZE = 5
N_BKPS_START = 50
N_BKPS_STOP = 1000
N_BKPS_COUNT = 50
OUT_DIR = PROJECT_ROOT / "out"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run change-point detection on BV series.")
    parser.add_argument("--df-index", type=int, default=DF_INDEX)
    parser.add_argument("--k-max", type=int, default=K_MAX)
    parser.add_argument("--grid", type=float, nargs="+", default=GRID)
    parser.add_argument("--min-size", type=int, default=MIN_SIZE)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--max-observations", type=int, default=None)
    parser.add_argument("--verbose", type=int, default=2)
    parser.add_argument("--skip-hft", action="store_true")
    parser.add_argument("--skip-binseg", action="store_true")
    parser.add_argument("--n-bkps-start", type=int, default=N_BKPS_START)
    parser.add_argument("--n-bkps-stop", type=int, default=N_BKPS_STOP)
    parser.add_argument("--n-bkps-count", type=int, default=N_BKPS_COUNT)
    return parser.parse_args()


def build_bv(df, max_observations: int | None = None) -> np.ndarray:
    df = calculate_returns(df)
    bv = (df["log_returns"] * df["log_returns"].shift(1)).abs().dropna().to_numpy(dtype=float)

    if bv.size == 0:
        raise ValueError("BV series is empty after return calculation")
    if not np.all(np.isfinite(bv)):
        raise ValueError("BV series contains non-finite values")

    quantile = np.quantile(bv, 0.999)
    bv = np.minimum(bv, quantile)

    if max_observations is not None:
        if max_observations < 1:
            raise ValueError("max_observations must be positive")
        bv = bv[:max_observations]

    return bv


def build_n_bkps(start: int, stop: int, count: int, n_obs: int) -> list[int]:
    if start < 1 or stop < 1 or count < 1:
        raise ValueError("n_bkps start, stop, and count must be positive")
    if start > stop:
        raise ValueError("n_bkps_start must be less than or equal to n_bkps_stop")

    max_n_bkps = max(1, n_obs - 2)
    values = np.linspace(start, stop, count)
    values = np.rint(values).astype(int)
    return sorted({int(value) for value in values if 1 <= value <= max_n_bkps})


def load_frame(df_index: int):
    data = load_data()
    if not data:
        raise FileNotFoundError("No CSV files found in data/")
    if not 0 <= df_index < len(data):
        raise IndexError(f"df_index={df_index} is out of range for {len(data)} loaded dataframes")
    return data[df_index].copy()


def save_change_points(path: Path, change_points: Iterable[int]) -> None:
    np.save(path, np.asarray(list(change_points), dtype=int))


def run_hft(bv: np.ndarray, grid: Sequence[float], k_max: int, min_size: int, verbose: int, out_dir: Path, df_index: int) -> None:
    logger.info("HFT Detection Algo")
    for eps in grid:
        detector = HFTDetector(k_max=k_max, xi=eps, min_size=min_size, verbose=verbose)
        cp = detector.fit_predict(bv)
        save_change_points(out_dir / f"HFT_cp_{df_index}_{k_max}_{eps}.npy", cp)
        logger.info("HFT Detection done for eps={eps}, K_MAX={k_max}", eps=eps, k_max=k_max)


def run_binseg(bv: np.ndarray, n_bkps_values: Sequence[int], out_dir: Path, df_index: int) -> None:
    logger.info("BinSeg algo")
    detector = rpt.Binseg(model="l2").fit(bv)

    for n_bkps in n_bkps_values:
        cp = detector.predict(n_bkps=int(n_bkps))
        save_change_points(out_dir / f"Binseg_cp_{df_index}_{int(n_bkps)}.npy", cp)
        logger.info("BinSeg done for n_bkps={n_bkps}", n_bkps=int(n_bkps))


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_frame(args.df_index)
    bv = build_bv(df, max_observations=args.max_observations)
    logger.info("Prepared BV series: n_obs={n_obs}", n_obs=bv.size)

    if not args.skip_hft:
        run_hft(bv, args.grid, args.k_max, args.min_size, args.verbose, args.out_dir, args.df_index)

    if not args.skip_binseg:
        n_bkps_values = build_n_bkps(args.n_bkps_start, args.n_bkps_stop, args.n_bkps_count, bv.size)
        if not n_bkps_values:
            raise ValueError("No valid n_bkps values for the current BV series length")
        run_binseg(bv, n_bkps_values, args.out_dir, args.df_index)


if __name__ == "__main__":
    main()
