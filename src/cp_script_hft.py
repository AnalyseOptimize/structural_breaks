import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hft_detection import HFTDetector
from utils.utils import calculate_returns, load_data

# Parameters
DATA_DIR = PROJECT_ROOT / "data"
GRID = [0.0001]
K_MAX = 1000
DF_INDEX = list(range(len(sorted(DATA_DIR.glob("*.csv")))))[1:]
MIN_SIZE = 5
MAX_OBSERVATIONS = None
VERBOSE = 2
OUT_DIR = PROJECT_ROOT / "out"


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


def validate_df_indices(df_indices: Sequence[int], n_dataframes: int) -> list[int]:
    indices = [int(df_index) for df_index in df_indices]
    if not indices:
        raise ValueError("DF_INDEX must contain at least one dataframe index")

    invalid_indices = [df_index for df_index in indices if not 0 <= df_index < n_dataframes]
    if invalid_indices:
        raise IndexError(
            f"DF_INDEX contains out-of-range values {invalid_indices}; "
            f"loaded dataframes count is {n_dataframes}"
        )

    return indices


def save_change_points(path: Path, change_points: Iterable[int]) -> None:
    np.save(path, np.asarray(list(change_points), dtype=int))


def run_hft(
    bv: np.ndarray,
    grid: Sequence[float],
    k_max: int,
    min_size: int,
    verbose: int,
    out_dir: Path,
    df_index: int,
) -> None:
    logger.info("HFT Detection Algo for df_index={df_index}", df_index=df_index)
    for eps in grid:
        detector = HFTDetector(k_max=k_max, xi=eps, min_size=min_size, verbose=verbose)
        change_points = detector.fit_predict(bv)
        save_change_points(out_dir / f"HFT_cp_{df_index}_{k_max}_{eps}.npy", change_points)
        logger.info(
            "HFT Detection done for df_index={df_index}, eps={eps}, K_MAX={k_max}, n_cp={n_cp}",
            df_index=df_index,
            eps=eps,
            k_max=k_max,
            n_cp=len(change_points),
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()
    if not data:
        raise FileNotFoundError("No CSV files found in data/")

    df_indices = validate_df_indices(DF_INDEX, len(data))
    logger.info(
        "Loaded {n_dataframes} dataframes; selected indices: {df_indices}",
        n_dataframes=len(data),
        df_indices=df_indices,
    )

    for df_index in df_indices:
        df = data[df_index].copy()
        bv = build_bv(df, max_observations=MAX_OBSERVATIONS)
        logger.info(
            "Prepared BV series for df_index={df_index}: n_obs={n_obs}",
            df_index=df_index,
            n_obs=bv.size,
        )

        run_hft(
            bv=bv,
            grid=GRID,
            k_max=K_MAX,
            min_size=MIN_SIZE,
            verbose=VERBOSE,
            out_dir=OUT_DIR,
            df_index=df_index,
        )


if __name__ == "__main__":
    main()
