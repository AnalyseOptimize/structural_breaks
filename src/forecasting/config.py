from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "out"
DEFAULT_CP_FILENAME_TEMPLATE = "HFT_cp_{df_index}_1000_0.0001.npy"
DEFAULT_DF_INDICES = tuple(range(16))
DEFAULT_HORIZONS = (5, 15, 30)
DEFAULT_LATE_BREAK_BUFFER = 2
DEFAULT_LAGS = 5
DEFAULT_N_SPLITS = 5
DEFAULT_SEED = 42
DEFAULT_THRESHOLD_GRID_SIZE = 201
DEFAULT_THRESHOLD_VALIDATION_FRACTION = 0.2

REGIME_NAMES = {
    0: "background",
    1: "normal",
    2: "elevated",
    3: "stress",
}

DIRECTION_CLASSES = (-1, 0, 1)
DIRECTION_PROB_COLUMNS = {
    -1: "prob_downward_break",
    0: "prob_no_qualifying_break",
    1: "prob_upward_break",
}
DIRECTION_MU_COLUMNS = {
    -1: "mu_downward_break",
    0: "mu_no_qualifying_break",
    1: "mu_upward_break",
}

EXCLUDED_FEATURES = (
    "prev_day_close",
    "price_upper_limit",
    "price_lower_limit",
    "zero_returns",
    "g",
    "d",
)


@dataclass(frozen=True)
class CatBoostParams:
    iterations: int = 200
    learning_rate: float = 0.05
    depth: int = 4
    l2_leaf_reg: float = 10.0

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


@dataclass(frozen=True)
class ForecastingConfig:
    df_indices: tuple[int, ...] = DEFAULT_DF_INDICES
    horizons: tuple[int, ...] = DEFAULT_HORIZONS
    late_break_buffer: int = DEFAULT_LATE_BREAK_BUFFER
    n_splits: int = DEFAULT_N_SPLITS
    lags: int = DEFAULT_LAGS
    seed: int = DEFAULT_SEED
    cp_filename_template: str = DEFAULT_CP_FILENAME_TEMPLATE
    out_dir: Path = DEFAULT_OUT_DIR
    excluded_features: tuple[str, ...] = EXCLUDED_FEATURES
    epsilon: float = 1e-12
    classifier_params: CatBoostParams = field(default_factory=CatBoostParams)
    regressor_params: CatBoostParams = field(default_factory=CatBoostParams)
    calibration_fraction: float = 0.0
    smoke: bool = False
    max_rows: int | None = None
    save_models: bool = True
    make_plots: bool = True
    threshold_objective: str = "qlike"
    threshold_grid_size: int = DEFAULT_THRESHOLD_GRID_SIZE
    threshold_validation_fraction: float = DEFAULT_THRESHOLD_VALIDATION_FRACTION

    def to_jsonable(self) -> dict[str, object]:
        data = asdict(self)
        data["out_dir"] = str(self.out_dir)
        return data
