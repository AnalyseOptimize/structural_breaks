from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hydra
from hydra.utils import get_original_cwd
from omegaconf import DictConfig

from utils.amortized_train import create_run_dir, run_final_tests, seed_everything, setup_logger, train


@hydra.main(version_base=None, config_path="../configs", config_name="amortized_garch")
def main(cfg: DictConfig) -> None:
    project_root = Path(get_original_cwd())
    run_dir = create_run_dir(project_root / cfg.logging.dir)
    setup_logger(run_dir)
    seed_everything(cfg.seed)

    model, _ = train(cfg, run_dir)
    if cfg.final_tests.enabled:
        run_final_tests(model, cfg, run_dir)


if __name__ == "__main__":
    main()
