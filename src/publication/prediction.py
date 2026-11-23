"""Fresh no-aware classifiers alongside the publication's historical runs."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from src.prediction.baseline_train_classification import (
    load_catboost_best_params, next_run_id, run_for_df_index, setup_logger,
)
from .data import ROOT, export_table


def train_no_aware_models(config, output):
    """Train both variants for each stock, without overwriting historical runs."""
    settings = config["prediction_no_aware"]
    output = Path(output)
    paths = sorted((ROOT / "data").glob("*_1min_*.csv"))
    if len(paths) != 16:
        raise FileNotFoundError(f"Expected 16 stock CSVs, found {len(paths)}")
    params_path = ROOT / settings["catboost_best_params_file"]
    cp_paths = [ROOT / "out" / config["cp_template"].format(df_index=i) for i in range(len(paths))]
    inputs = [*paths, *cp_paths, params_path]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing no-aware training inputs: {missing}")
    # Validate every stock's saved hyperparameters before starting any fit.
    for i in range(len(paths)):
        load_catboost_best_params(params_path, i)

    run_id = next_run_id(output)
    setup_logger(output, run_id)
    tables = []
    for i, path in enumerate(paths):
        raw = pd.read_csv(path, parse_dates=["time"])
        for name in ("logreg_no_aware", "catboost_no_aware"):
            args = SimpleNamespace(model=name, lags=settings["lags"], k_folds=settings["k_folds"],
                                   excluded_features=settings["excluded_features"],
                                   catboost_best_params_file=str(params_path))
            result = run_for_df_index(
                args=args, out_dir=output, run_id=run_id,
                run_dir=output / f"{name}_{run_id:04d}", dataframes={i: raw.copy()},
                df_index=i, cp_filename=cp_paths[i].name, multiple_df_indices=True,
            )
            result.insert(0, "df_index", i)
            result["source_family"] = name
            result["source_run"] = f"no_aware_{run_id:04d}"
            result["evaluation_population"] = "all_finite"
            tables.append(result)
    metrics = pd.concat(tables, ignore_index=True)
    export_table(metrics, output, f"no_aware_metrics_{run_id:04d}")
    inputs.append(output / f"no_aware_metrics_{run_id:04d}.csv")
    return metrics, inputs
