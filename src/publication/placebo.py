"""Independent-break jump diffusion and the publication classification protocol."""

from dataclasses import dataclass
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.hft_detection import HFTDetector
from src.prediction.baseline_train_classification import (
    ConstantZeroClassifier, add_cp_target, build_can_cp, calc_metrics, can_fit_single_class,
    exclude_features, make_model, predict_positive_probability, save_model,
    target_can_cp,
)
from src.publication.data import export_table, validate_change_points
from utils.data import Data, PurgedCV
from utils.utils import ThresholdTuner, calculate_returns

METRICS = ["roc_auc", "pr_auc", "f1", "accuracy", "recall", "precision", "fpr"]
NO_AWARE_MODELS = ("catboost_no_aware", "logreg_no_aware")


def no_aware_config(config):
    """Copy all user settings, overriding only the requested model selection."""
    result = deepcopy(config)
    result["placebo"]["prediction"]["models"] = list(NO_AWARE_MODELS)
    return result


def checkpoint_csv(frame, path):
    """Keep the previous complete checkpoint if writing is interrupted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def trading_times(n, start):
    """The same 241 observed minutes per day accepted by calculate_returns."""
    minutes = np.r_[np.arange(570, 690), np.arange(780, 901)]
    days = pd.bdate_range(start, periods=(n + len(minutes) - 1) // len(minutes))
    return pd.DatetimeIndex([
        day + pd.Timedelta(minutes=int(minute)) for day in days for minute in minutes
    ][:n])


def simulate_jump_diffusion(settings):
    """Return synthetic OHLCV and separate latent truth (never model features).

    In log-price units: dS = mu dt + sigma dW + dJ, with Gaussian jump
    sizes and Poisson intensity lambd. Time is measured in trading minutes.
    sigma=0 disables diffusion in the corresponding regime.
    IID Bernoulli events flip both parameter levels at the START of a bar.
    The event RNG is independent of diffusion, jumps and auxiliary volume.
    There is no refractory period, conditioning on event count, or resampling.
    """
    n, steps = settings["n_observations"], settings["substeps"]
    probability = settings["break_probability"]
    if not isinstance(n, int) or n < 2 or not isinstance(steps, int) or steps < 1:
        raise ValueError("n_observations >= 2 and substeps >= 1 must be integers")
    if not 0 <= probability <= 1:
        raise ValueError("break_probability must be in [0, 1]")
    for level in ("before", "after"):
        if settings[level]["sigma"] < 0 or settings[level]["lambd"] < 0:
            raise ValueError("sigma and lambd must be non-negative")
    if settings["initial_price"] <= 0 or settings["jump_std"] < 0:
        raise ValueError("initial_price must be positive and jump_std non-negative")

    events_rng, diffusion_rng, jump_rng, volume_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(settings["seed"]).spawn(4)
    ]
    true_cp = np.r_[False, events_rng.random(n - 1) < probability]
    state = np.cumsum(true_cp) % 2
    sigma = np.where(state, settings["after"]["sigma"], settings["before"]["sigma"])
    lambd = np.where(state, settings["after"]["lambd"], settings["before"]["lambd"])
    dt = 1.0 / steps
    counts = jump_rng.poisson(lambd[:, None] * dt, size=(n, steps))
    jumps = counts * settings["jump_mean"] + np.sqrt(counts) * settings["jump_std"] * jump_rng.standard_normal((n, steps))
    increments = settings["mu"] * dt + sigma[:, None] * np.sqrt(dt) * diffusion_rng.standard_normal((n, steps)) + jumps
    within = np.cumsum(increments, axis=1)
    returns = within[:, -1]
    log_open = np.log(settings["initial_price"]) + np.r_[0., np.cumsum(returns[:-1])]
    path = np.exp(log_open[:, None] + np.column_stack([np.zeros(n), within]))
    raw = pd.DataFrame({
        "time": trading_times(n, settings["start_date"]),
        "open": path[:, 0], "high": path.max(axis=1),
        "low": path.min(axis=1), "close": path[:, -1],
        "volume": np.maximum(1., np.rint(volume_rng.lognormal(
            settings["log_volume_mean"], settings["log_volume_std"], n))),
    })
    truth = pd.DataFrame({
        "observation": np.arange(n), "true_cp": true_cp.astype(int),
        "state": state, "sigma": sigma, "lambd": lambd,
        "jump_count": counts.sum(axis=1), "generated_return": returns,
    })
    return raw, truth


def detect_breaks(raw, config, verbose=0):
    """Use the real-data BV definition, clipping and LSTV* settings."""
    frame = calculate_returns(raw.copy())
    if len(frame) != len(raw):
        raise ValueError("Synthetic rows were removed by the trading-session filter")
    returns = frame.log_returns.to_numpy()
    bv = np.abs(returns[1:] * returns[:-1])
    bv = np.minimum(bv, np.quantile(bv, config["bv_clip_quantile"]))
    detector = HFTDetector(k_max=config["cp_k_max"], xi=config["cp_xi"],
                           min_size=config["min_segment"], verbose=verbose).fit(bv)
    points = validate_change_points(np.asarray(detector.cp, dtype=int), len(bv), config["min_segment"])
    # add_cp_target uses c+1: BV[c] belongs to return row c+1.
    labelled = add_cp_target(frame, points)
    labelled["can_cp"] = build_can_cp(labelled.cp, min_segment=config["min_segment"])
    return labelled, bv, detector


@dataclass
class PredictionResult:
    metrics: pd.DataFrame
    fold_metrics: pd.DataFrame
    predictions: pd.DataFrame
    thresholds: pd.DataFrame
    folds: pd.DataFrame
    features: list


def train_prediction_models(frame, settings, model_dir=None, progress=print, checkpoint_dir=None):
    """Train either aware or no-aware variants, retaining historical OOF tuning.

    Use the shared feature builder, CV, estimators, eligibility and metric
    functions. Vectorized extraction is equivalent to subset_to_numpy, without
    repeatedly constructing individual pandas Series. No-aware variants exclude
    CP-history features and never apply A_t in training, prediction or evaluation.
    """
    modes = {name.endswith("_no_aware") for name in settings["models"]}
    if len(modes) != 1:
        raise ValueError("Use a nonempty, uniformly aware or no-aware model list")
    no_aware = modes.pop()
    dataset = Data(frame.copy(), lags=settings["lags"], target_name="cp", h=settings["h"])
    exclusions = list(settings["excluded_features"])
    if no_aware:
        exclusions += [name for name in dataset.available_features
                       if name in {"cp", "can_cp"} or name.startswith("cp_")]
    exclude_features(dataset, exclusions)
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        (checkpoint_dir / "features.json").write_text(json.dumps(dataset.available_features, indent=2) + "\n")
    X = dataset.data[dataset.available_features].to_numpy(dtype=float)
    y = dataset.data.cp.to_numpy(dtype=int)
    rows, predictions, folds = [], [], []
    for fold, (train, test) in enumerate(PurgedCV(settings["k_folds"], settings["lags"], dataset), 1):
        train_idx, test_idx = np.asarray(train.indices), np.asarray(test.indices)
        train_mask = np.isfinite(X[train_idx]).all(axis=1)
        if not no_aware:
            train_mask &= target_can_cp(dataset, train)
        test_mask = np.isfinite(X[test_idx]).all(axis=1)
        train_idx, test_idx = train_idx[train_mask], test_idx[test_mask]
        if not len(train_idx) or not len(test_idx):
            raise ValueError(f"Fold {fold} is empty after feature/eligibility filtering")
        X_train, y_train = X[train_idx], y[train_idx + dataset.h]
        X_test, y_test = X[test_idx], y[test_idx + dataset.h]
        eligible = (np.ones(len(test_idx), dtype=bool) if no_aware else
                    dataset.data.can_cp.to_numpy(dtype=bool)[test_idx + dataset.h])
        if not eligible.any():
            raise ValueError(f"Fold {fold} has no eligible test observations")
        # Data drops max_lag rows at the start. Preserve original bar indices.
        target_rows = test_idx + dataset.h + dataset.max_lag
        folds.append(dict(fold=fold, n_train=len(train_idx), n_test=len(test_idx),
                          n_eligible=int(eligible.sum()), n_positive=int(y_test[eligible].sum()),
                          train_target_end=int(train_idx[-1] + dataset.h + dataset.max_lag),
                          test_target_start=int(target_rows[0]), test_target_end=int(target_rows[-1])))
        for family in settings["models"]:
            if progress:
                progress(f"Fold {fold}/{settings['k_folds'] - 1}: {family}")
            fallback = np.unique(y_train).size < 2 and not can_fit_single_class(family)
            model = ConstantZeroClassifier() if fallback else clone(make_model(
                family, catboost_params=settings["catboost_params"], feature_names=dataset.available_features))
            model.fit(X_train, y_train)
            if model_dir is not None:
                save_model(model, Path(model_dir) / family, fold, family)
            prob = predict_positive_probability(model, X_test)
            if not no_aware:
                prob = np.where(eligible, prob, 0.)
            rows.append(dict(fold=fold, model=family, constant_fallback=fallback,
                             **calc_metrics(y_test[eligible], prob[eligible])))
            predictions.append(pd.DataFrame({
                "model": family, "fold": fold, "observation": target_rows,
                "time": frame.time.iloc[target_rows].to_numpy(), "cp": y_test,
                "evaluation_mask": eligible.astype(int), "predicted_proba": prob,
                "bv": dataset.data.bv.to_numpy()[test_idx + dataset.h],
            }))
            if checkpoint_dir is not None:
                checkpoint_csv(pd.DataFrame(rows), checkpoint_dir / "tables/classification_metrics_by_fold.csv")
                checkpoint_csv(pd.DataFrame(folds), checkpoint_dir / "tables/validation_folds.csv")
                checkpoint_csv(pd.concat(predictions, ignore_index=True), checkpoint_dir / "oof_predictions.csv")
    predictions = pd.concat(predictions, ignore_index=True)
    thresholds = []
    for family in settings["models"]:
        eligible = predictions.loc[(predictions.model == family) & predictions.evaluation_mask.eq(1)]
        labels, probabilities = eligible.cp.to_numpy(), eligible.predicted_proba.to_numpy()
        tuner = ThresholdTuner().fit(labels, probabilities)
        # Constant remains the always-zero baseline; do not tune it to all-one.
        if family != "constant":
            rows.append(dict(fold="oof", model=f"{family}_tuned", constant_fallback=False,
                             **calc_metrics(labels, probabilities, threshold=tuner.threshold_)))
        thresholds.append(dict(model=family, threshold=0.5 if family == "constant" else tuner.threshold_,
                               n_oof=len(labels), n_positive=int(labels.sum()),
                               positive_rate=float(labels.mean()), threshold_sample="same_oof"))
    fold_metrics = pd.DataFrame(rows)
    metrics = fold_metrics.groupby("model", sort=False)[METRICS].mean().reset_index()
    return PredictionResult(metrics, fold_metrics, predictions, pd.DataFrame(thresholds),
                            pd.DataFrame(folds), dataset.available_features)


def save_prediction_result(result, output):
    output = Path(output)
    for name, table in {
        "classification_metrics": result.metrics,
        "classification_metrics_by_fold": result.fold_metrics,
        "classification_thresholds": result.thresholds,
        "validation_folds": result.folds,
        "table_placebo_final_metrics": result.metrics.loc[result.metrics.model.str.endswith("_tuned")],
    }.items():
        export_table(table, output / "tables", name)
    checkpoint_csv(result.predictions, output / "oof_predictions.csv")
    (output / "features.json").write_text(json.dumps(result.features, indent=2) + "\n")


def simulation_seeds(base_seed, n_simulations):
    """Reproducible child seeds, independent of the single-run RNG streams."""
    if not isinstance(n_simulations, int) or n_simulations < 1:
        raise ValueError("n_simulations must be a positive integer")
    children = np.random.SeedSequence(base_seed, spawn_key=(100,)).spawn(n_simulations)
    return [int(child.generate_state(1, dtype=np.uint64)[0]) for child in children]


def run_placebo_simulation(config, output, seed, progress=print):
    """Start from fresh OHLCV, detect breaks and train fresh no-aware models.

    Persist raw data, detection results, per-fold checkpoints and final metrics.
    A failed/interrupted replicate keeps its artifacts and is never resampled.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    effective = no_aware_config(config)
    effective["placebo"]["seed"] = int(seed)
    (output / "config.json").write_text(json.dumps(effective, indent=2) + "\n")
    status = {"seed": int(seed), "status": "running", "stage": "simulation"}

    def save_status():
        (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")

    save_status()
    try:
        raw, truth = simulate_jump_diffusion(effective["placebo"])
        checkpoint_csv(raw, output / "synthetic_ohlcv.csv")
        checkpoint_csv(truth, output / "simulation_truth.csv")
        status["stage"] = "detection"
        save_status()
        frame, bv, detector = detect_breaks(raw, effective)
        np.testing.assert_allclose(frame.log_returns, truth.generated_return, atol=1e-12, rtol=1e-10)
        checkpoint_csv(frame, output / "labelled_series.csv")
        np.save(output / "bv.npy", bv)
        np.save(output / "detected_cp_bv.npy", np.asarray(detector.cp, dtype=int))
        np.save(output / "true_cp_observation.npy", np.flatnonzero(truth.true_cp))
        diagnostics = {"seed": int(seed), "observations": len(frame),
                       "true_breaks": int(truth.true_cp.sum()), "detected_breaks": len(detector.cp),
                       "candidates": len(detector.candidates_),
                       **distribution_summary(frame)}
        export_table(pd.DataFrame([diagnostics]), output / "tables", "detection_summary")
        status["stage"] = "training"
        save_status()
        result = train_prediction_models(frame, effective["placebo"]["prediction"],
                                         model_dir=output / "models", progress=progress,
                                         checkpoint_dir=output)
        save_prediction_result(result, output)
    except BaseException as exc:
        status.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=f"{type(exc).__name__}: {exc}")
        save_status()
        raise
    status.update(status="complete", stage="complete")
    save_status()
    return result, diagnostics


def save_simulation_summary(metrics, output):
    """Equal weight per replicate; report valid counts for undefined AUCs."""
    output = Path(output)
    checkpoint_csv(metrics, output / "metrics_by_simulation.csv")
    long = metrics.melt(id_vars=["simulation", "seed", "model"], value_vars=METRICS,
                        var_name="metric", value_name="value")
    summary = long.groupby(["model", "metric"]).value.agg(
        n_valid="count", mean="mean", std="std", median="median", min="min", max="max",
        q025=lambda x: x.quantile(.025), q975=lambda x: x.quantile(.975),
    ).reset_index()
    summary["n_simulations"] = metrics.simulation.nunique()
    export_table(summary, output, "metrics_summary")
    export_table(summary.loc[summary.model.str.endswith("_tuned")], output, "final_metrics_summary")
    return summary


def distribution_summary(frame):
    r = frame.log_returns
    return dict(n_observations=len(frame), return_std=r.std(),
                abs_return_q99=r.abs().quantile(.99), abs_return_q999=r.abs().quantile(.999),
                median_price=frame.close.median(),
                log_volume_mean=np.log1p(frame.volume).mean(),
                log_volume_std=np.log1p(frame.volume).std())
