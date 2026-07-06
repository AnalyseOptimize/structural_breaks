import argparse
import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from loguru import logger
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))

from timesnet import TimesNetRegressor
from utils.data import PurgedCV, TimeSeriesDataset
from utils.utils import calculate_returns, load_data


TARGET_NAME = "abs_log_returns"
H = 1


def calc_metrics(y_true, y_pred):
    return {
        "rmse": mean_squared_error(y_true, y_pred) ** 0.5,
        "mae": mean_absolute_error(y_true, y_pred),
    }


def setup_logger(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )
    logger.add(
        out_dir / "timesnet_optuna.log",
        level="INFO",
        rotation="10 MB",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )


def predict(model, test_data, batch_size, device):
    loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    preds = []
    y_true = []

    model.eval()
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            pred = model(X).detach().cpu().numpy()

            preds.append(pred)
            y_true.append(y.numpy())

    return np.concatenate(y_true), np.concatenate(preds)


def suggest_params(trial, args):
    return {
        "d_model": trial.suggest_categorical("d_model", [16, 32, 64]),
        "d_ff": trial.suggest_categorical("d_ff", [32, 64, 128, 256]),
        "e_layers": trial.suggest_int("e_layers", 1, 3),
        "top_k": trial.suggest_int("top_k", 1, 3),
        "num_kernels": trial.suggest_categorical("num_kernels", [2, 4, 6]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
    }


def train_trial(trial, df, args, out_dir, device):
    params = suggest_params(trial, args)
    params["batch_size"] = 128
    params["seq_len"] = 128
    trial_log = out_dir / f"trial_{trial.number:04d}.log"
    trial_handler = logger.add(
        trial_log,
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )

    try:
        logger.info("trial={} params={}", trial.number, params)

        dataset = TimeSeriesDataset(
            df,
            seq_len=params["seq_len"],
            target_name=TARGET_NAME,
            h=H,
        )
        train_data, test_data = next(iter(PurgedCV(args.k_folds, 0, dataset)))
        train_loader = DataLoader(train_data, batch_size=params["batch_size"], shuffle=True)

        model = TimesNetRegressor(
            input_dim=len(dataset.available_features),
            seq_len=params["seq_len"],
            d_model=params["d_model"],
            d_ff=params["d_ff"],
            e_layers=params["e_layers"],
            top_k=params["top_k"],
            num_kernels=params["num_kernels"],
            dropout=params["dropout"],
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=params["lr"],
            weight_decay=params["weight_decay"],
        )
        loss_fn = torch.nn.MSELoss()
        best_rmse = float("inf")
        best_metrics = None

        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []

            for X, y in train_loader:
                X = X.to(device)
                y = y.to(device)

                optimizer.zero_grad()
                pred = model(X)
                loss = loss_fn(pred, y)
                loss.backward()
                optimizer.step()

                losses.append(loss.item())

            y_true, y_pred = predict(model, test_data, params["batch_size"], device)
            metrics = calc_metrics(y_true, y_pred)
            train_loss = float(np.mean(losses))

            if metrics["rmse"] < best_rmse:
                best_rmse = metrics["rmse"]
                best_metrics = metrics

            trial.report(metrics["rmse"], epoch)
            logger.info(
                "trial={} epoch={} train_loss={:.8f} val_rmse={:.8f} val_mae={:.8f}",
                trial.number,
                epoch,
                train_loss,
                metrics["rmse"],
                metrics["mae"],
            )

            if trial.should_prune():
                logger.info("trial={} pruned at epoch={} val_rmse={:.8f}", trial.number, epoch, metrics["rmse"])
                raise optuna.TrialPruned()

        y_naive = dataset.naive_targets(test_data.indices)
        naive_metrics = calc_metrics(y_true, y_naive)

        trial.set_user_attr("best_mae", best_metrics["mae"])
        trial.set_user_attr("naive_rmse", naive_metrics["rmse"])
        trial.set_user_attr("naive_mae", naive_metrics["mae"])

        with open(out_dir / f"trial_{trial.number:04d}.json", "w") as f:
            json.dump(
                {
                    "number": trial.number,
                    "params": params,
                    "best_metrics": best_metrics,
                    "naive_metrics": naive_metrics,
                },
                f,
                indent=2,
            )

        logger.info(
            "trial={} done best_rmse={:.8f} best_mae={:.8f} naive_rmse={:.8f} naive_mae={:.8f}",
            trial.number,
            best_metrics["rmse"],
            best_metrics["mae"],
            naive_metrics["rmse"],
            naive_metrics["mae"],
        )

        return best_rmse

    finally:
        logger.remove(trial_handler)


def save_trials(study, out_dir):
    trials = study.trials_dataframe()
    trials.to_csv(out_dir / "timesnet_optuna_trials.csv", index=False)

    best = {
        "best_value": study.best_value,
        "best_params": study.best_params,
        "best_trial": study.best_trial.number,
        "best_user_attrs": study.best_trial.user_attrs,
    }
    with open(out_dir / "timesnet_optuna_best.json", "w") as f:
        json.dump(best, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--df-index", type=int, default=0)
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--study-name", default="timesnet_optuna")
    parser.add_argument("--seq-len-grid", type=int, nargs="+", default=[16, 32, 64, 128])
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "out" / "timesnet_optuna"
    setup_logger(out_dir)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    logger.info("Using device: {}", device)
    logger.info(
        "study_name={} target_name={} h={} df_index={} k_folds={} epochs={} n_trials={}",
        args.study_name,
        TARGET_NAME,
        H,
        args.df_index,
        args.k_folds,
        args.epochs,
        args.n_trials,
    )

    dataframes = load_data()
    df = calculate_returns(dataframes[args.df_index])

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=3,
        n_warmup_steps=1,
        interval_steps=1,
    )
    study = optuna.create_study(
        study_name=args.study_name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )

    study.optimize(
        lambda trial: train_trial(trial, df, args, out_dir, device),
        n_trials=args.n_trials,
        callbacks=[lambda study, trial: save_trials(study, out_dir)],
    )

    save_trials(study, out_dir)
    logger.info("Best trial={}", study.best_trial.number)
    logger.info("Best value={:.8f}", study.best_value)
    logger.info("Best params={}", study.best_params)
    logger.info("Saved Optuna outputs to {}", out_dir)


if __name__ == "__main__":
    main()
