import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from utils.data import Data, PurgedCV
from utils.utils import calculate_returns, load_data


TARGET_NAME = "abs_log_returns"
H = 1


def make_model(model_name):
    if model_name == "linreg":
        return LinearRegression()

    if model_name == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            loss_function="RMSE",
            random_seed=42,
            verbose=False,
        )

    if model_name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
        )

    if model_name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )


def subset_to_numpy(subset):
    X = []
    y = []

    for i in range(len(subset)):
        x_i, y_i = subset[i]
        X.append(x_i.values)
        y.append(y_i)

    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)


def naive_prediction(dataset, subset):
    idx = list(subset.indices)
    return dataset.data.iloc[idx][TARGET_NAME].to_numpy(dtype=float)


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
        out_dir / "baseline_train_reg.log",
        level="INFO",
        rotation="10 MB",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["catboost", "linreg", "xgboost", "lightgbm"], default="linreg")
    parser.add_argument("--df-index", type=int, default=0)
    parser.add_argument("--lags", type=int, default=10)
    parser.add_argument("--k-folds", type=int, default=5)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "out"
    setup_logger(out_dir)

    logger.info("Start baseline_train_reg")
    logger.info("model={} target_name={} h={} lags={} k_folds={}", args.model, TARGET_NAME, H, args.lags, args.k_folds)

    dataframes = load_data()
    df = calculate_returns(dataframes[args.df_index])
    dataset = Data(df, lags=args.lags, target_name=TARGET_NAME, h=H)
    base_model = make_model(args.model)

    rows = []

    for fold_id, (train_data, test_data) in enumerate(PurgedCV(args.k_folds, args.lags, dataset), start=1):
        X_train, y_train = subset_to_numpy(train_data)
        X_test, y_test = subset_to_numpy(test_data)
        y_naive = naive_prediction(dataset, test_data)

        train_mask = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train)
        test_mask = np.isfinite(X_test).all(axis=1) & np.isfinite(y_test) & np.isfinite(y_naive)

        X_train = X_train[train_mask]
        y_train = y_train[train_mask]
        X_test = X_test[test_mask]
        y_test = y_test[test_mask]
        y_naive = y_naive[test_mask]

        model = clone(base_model)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        model_metrics = calc_metrics(y_test, y_pred)
        naive_metrics = calc_metrics(y_test, y_naive)

        rows.append({"fold": fold_id, "model": args.model, **model_metrics})
        rows.append({"fold": fold_id, "model": "naive", **naive_metrics})

        logger.info(
            "fold={} model={} rmse={:.8f} mae={:.8f}",
            fold_id,
            args.model,
            model_metrics["rmse"],
            model_metrics["mae"],
        )
        logger.info(
            "fold={} model=naive rmse={:.8f} mae={:.8f}",
            fold_id,
            naive_metrics["rmse"],
            naive_metrics["mae"],
        )

    fold_metrics = pd.DataFrame(rows)
    result = fold_metrics.groupby("model")[["rmse", "mae"]].mean().reset_index()
    result = result.sort_values("rmse").reset_index(drop=True)

    result_path = out_dir / f"{args.model}_train_reg_metrics.csv"
    result.to_csv(result_path, index=False)

    logger.info("Final metrics:\n{}", result)
    logger.info("Saved final table to {}", result_path)


if __name__ == "__main__":
    main()
