import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from utils.data import Data, PurgedCV
from utils.utils import ThresholdTuner, calculate_returns, load_data


CP_FILENAME_TEMPLATE = "HFT_cp_{df_index}_1000_0.0001.npy"
DF_INDEX = range(16)
TARGET_NAME = "cp"
H = 1
MIN_SEGMENT = 5
LAGS = 5
K_FOLDS = 5
N_THRESHOLDS = 1001
RANDOM_SEED = 42
EARLY_STOPPING_ROUNDS = 50
EXCLUDED_FEATURES = [
    "prev_day_close",
    "price_upper_limit",
    "price_lower_limit",
]

PARAM_GRID = {
    "iterations": [200, 250, 300, 500, 700, 800, 1000],
    "learning_rate": [0.03, 0.05],
    "depth": [4, 6],
    "l2_leaf_reg": [3.0, 10.0],
    "auto_class_weights": ["Balanced", "SqrtBalanced"],

}


def load_change_points(cp_filename):
    cp_path = ROOT / "out" / cp_filename
    if not cp_path.exists():
        raise FileNotFoundError(f"Change-points file not found: {cp_path}")

    change_points = np.load(cp_path)
    if change_points.ndim != 1:
        raise ValueError("Change-points file must contain a one-dimensional array")

    return change_points.astype(int), cp_path


def build_can_cp(cp, min_segment=MIN_SEGMENT):
    cp = np.asarray(cp, dtype=int)
    can_cp = np.zeros(cp.size, dtype=int)
    last_cp = 0

    for idx, is_cp in enumerate(cp):
        can_cp[idx] = int(idx - last_cp >= min_segment)
        if is_cp:
            last_cp = idx

    return can_cp


def add_cp_target(df, change_points):
    df = df.copy()
    df[TARGET_NAME] = 0

    cp_indices = np.asarray(change_points, dtype=int) + 1
    cp_indices = cp_indices[(0 <= cp_indices) & (cp_indices < len(df))]
    df.loc[cp_indices, TARGET_NAME] = 1
    df["can_cp"] = build_can_cp(df[TARGET_NAME].to_numpy())

    return df


def exclude_features(dataset, excluded_features):
    excluded_features = list(dict.fromkeys(excluded_features))
    if not excluded_features:
        return [], []

    excluded_set = set(excluded_features)
    original_features = list(dataset.available_features)
    dataset.available_features = [
        feature_name for feature_name in original_features if feature_name not in excluded_set
    ]

    applied = [feature_name for feature_name in excluded_features if feature_name in original_features]
    missing = [feature_name for feature_name in excluded_features if feature_name not in original_features]

    if not dataset.available_features:
        raise ValueError("All available features were excluded")

    return applied, missing


def next_run_id(out_dir):
    existing_ids = []
    for path in out_dir.glob("catboost_classifier_tuning_*.log"):
        match = re.fullmatch(r"catboost_classifier_tuning_(\d+)\.log", path.name)
        if match:
            existing_ids.append(int(match.group(1)))

    return max(existing_ids, default=0) + 1


def setup_logger(out_dir, run_id):
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )
    logger.add(
        out_dir / f"catboost_classifier_tuning_{run_id:04d}.log",
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )


def param_product(param_grid):
    keys = list(param_grid)
    values = [param_grid[key] for key in keys]
    for combination in itertools.product(*values):
        yield dict(zip(keys, combination))


def subset_to_numpy(subset):
    X = []
    y = []

    for i in range(len(subset)):
        x_i, y_i = subset[i]
        X.append(x_i.values)
        y.append(y_i)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    X[~np.isfinite(X)] = np.nan
    return X, y


def target_can_cp(dataset, subset):
    idx = np.asarray(list(subset.indices), dtype=int)
    target_idx = idx + dataset.h
    return dataset.data.iloc[target_idx]["can_cp"].to_numpy(dtype=bool)


def prepare_folds(dataset, k_folds, lags):
    folds = []
    for fold_id, (train_data, test_data) in enumerate(PurgedCV(k_folds, lags, dataset), start=1):
        X_train, y_train = subset_to_numpy(train_data)
        X_test, y_test = subset_to_numpy(test_data)
        train_can_cp = target_can_cp(dataset, train_data)
        test_can_cp = target_can_cp(dataset, test_data)

        train_mask = np.isfinite(y_train) & train_can_cp
        test_mask = np.isfinite(y_test)
        X_train = X_train[train_mask]
        y_train = y_train[train_mask]
        X_test = X_test[test_mask]
        y_test = y_test[test_mask]
        test_can_cp = test_can_cp[test_mask]

        if X_train.size == 0 or X_test.size == 0:
            logger.warning("fold={} skipped because train or test is empty", fold_id)
            continue

        folds.append((fold_id, X_train, y_train, X_test, y_test, test_can_cp))

    if not folds:
        raise RuntimeError("No folds were prepared")

    return folds


def make_model(params):
    return CatBoostClassifier(
        **params,
        loss_function="Logloss",
        eval_metric="PRAUC",
        custom_metric=["F1", "Precision", "Recall", "PRAUC"],
        random_seed=RANDOM_SEED,
        allow_writing_files=False,
        verbose=False,
    )


def predict_fold(params, feature_names, X_train, y_train, X_test, y_test):
    if np.unique(y_train).size < 2:
        return np.full(y_test.shape[0], float(y_train[0] == 1))

    train_pool = Pool(X_train, y_train, feature_names=feature_names)
    test_pool = Pool(X_test, y_test, feature_names=feature_names)
    model = make_model(params)
    model.fit(
        train_pool,
        eval_set=test_pool,
        use_best_model=True,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
    )
    return model.predict_proba(test_pool)[:, 1]


def evaluate_params(params, folds, feature_names, n_thresholds):
    y_true_parts = []
    y_prob_parts = []

    for fold_id, X_train, y_train, X_test, y_test, test_can_cp in folds:
        y_prob = predict_fold(params, feature_names, X_train, y_train, X_test, y_test)
        y_prob = np.where(test_can_cp, y_prob, 0.0)

        if not np.any(test_can_cp):
            logger.warning("params={} fold={} has no possible test rows; metrics skipped", params, fold_id)
            continue

        y_true_parts.append(y_test[test_can_cp])
        y_prob_parts.append(y_prob[test_can_cp])
        logger.info(
            "params={} fold={} done positives_train={} positives_test={} possible_test_rows={}",
            params,
            fold_id,
            int(y_train.sum()),
            int(y_test[test_can_cp].sum()),
            int(test_can_cp.sum()),
        )

    if not y_true_parts:
        raise RuntimeError("No possible out-of-fold rows for parameter evaluation")

    y_true = np.concatenate(y_true_parts)
    y_prob = np.concatenate(y_prob_parts)
    tuner = ThresholdTuner(n_thresholds=n_thresholds).fit(y_true, y_prob)

    return {
        "f1": tuner.best_score_,
        "threshold": tuner.threshold_,
        "positive_rate": float((y_prob >= tuner.threshold_).mean()),
        "target_positive_rate": float(y_true.mean()),
    }


def to_jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cp-filename-template", type=str, default=CP_FILENAME_TEMPLATE)
    parser.add_argument("--df-index", type=int, nargs="*", default=DF_INDEX)
    parser.add_argument("--lags", type=int, default=LAGS)
    parser.add_argument("--k-folds", type=int, default=K_FOLDS)
    parser.add_argument("--n-thresholds", type=int, default=N_THRESHOLDS)
    parser.add_argument("--excluded-features", type=str, nargs="*", default=EXCLUDED_FEATURES)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = next_run_id(out_dir)
    setup_logger(out_dir, run_id)

    logger.info("Start catboost_classifier_tuning")
    logger.info(
        "run_id={} target_name={} h={} lags={} k_folds={} df_index={}",
        run_id,
        TARGET_NAME,
        H,
        args.lags,
        args.k_folds,
        args.df_index,
    )
    logger.info("CP filename template: {}", args.cp_filename_template)
    logger.info("Param grid: {}", PARAM_GRID)

    dataframes = load_data()
    best_by_df = {}

    for df_index in args.df_index:
        cp_filename = args.cp_filename_template.format(df_index=df_index)
        change_points, cp_path = load_change_points(cp_filename)
        logger.info("Start df_index={} cp_file={}", df_index, cp_path)

        df = calculate_returns(dataframes[df_index])
        df = add_cp_target(df, change_points)
        dataset = Data(df, lags=args.lags, target_name=TARGET_NAME, h=H)
        excluded_applied, excluded_missing = exclude_features(dataset, args.excluded_features)

        logger.info("Excluded features requested ({}): {}", len(args.excluded_features), args.excluded_features)
        logger.info("Excluded features applied ({}): {}", len(excluded_applied), excluded_applied)
        if excluded_missing:
            logger.warning("Excluded features not found ({}): {}", len(excluded_missing), excluded_missing)
        logger.info("Used features ({}): {}", len(dataset.available_features), dataset.available_features)
        logger.info(
            "Target positives: {} / {}; possible target rows: {} / {}",
            int(dataset.data[TARGET_NAME].sum()),
            len(dataset.data),
            int(dataset.data["can_cp"].sum()),
            len(dataset.data),
        )

        folds = prepare_folds(dataset, args.k_folds, args.lags)
        rows = []

        for param_id, params in enumerate(param_product(PARAM_GRID), start=1):
            logger.info("df_index={} param_id={} start params={}", df_index, param_id, params)
            metrics = evaluate_params(
                params=params,
                folds=folds,
                feature_names=dataset.available_features,
                n_thresholds=args.n_thresholds,
            )
            row = {"df_index": df_index, "param_id": param_id, **params, **metrics}
            rows.append(row)
            logger.info(
                "df_index={} param_id={} f1={:.8f} threshold={:.6f} positive_rate={:.8f}",
                df_index,
                param_id,
                metrics["f1"],
                metrics["threshold"],
                metrics["positive_rate"],
            )

        results = pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)
        best = results.iloc[0].to_dict()
        param_keys = list(PARAM_GRID)
        best_by_df[str(df_index)] = {
            "params": {key: to_jsonable(best[key]) for key in param_keys},
            "threshold": to_jsonable(best["threshold"]),
            "f1": to_jsonable(best["f1"]),
            "positive_rate": to_jsonable(best["positive_rate"]),
            "target_positive_rate": to_jsonable(best["target_positive_rate"]),
        }

        results_path = out_dir / f"catboost_classifier_tuning_results_df_{df_index}_{run_id:04d}.csv"
        results.to_csv(results_path, index=False)
        logger.info("df_index={} best result: {}", df_index, best)
        logger.info("df_index={} saved tuning results to {}", df_index, results_path)

    best_path = out_dir / f"catboost_classifier_tuning_best_by_df_{run_id:04d}.json"
    with best_path.open("w", encoding="utf-8") as f:
        json.dump(best_by_df, f, indent=2)

    logger.info("Saved best params by df_index to {}", best_path)


if __name__ == "__main__":
    main()
