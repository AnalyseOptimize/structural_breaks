import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from utils.data import Data, PurgedCV
from utils.utils import calculate_returns, load_data


CP_FILENAME = "HFT_cp_0_1000_0.0001.npy"
DF_INDEX = None
TARGET_NAME = "cp"
H = 1
POSITIVE_THRESHOLD = 0.5
EXCLUDED_FEATURES = [
    "prev_day_close",
    "price_upper_limit",
    "price_lower_limit",
]


def infer_df_index(cp_filename):
    match = re.search(r"(?:^|_)cp_(\d+)_", cp_filename)
    if match:
        return int(match.group(1))

    match = re.search(r"_(\d+)_", cp_filename)
    if match:
        return int(match.group(1))

    raise ValueError("Could not infer df_index from cp filename; pass --df-index explicitly")


def load_change_points(cp_filename):
    cp_path = ROOT / "out" / cp_filename
    if not cp_path.exists():
        raise FileNotFoundError(f"Change-points file not found: {cp_path}")

    change_points = np.load(cp_path)
    if change_points.ndim != 1:
        raise ValueError("Change-points file must contain a one-dimensional array")

    return change_points.astype(int), cp_path


def add_cp_target(df, change_points):
    df = df.copy()
    df[TARGET_NAME] = 0

    cp_indices = np.asarray(change_points, dtype=int) + 1
    cp_indices = cp_indices[(0 <= cp_indices) & (cp_indices < len(df))]
    df.loc[cp_indices, TARGET_NAME] = 1

    return df


def make_model(model_name):
    if model_name == "logreg":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)

    if model_name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            loss_function="Logloss",
            random_seed=42,
            verbose=False,
        )

    if model_name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
        )

    if model_name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )

    raise ValueError(f"Unknown model: {model_name}")


def subset_to_numpy(subset):
    X = []
    y = []

    for i in range(len(subset)):
        x_i, y_i = subset[i]
        X.append(x_i.values)
        y.append(y_i)

    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def predict_positive_probability(model, X):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        if probabilities.shape[1] == 1:
            return np.full(X.shape[0], float(model.classes_[0] == 1))

        positive_class_idx = int(np.where(model.classes_ == 1)[0][0])
        return probabilities[:, positive_class_idx]

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))

    return np.asarray(model.predict(X), dtype=float)


def calc_metrics(y_true, y_prob):
    y_pred = (y_prob >= POSITIVE_THRESHOLD).astype(int)

    if np.unique(y_true).size < 2:
        roc_auc = np.nan
        pr_auc = np.nan
    else:
        roc_auc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
    }


def next_run_id(out_dir):
    existing_ids = []
    for path in out_dir.glob("baseline_train_classification_*.log"):
        match = re.fullmatch(r"baseline_train_classification_(\d+)\.log", path.name)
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
        out_dir / f"baseline_train_classification_{run_id:04d}.log",
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )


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


def test_metadata(dataset, subset, test_mask):
    idx = np.asarray(list(subset.indices), dtype=int)
    idx = idx[test_mask]
    return dataset.data.iloc[idx][[TARGET_NAME, "bv"]].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["catboost", "logreg", "xgboost", "lightgbm"], default="logreg")
    parser.add_argument("--cp-filename", type=str, default=CP_FILENAME)
    parser.add_argument("--df-index", type=int, default=DF_INDEX)
    parser.add_argument("--lags", type=int, default=5)
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--excluded-features", type=str, nargs="*", default=EXCLUDED_FEATURES)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = next_run_id(out_dir)
    setup_logger(out_dir, run_id)

    change_points, cp_path = load_change_points(args.cp_filename)
    df_index = args.df_index if args.df_index is not None else infer_df_index(args.cp_filename)

    logger.info("Start baseline_train_classification")
    logger.info(
        "run_id={} model={} target_name={} h={} lags={} k_folds={} df_index={} cp_file={}",
        run_id,
        args.model,
        TARGET_NAME,
        H,
        args.lags,
        args.k_folds,
        df_index,
        cp_path,
    )

    dataframes = load_data()
    df = calculate_returns(dataframes[df_index])
    df = add_cp_target(df, change_points)
    dataset = Data(df, lags=args.lags, target_name=TARGET_NAME, h=H)
    excluded_applied, excluded_missing = exclude_features(dataset, args.excluded_features)
    base_model = make_model(args.model)

    logger.info("Excluded features requested ({}): {}", len(args.excluded_features), args.excluded_features)
    logger.info("Excluded features applied ({}): {}", len(excluded_applied), excluded_applied)
    if excluded_missing:
        logger.warning("Excluded features not found ({}): {}", len(excluded_missing), excluded_missing)
    logger.info("Used features ({}): {}", len(dataset.available_features), dataset.available_features)
    logger.info(
        "Target positives: {} / {}",
        int(dataset.data[TARGET_NAME].sum()),
        len(dataset.data),
    )

    rows = []
    prediction_frames = []

    for fold_id, (train_data, test_data) in enumerate(PurgedCV(args.k_folds, args.lags, dataset), start=1):
        X_train, y_train = subset_to_numpy(train_data)
        X_test, y_test = subset_to_numpy(test_data)

        train_mask = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train)
        test_mask = np.isfinite(X_test).all(axis=1) & np.isfinite(y_test)

        X_train = X_train[train_mask]
        y_train = y_train[train_mask]
        X_test = X_test[test_mask]
        y_test = y_test[test_mask]

        if X_train.size == 0 or X_test.size == 0:
            logger.warning("fold={} skipped because train or test is empty after finite-value filtering", fold_id)
            continue

        if np.unique(y_train).size < 2:
            model = DummyClassifier(strategy="constant", constant=0)
        else:
            model = clone(base_model)

        model.fit(X_train, y_train)
        y_prob = predict_positive_probability(model, X_test)
        y_naive_prob = np.zeros_like(y_test, dtype=float)
        metadata = test_metadata(dataset, test_data, test_mask)
        prediction_frames.append(
            pd.DataFrame(
                {
                    "predicted_proba": y_prob,
                    "cp": metadata[TARGET_NAME].to_numpy(dtype=int),
                    "bv": metadata["bv"].to_numpy(dtype=float),
                }
            )
        )

        model_metrics = calc_metrics(y_test, y_prob)
        naive_metrics = calc_metrics(y_test, y_naive_prob)

        rows.append({"fold": fold_id, "model": args.model, **model_metrics})
        rows.append({"fold": fold_id, "model": "naive", **naive_metrics})

        logger.info(
            "fold={} model={} roc_auc={} pr_auc={} f1={:.8f} accuracy={:.8f} recall={:.8f} precision={:.8f}",
            fold_id,
            args.model,
            f"{model_metrics['roc_auc']:.8f}" if np.isfinite(model_metrics["roc_auc"]) else "nan",
            f"{model_metrics['pr_auc']:.8f}" if np.isfinite(model_metrics["pr_auc"]) else "nan",
            model_metrics["f1"],
            model_metrics["accuracy"],
            model_metrics["recall"],
            model_metrics["precision"],
        )
        logger.info(
            "fold={} model=naive roc_auc={} pr_auc={} f1={:.8f} accuracy={:.8f} recall={:.8f} precision={:.8f}",
            fold_id,
            f"{naive_metrics['roc_auc']:.8f}" if np.isfinite(naive_metrics["roc_auc"]) else "nan",
            f"{naive_metrics['pr_auc']:.8f}" if np.isfinite(naive_metrics["pr_auc"]) else "nan",
            naive_metrics["f1"],
            naive_metrics["accuracy"],
            naive_metrics["recall"],
            naive_metrics["precision"],
        )

    if not rows:
        raise RuntimeError("No folds were evaluated")

    fold_metrics = pd.DataFrame(rows)
    metric_names = ["roc_auc", "pr_auc", "f1", "accuracy", "recall", "precision"]
    result = fold_metrics.groupby("model")[metric_names].mean().reset_index()
    result = result.sort_values(["pr_auc", "roc_auc", "f1"], ascending=[False, False, False]).reset_index(drop=True)

    result_path = out_dir / f"{args.model}_train_classification_metrics.csv"
    numbered_result_path = out_dir / f"{args.model}_train_classification_metrics_{run_id:04d}.csv"
    result.to_csv(result_path, index=False)
    result.to_csv(numbered_result_path, index=False)

    predictions = pd.concat(prediction_frames, axis=0, ignore_index=True)
    predictions_path = out_dir / f"{args.model}_train_classification_predictions_{run_id:04d}.csv"
    predictions.to_csv(predictions_path, index=False)

    logger.info("Final metrics:\n{}", result)
    logger.info("Saved final table to {}", result_path)
    logger.info("Saved numbered final table to {}", numbered_result_path)
    logger.info("Saved test-fold predictions to {}", predictions_path)


if __name__ == "__main__":
    main()
