import argparse
import ast
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from utils.data import Data, PurgedCV
from utils.utils import ThresholdTuner, calculate_returns, load_data


CP_FILENAME = "HFT_cp_{df_index}_1000_0.0001.npy"
DF_INDEX = range(0,16)
TARGET_NAME = "cp"
H = 1
MIN_SEGMENT = 5
POSITIVE_THRESHOLD = 0.5
CATBOOST_BEST_PARAMS_FILENAME = "catboost_classifier_tuning_best_by_df_0002.json"
DEFAULT_CATBOOST_PARAMS = {
    "iterations": 200,
    "learning_rate": 0.05,
    "depth": 4,
    "l2_leaf_reg": 10.0,
    "auto_class_weights": "SqrtBalanced",
}
EXCLUDED_FEATURES = [
    "prev_day_close",
    "price_upper_limit",
    "price_lower_limit",
    "zero_returns",
    "g",
    "d"
]


class ConstantZeroClassifier(BaseEstimator, ClassifierMixin):
    def fit(self, X, y):
        self.classes_ = np.array([0, 1], dtype=int)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        probabilities = np.zeros((X.shape[0], 2), dtype=float)
        probabilities[:, 0] = 1.0
        return probabilities

    def predict(self, X):
        return np.zeros(np.asarray(X).shape[0], dtype=int)


class HourShiftNaiveClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, hour_feature_index):
        self.hour_feature_index = hour_feature_index

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y, dtype=int)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array")
        if not 0 <= self.hour_feature_index < X.shape[1]:
            raise ValueError("hour_feature_index is out of bounds for X")

        hours = X[:, self.hour_feature_index]
        positive_mask = y == 1
        positive_count = int(positive_mask.sum())
        self.classes_ = np.array([0, 1], dtype=int)
        self.default_probability_ = 0.0

        if positive_count == 0:
            self.hour_probabilities_ = {}
            return self

        self.hour_probabilities_ = {
            float(hour): float(np.sum(positive_mask & (hours == hour)) / positive_count)
            for hour in np.unique(hours)
        }
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array")
        hours = X[:, self.hour_feature_index]
        positive_probabilities = np.array(
            [
                self.hour_probabilities_.get(float(hour), self.default_probability_)
                for hour in hours
            ],
            dtype=float,
        )
        positive_probabilities = np.clip(positive_probabilities, 0.0, 1.0)
        return np.column_stack([1.0 - positive_probabilities, positive_probabilities])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= POSITIVE_THRESHOLD).astype(int)


def infer_df_index(cp_filename):
    match = re.search(r"(?:^|_)cp_(\d+)_", cp_filename)
    if match:
        return int(match.group(1))

    match = re.search(r"_(\d+)_", cp_filename)
    if match:
        return int(match.group(1))

    raise ValueError("Could not infer df_index from cp filename; pass --df-index explicitly")


def parse_range_expression(value):
    match = re.fullmatch(r"range\((.*)\)", value.strip())
    if not match:
        return None

    args_text = match.group(1).strip()
    if not args_text:
        raise ValueError("df-index range expression must contain at least one argument")

    try:
        range_args = [int(part.strip()) for part in args_text.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"Invalid df-index range expression: {value!r}") from exc

    if len(range_args) not in (1, 2, 3):
        raise ValueError(f"df-index range expression expects 1 to 3 arguments: {value!r}")

    try:
        return list(range(*range_args))
    except ValueError as exc:
        raise ValueError(f"Invalid df-index range expression {value!r}: {exc}") from exc


def parse_slice_expression(value):
    parts = [part.strip() for part in value.split(":")]
    if len(parts) not in (2, 3) or not parts[1]:
        raise ValueError(f"Invalid df-index slice expression: {value!r}")

    start = int(parts[0]) if parts[0] else 0
    stop = int(parts[1])
    step = int(parts[2]) if len(parts) == 3 and parts[2] else 1
    return list(range(start, stop, step))


def parse_df_index_token(value):
    if isinstance(value, np.integer):
        return [int(value)]
    if isinstance(value, int):
        return [value]
    if isinstance(value, range):
        return list(value)
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise ValueError("df-index value must not be empty")

        range_values = parse_range_expression(value)
        if range_values is not None:
            return range_values

        if value[0] in "[({":
            try:
                return parse_df_index_token(ast.literal_eval(value))
            except (SyntaxError, ValueError) as exc:
                raise ValueError(f"Invalid df-index iterable expression: {value!r}") from exc

        if "," in value:
            values = []
            for part in value.split(","):
                values.extend(parse_df_index_token(part))
            return values

        if ":" in value:
            return parse_slice_expression(value)

        return [int(value)]

    try:
        iterator = iter(value)
    except TypeError as exc:
        raise TypeError(f"df-index must be an int, string, range, or iterable; got {type(value).__name__}") from exc

    values = []
    for item in iterator:
        values.extend(parse_df_index_token(item))
    return values


def normalize_df_indices(value):
    values = parse_df_index_token(value)
    if not values:
        raise ValueError("At least one df-index must be provided")

    result = []
    seen = set()
    for df_index in values:
        if df_index in seen:
            continue
        result.append(df_index)
        seen.add(df_index)

    return result


def format_cp_filename(cp_filename_template, df_index):
    try:
        return cp_filename_template.format(df_index=df_index)
    except KeyError as exc:
        raise ValueError(
            f"Unsupported placeholder {{{exc.args[0]}}} in cp filename template: {cp_filename_template!r}"
        ) from exc


def load_change_points(cp_filename):
    cp_path = ROOT / "out" / cp_filename
    if not cp_path.exists():
        raise FileNotFoundError(f"Change-points file not found: {cp_path}")

    change_points = np.load(cp_path)
    if change_points.ndim != 1:
        raise ValueError("Change-points file must contain a one-dimensional array")

    return change_points.astype(int), cp_path


def resolve_catboost_best_params_path(path_value, out_dir):
    path = Path(path_value)
    if path.is_absolute():
        return path

    candidates = [
        out_dir / path,
        ROOT / path,
        Path.cwd() / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[0]


def load_catboost_best_params(path, df_index):
    if not path.exists():
        raise FileNotFoundError(f"CatBoost best params file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        best_by_df = json.load(f)

    entry = best_by_df.get(str(df_index))
    if entry is None:
        available = ", ".join(sorted(best_by_df))
        raise KeyError(f"No CatBoost best params for df_index={df_index} in {path}; available keys: {available}")

    params = entry.get("params") if isinstance(entry, dict) else None
    if not isinstance(params, dict) or not params:
        raise ValueError(f"CatBoost best params entry for df_index={df_index} must contain a non-empty 'params' dict")

    return params, entry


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


def make_model(model_name, catboost_params=None, feature_names=None):
    model_name = model_name.removesuffix("_no_aware")
    if model_name == "logreg":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)

    if model_name == "constant":
        return ConstantZeroClassifier()

    if model_name == "naive":
        feature_names = list(feature_names or [])
        if "hour" not in feature_names:
            raise ValueError("Naive hour-based model requires the 'hour' feature")
        return HourShiftNaiveClassifier(hour_feature_index=feature_names.index("hour"))

    if model_name == "catboost":
        from catboost import CatBoostClassifier

        best_params = dict(DEFAULT_CATBOOST_PARAMS)
        if catboost_params is not None:
            best_params.update(catboost_params)
        model_params = {
            **best_params,
            "loss_function": "Logloss",
            "random_seed": 42,
            "verbose": False,
        }
        return CatBoostClassifier(
            **model_params,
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


def can_fit_single_class(model_name):
    return model_name in {"constant", "naive"}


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


def false_positive_rate(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    negative_mask = y_true == 0
    negative_count = int(negative_mask.sum())
    if negative_count == 0:
        return np.nan

    false_positives = int(np.sum(negative_mask & (y_pred == 1)))
    return false_positives / negative_count


def calc_metrics(y_true, y_prob, threshold=POSITIVE_THRESHOLD):
    y_pred = (y_prob >= threshold).astype(int)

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
        "fpr": false_positive_rate(y_true, y_pred),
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
    target_idx = idx + dataset.h
    target_idx = target_idx[test_mask]
    return dataset.data.iloc[target_idx][[TARGET_NAME, "bv", "can_cp"]].reset_index(drop=True)


def target_can_cp(dataset, subset):
    idx = np.asarray(list(subset.indices), dtype=int)
    target_idx = idx + dataset.h
    return dataset.data.iloc[target_idx]["can_cp"].to_numpy(dtype=bool)


def prediction_eligibility(dataset, subset, no_aware=False):
    """No-aware models never consult offline A_t, including during training."""
    if no_aware:
        return np.ones(len(subset), dtype=bool)
    return target_can_cp(dataset, subset)


def prepare_prediction_dataset(df, lags, excluded_features, no_aware=False):
    dataset = Data(df, lags=lags, target_name=TARGET_NAME, h=H)
    exclusions = list(excluded_features)
    if no_aware:
        # Drop all CP-history predictors, even if the ordinary exclusion list
        # is empty. Targets remain available solely for supervised learning.
        exclusions += [name for name in dataset.available_features
                       if name in {TARGET_NAME, "can_cp"} or name.startswith("cp_")]
    applied, missing = exclude_features(dataset, exclusions)
    return dataset, applied, missing


def subset_index_bounds(subset, mask=None):
    idx = np.asarray(list(subset.indices), dtype=int)
    if mask is not None:
        idx = idx[mask]
    if idx.size == 0:
        return None, None
    return int(idx.min()), int(idx.max())


def save_model(model, model_dir, fold_id, model_name):
    model_dir.mkdir(parents=True, exist_ok=True)
    if model_name.removesuffix("_no_aware") == "catboost" and hasattr(model, "save_model"):
        model_path = model_dir / f"fold_{fold_id:04d}.cbm"
        model.save_model(model_path)
    else:
        model_path = model_dir / f"fold_{fold_id:04d}.joblib"
        joblib.dump(model, model_path)
    return model_path


def to_jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    return value


def resolve_df_indices(raw_df_index, cp_filename):
    if raw_df_index is not None:
        return normalize_df_indices(raw_df_index)
    if cp_filename and "{df_index" not in cp_filename:
        return [infer_df_index(cp_filename)]
    return normalize_df_indices(DF_INDEX)


def run_for_df_index(
    args,
    out_dir,
    run_id,
    run_dir,
    dataframes,
    df_index,
    cp_filename,
    multiple_df_indices,
):
    no_aware = args.model.endswith("_no_aware")
    family = args.model.removesuffix("_no_aware")
    change_points, cp_path = load_change_points(cp_filename)
    catboost_params = None
    catboost_best_entry = None
    catboost_best_params_path = None
    model_dir = run_dir / f"df_{df_index}" if multiple_df_indices else run_dir

    logger.info("Start df_index={} cp_file={}", df_index, cp_path)

    if family == "catboost":
        catboost_best_params_path = resolve_catboost_best_params_path(args.catboost_best_params_file, out_dir)
        catboost_params, catboost_best_entry = load_catboost_best_params(catboost_best_params_path, df_index)
        logger.info(
            "Loaded CatBoost best params from {} for df_index={}: params={} tuning_f1={} tuning_threshold={}",
            catboost_best_params_path,
            df_index,
            catboost_params,
            catboost_best_entry.get("f1"),
            catboost_best_entry.get("threshold"),
        )

    df = calculate_returns(dataframes[df_index])
    df = add_cp_target(df, change_points)
    dataset, excluded_applied, excluded_missing = prepare_prediction_dataset(
        df, args.lags, args.excluded_features, no_aware=no_aware)
    base_model = make_model(args.model, catboost_params=catboost_params, feature_names=dataset.available_features)

    logger.info("df_index={} excluded features requested ({}): {}", df_index, len(args.excluded_features), args.excluded_features)
    logger.info("df_index={} excluded features applied ({}): {}", df_index, len(excluded_applied), excluded_applied)
    if excluded_missing:
        logger.warning("df_index={} excluded features not found ({}): {}", df_index, len(excluded_missing), excluded_missing)
    logger.info("df_index={} used features ({}): {}", df_index, len(dataset.available_features), dataset.available_features)
    logger.info(
        "df_index={} target positives: {} / {}",
        df_index,
        int(dataset.data[TARGET_NAME].sum()),
        len(dataset.data),
    )
    logger.info(
        "df_index={} rows where target shift is possible: {} / {}",
        df_index,
        int(dataset.data["can_cp"].sum()),
        len(dataset.data),
    )

    rows = []
    prediction_frames = []
    oof_y_true = []
    oof_y_prob = []

    for fold_id, (train_data, test_data) in enumerate(PurgedCV(args.k_folds, args.lags, dataset), start=1):
        X_train, y_train = subset_to_numpy(train_data)
        X_test, y_test = subset_to_numpy(test_data)
        train_can_cp = prediction_eligibility(dataset, train_data, no_aware=no_aware)
        test_can_cp = prediction_eligibility(dataset, test_data, no_aware=no_aware)

        train_mask = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train) & train_can_cp
        test_mask = np.isfinite(X_test).all(axis=1) & np.isfinite(y_test)
        test_can_cp = test_can_cp[test_mask]

        X_train = X_train[train_mask]
        y_train = y_train[train_mask]
        X_test = X_test[test_mask]
        y_test = y_test[test_mask]

        train_start, train_end = subset_index_bounds(train_data, train_mask)
        test_start, test_end = subset_index_bounds(test_data, test_mask)
        logger.info(
            "df_index={} fold={} train_index_start={} train_index_end={} test_index_start={} test_index_end={}",
            df_index,
            fold_id,
            train_start,
            train_end,
            test_start,
            test_end,
        )

        if X_train.size == 0 or X_test.size == 0:
            logger.warning(
                "df_index={} fold={} skipped because train or test is empty after finite-value filtering",
                df_index,
                fold_id,
            )
            continue

        if np.unique(y_train).size < 2 and not can_fit_single_class(args.model):
            model = ConstantZeroClassifier()
        else:
            model = clone(base_model)

        model.fit(X_train, y_train)
        model_path = save_model(model, model_dir, fold_id, args.model)
        logger.info("df_index={} fold={} saved_model={}", df_index, fold_id, model_path)
        y_prob = predict_positive_probability(model, X_test)
        if not no_aware:
            y_prob = np.where(test_can_cp, y_prob, 0.0)
        constant_model = ConstantZeroClassifier().fit(X_train, y_train)
        y_constant_prob = predict_positive_probability(constant_model, X_test)
        y_constant_prob = np.where(test_can_cp, y_constant_prob, 0.0)
        oof_y_true.append(y_test[test_can_cp])
        oof_y_prob.append(y_prob[test_can_cp])
        metadata = test_metadata(dataset, test_data, test_mask)
        prediction_frames.append(
            pd.DataFrame(
                {
                    "predicted_proba": y_prob,
                    "cp": metadata[TARGET_NAME].to_numpy(dtype=int),
                    "bv": metadata["bv"].to_numpy(dtype=float),
                    "can_cp": metadata["can_cp"].to_numpy(dtype=int),
                    # can_cp is diagnostic only for no-aware runs. Evaluation
                    # includes all finite rows; predictions are not gated.
                    "evaluation_mask": test_can_cp.astype(int),
                    "fold": fold_id,
                    "observation": np.asarray(test_data.indices)[test_mask] + dataset.h + dataset.max_lag,
                }
            )
        )

        if not np.any(test_can_cp):
            logger.warning(
                "df_index={} fold={} has no test rows where target shift is possible; metrics skipped",
                df_index,
                fold_id,
            )
            continue

        model_metrics = calc_metrics(y_test[test_can_cp], y_prob[test_can_cp])
        constant_metrics = calc_metrics(y_test[test_can_cp], y_constant_prob[test_can_cp])

        rows.append({"fold": fold_id, "model": args.model, **model_metrics})
        if args.model != "constant" and not no_aware:
            rows.append({"fold": fold_id, "model": "constant", **constant_metrics})

        logger.info(
            (
                "df_index={} fold={} model={} roc_auc={} pr_auc={} f1={:.8f} accuracy={:.8f} "
                "recall={:.8f} precision={:.8f} fpr={:.8f}"
            ),
            df_index,
            fold_id,
            args.model,
            f"{model_metrics['roc_auc']:.8f}" if np.isfinite(model_metrics["roc_auc"]) else "nan",
            f"{model_metrics['pr_auc']:.8f}" if np.isfinite(model_metrics["pr_auc"]) else "nan",
            model_metrics["f1"],
            model_metrics["accuracy"],
            model_metrics["recall"],
            model_metrics["precision"],
            model_metrics["fpr"],
        )
        if args.model != "constant" and not no_aware:
            logger.info(
                (
                    "df_index={} fold={} model=constant roc_auc={} pr_auc={} f1={:.8f} accuracy={:.8f} "
                    "recall={:.8f} precision={:.8f} fpr={:.8f}"
                ),
                df_index,
                fold_id,
                f"{constant_metrics['roc_auc']:.8f}" if np.isfinite(constant_metrics["roc_auc"]) else "nan",
                f"{constant_metrics['pr_auc']:.8f}" if np.isfinite(constant_metrics["pr_auc"]) else "nan",
                constant_metrics["f1"],
                constant_metrics["accuracy"],
                constant_metrics["recall"],
                constant_metrics["precision"],
                constant_metrics["fpr"],
            )

    if not rows:
        raise RuntimeError(f"No folds were evaluated for df_index={df_index}")

    if not oof_y_true:
        raise RuntimeError(f"No out-of-fold rows where target shift is possible for df_index={df_index}")

    y_true_oof = np.concatenate(oof_y_true)
    y_prob_oof = np.concatenate(oof_y_prob)
    threshold_tuner = ThresholdTuner().fit(y_true_oof, y_prob_oof)
    tuned_metrics = calc_metrics(y_true_oof, y_prob_oof, threshold=threshold_tuner.threshold_)
    rows.append({"fold": "oof", "model": f"{args.model}_tuned", **tuned_metrics})
    logger.info(
        "df_index={} tuned threshold={} tuned_f1={:.8f} tuned_roc_auc={} tuned_pr_auc={} tuned_fpr={:.8f}",
        df_index,
        f"{threshold_tuner.threshold_:.6f}",
        tuned_metrics["f1"],
        f"{tuned_metrics['roc_auc']:.8f}" if np.isfinite(tuned_metrics["roc_auc"]) else "nan",
        f"{tuned_metrics['pr_auc']:.8f}" if np.isfinite(tuned_metrics["pr_auc"]) else "nan",
        tuned_metrics["fpr"],
    )

    fold_metrics = pd.DataFrame(rows)
    metric_names = ["roc_auc", "pr_auc", "f1", "accuracy", "recall", "precision", "fpr"]
    result = fold_metrics.groupby("model")[metric_names].mean().reset_index()
    result = result.sort_values(["pr_auc", "roc_auc", "f1"], ascending=[False, False, False]).reset_index(drop=True)

    if multiple_df_indices:
        result_path = out_dir / f"{args.model}_train_classification_metrics_df_{df_index}.csv"
        numbered_result_path = out_dir / f"{args.model}_train_classification_metrics_df_{df_index}_{run_id:04d}.csv"
        predictions_path = out_dir / f"{args.model}_train_classification_predictions_df_{df_index}_{run_id:04d}.csv"
    else:
        result_path = out_dir / f"{args.model}_train_classification_metrics.csv"
        numbered_result_path = out_dir / f"{args.model}_train_classification_metrics_{run_id:04d}.csv"
        predictions_path = out_dir / f"{args.model}_train_classification_predictions_{run_id:04d}.csv"

    result.to_csv(result_path, index=False)
    result.to_csv(numbered_result_path, index=False)

    predictions = pd.concat(prediction_frames, axis=0, ignore_index=True)
    predictions.to_csv(predictions_path, index=False)

    threshold_path = model_dir / "threshold.json"
    with threshold_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "df_index": to_jsonable(df_index),
                "model": args.model,
                "uses_cp_history": not no_aware,
                "uses_eligibility_mask": not no_aware,
                "features": list(dataset.available_features),
                "evaluation_population": "all_finite" if no_aware else "can_cp",
                "cp_file": str(cp_path),
                "threshold": to_jsonable(threshold_tuner.threshold_),
                "best_f1": to_jsonable(threshold_tuner.best_score_),
                "metrics": to_jsonable(tuned_metrics),
                "catboost_best_params_file": str(catboost_best_params_path) if catboost_best_params_path else None,
                "catboost_params": to_jsonable(catboost_params),
                "catboost_tuning_metadata": to_jsonable(
                    {
                        key: value
                        for key, value in (catboost_best_entry or {}).items()
                        if key != "params"
                    }
                )
                if catboost_best_entry
                else None,
            },
            f,
            indent=2,
        )

    logger.info("df_index={} final metrics:\n{}", df_index, result)
    logger.info("df_index={} saved final table to {}", df_index, result_path)
    logger.info("df_index={} saved numbered final table to {}", df_index, numbered_result_path)
    logger.info("df_index={} saved test-fold predictions to {}", df_index, predictions_path)
    logger.info("df_index={} saved fold models to {}", df_index, model_dir)
    logger.info("df_index={} saved tuned threshold to {}", df_index, threshold_path)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["catboost", "logreg", "catboost_no_aware", "logreg_no_aware", "xgboost", "lightgbm", "naive", "constant"], default="logreg")
    parser.add_argument("--cp-filename-template", type=str, default=CP_FILENAME)
    parser.add_argument("--cp-filename", type=str, default=None)
    parser.add_argument("--df-index", nargs="*", default=None)
    parser.add_argument("--lags", type=int, default=5)
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--excluded-features", type=str, nargs="*", default=EXCLUDED_FEATURES)
    parser.add_argument("--catboost-best-params-file", type=str, default=CATBOOST_BEST_PARAMS_FILENAME)
    args = parser.parse_args()

    cp_filename_template = args.cp_filename if args.cp_filename is not None else args.cp_filename_template
    df_indices = resolve_df_indices(args.df_index, args.cp_filename)
    if len(df_indices) > 1 and "{df_index" not in cp_filename_template:
        raise ValueError("Multiple df-index values require a cp filename template with {df_index}")

    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = next_run_id(out_dir)
    run_name = f"{args.model}_classification_{run_id:04d}"
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(out_dir, run_id)

    logger.info("Start baseline_train_classification")
    logger.info(
        "run_id={} run_name={} model={} target_name={} h={} lags={} k_folds={} df_indices={} cp_filename_template={}",
        run_id,
        run_name,
        args.model,
        TARGET_NAME,
        H,
        args.lags,
        args.k_folds,
        df_indices,
        cp_filename_template,
    )

    dataframes = load_data()
    multiple_df_indices = len(df_indices) > 1
    combined_results = []

    for df_index in df_indices:
        cp_filename = format_cp_filename(cp_filename_template, df_index)
        result = run_for_df_index(
            args=args,
            out_dir=out_dir,
            run_id=run_id,
            run_dir=run_dir,
            dataframes=dataframes,
            df_index=df_index,
            cp_filename=cp_filename,
            multiple_df_indices=multiple_df_indices,
        )
        result_with_df = result.copy()
        result_with_df.insert(0, "df_index", df_index)
        combined_results.append(result_with_df)

    if multiple_df_indices:
        combined_result = pd.concat(combined_results, axis=0, ignore_index=True)
        result_path = out_dir / f"{args.model}_train_classification_metrics.csv"
        numbered_result_path = out_dir / f"{args.model}_train_classification_metrics_{run_id:04d}.csv"
        combined_result.to_csv(result_path, index=False)
        combined_result.to_csv(numbered_result_path, index=False)
        logger.info("Saved combined final table to {}", result_path)
        logger.info("Saved numbered combined final table to {}", numbered_result_path)


if __name__ == "__main__":
    main()
