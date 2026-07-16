from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ARDRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.multitest import multipletests


FeatureType = Literal["continuous", "binary"]
CovType = Literal["HC0", "HC1", "HC2", "HC3"]


PROJECT_BINARY_FEATURES = {
    "cp_last_5",
    "cp_last_10",
    "quantile_99_breach",
    "quantile_999_breach",
    "quantile_99_breach_last1",
    "quantile_999_breach_last1",
    "quantile_99_breach_last5",
    "quantile_999_breach_last5",
    "quantile_99_breach_last10",
    "quantile_999_breach_last10",
    "rolling_breach_rate3",
    "rolling_breach_rate5",
}

PROJECT_BINARY_LAGGED_BASE_FEATURES = {
    "nonzero_volume",
}


@dataclass
class ContinuousConditionalModel:
    preprocessor: ColumnTransformer
    model: ARDRegression
    mu: np.ndarray
    sigma: np.ndarray
    sigma_replaced_share: float
    clip_bounds: tuple[float, float] | None


@dataclass
class BinaryConditionalModel:
    model: CatBoostClassifier | None
    values: tuple[object, ...]
    positive_probability: np.ndarray


def infer_feature_types(
    X: pd.DataFrame,
    features: list[str] | None = None,
    *,
    max_binary_unique: int = 2,
) -> dict[str, FeatureType]:
    """Infer a simple continuous/binary feature map from observed values.

    Prefer project_feature_types for engineered project features. This fallback
    treats exactly two observed non-missing values as binary; constant features
    are not binary conditional targets.
    """

    features = list(features or X.columns)
    feature_types: dict[str, FeatureType] = {}
    for feature in features:
        non_missing = pd.Series(X[feature]).dropna().unique()
        if len(non_missing) == max_binary_unique:
            feature_types[feature] = "binary"
        else:
            feature_types[feature] = "continuous"
    return feature_types


def project_feature_types(features: list[str]) -> dict[str, FeatureType]:
    """Return feature types from the feature engineering code in utils/features.py.

    This is intentionally name-based rather than data-based. Some continuous
    features can be constant inside an expanding-window fold, but that should
    not turn them into binary conditional targets for CPI.
    """

    feature_types: dict[str, FeatureType] = {}
    for feature in features:
        base_feature = feature.rsplit("_lag", 1)[0] if "_lag" in feature else feature
        if feature in PROJECT_BINARY_FEATURES or base_feature in PROJECT_BINARY_LAGGED_BASE_FEATURES:
            feature_types[feature] = "binary"
        else:
            feature_types[feature] = "continuous"
    return feature_types


def _validate_inputs(
    prediction_model,
    X_reference: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    feature_types: dict[str, FeatureType],
    features: list[str],
    alpha: float,
    cov_type: str,
    n_conditional_samples: int,
) -> np.ndarray:
    if not hasattr(prediction_model, "predict_proba"):
        raise TypeError("prediction_model must expose predict_proba")
    if not isinstance(X_reference, pd.DataFrame) or not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_reference and X_test must be pandas DataFrame objects")
    if list(X_reference.columns) != list(X_test.columns):
        raise ValueError("X_reference and X_test must have identical columns in the same order")
    missing_features = [feature for feature in features if feature not in X_test.columns]
    if missing_features:
        raise KeyError(f"Requested features are absent from X_test: {missing_features}")
    missing_types = [feature for feature in features if feature not in feature_types]
    if missing_types:
        raise KeyError(f"feature_types is missing entries for: {missing_types}")
    unsupported = {feature: feature_types[feature] for feature in features if feature_types[feature] not in {"continuous", "binary"}}
    if unsupported:
        raise ValueError(f"Unsupported feature types: {unsupported}")
    if n_conditional_samples < 1:
        raise ValueError("n_conditional_samples must be at least 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if cov_type not in {"HC0", "HC1", "HC2", "HC3"}:
        raise ValueError("cov_type must be one of HC0, HC1, HC2, HC3")

    if isinstance(y_test, pd.Series):
        if not y_test.index.equals(X_test.index):
            raise ValueError("X_test and y_test indexes must match")
        y = y_test.to_numpy()
    else:
        y = np.asarray(y_test)
    if len(y) != len(X_test):
        raise ValueError("y_test length must match X_test")
    return y.astype(int)


def _predict_positive_proba(prediction_model, X: pd.DataFrame, probability_eps: float) -> np.ndarray:
    probabilities = np.asarray(prediction_model.predict_proba(X))
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("prediction_model.predict_proba must return a two-column probability matrix")
    p = probabilities[:, 1].astype(float)
    return np.clip(p, probability_eps, 1.0 - probability_eps)


def _binary_logloss_vector(y: np.ndarray, p: np.ndarray, eps: float) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    y = np.asarray(y, dtype=float)
    return -y * np.log(p) - (1.0 - y) * np.log1p(-p)


def _hc_standard_error(delta_bar: np.ndarray, cov_type: CovType) -> float:
    delta_bar = np.asarray(delta_bar, dtype=float)
    n = delta_bar.size
    if n < 2:
        return np.nan
    residuals = delta_bar - np.mean(delta_bar)
    h = 1.0 / n
    var_hc0 = np.sum(residuals**2) / (n**2)
    if cov_type == "HC0":
        var = var_hc0
    elif cov_type == "HC1":
        var = (n / (n - 1)) * var_hc0
    elif cov_type == "HC2":
        var = np.sum(residuals**2 / (1.0 - h)) / (n**2)
    elif cov_type == "HC3":
        var = np.sum(residuals**2 / ((1.0 - h) ** 2)) / (n**2)
    else:
        raise ValueError(cov_type)
    return float(np.sqrt(max(var, 0.0)))


def _inference_from_delta(
    delta_bar: np.ndarray,
    *,
    alpha: float,
    cov_type: CovType,
) -> dict[str, float]:
    n = int(len(delta_bar))
    cpi = float(np.mean(delta_bar)) if n else np.nan
    se = _hc_standard_error(delta_bar, cov_type)
    df = max(n - 1, 1)
    if not np.isfinite(se) or se <= 0:
        t_stat = np.inf if cpi > 0 else (-np.inf if cpi < 0 else 0.0)
        p_value = 0.0 if cpi > 0 else 1.0
        ci_lower_one = cpi
        ci_lower_two = cpi
        ci_upper_two = cpi
    else:
        t_stat = cpi / se
        p_value = 1.0 - stats.t.cdf(t_stat, df=df)
        ci_lower_one = cpi - stats.t.ppf(1.0 - alpha, df=df) * se
        q_two = stats.t.ppf(1.0 - alpha / 2.0, df=df)
        ci_lower_two = cpi - q_two * se
        ci_upper_two = cpi + q_two * se
    return {
        "cpi": cpi,
        "se": se,
        "cov_type": cov_type,
        "t_stat": float(t_stat),
        "p_value_one_sided": float(p_value),
        "ci_lower_one_sided": float(ci_lower_one),
        "ci_upper_one_sided": np.inf,
        "ci_lower_two_sided": float(ci_lower_two),
        "ci_upper_two_sided": float(ci_upper_two),
    }


def _make_ard_preprocessor(
    X_reference_minus_j: pd.DataFrame,
    categorical_features: list[str],
) -> ColumnTransformer:
    categorical_features = [feature for feature in categorical_features if feature in X_reference_minus_j.columns]
    numeric_features = [feature for feature in X_reference_minus_j.columns if feature not in categorical_features]

    transformers = []
    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )
    if not transformers:
        raise ValueError("No regressors remain after removing the tested feature")
    return ColumnTransformer(transformers, sparse_threshold=0.0)


def _fit_continuous_conditional_model(
    feature: str,
    X_reference: pd.DataFrame,
    X_test: pd.DataFrame,
    categorical_features: list[str],
    *,
    min_std: float,
    ard_params: dict | None,
    clip_continuous_samples: bool,
    continuous_clip_bounds: dict[str, tuple[float, float]] | None,
) -> ContinuousConditionalModel:
    X_reference_minus = X_reference.drop(columns=[feature])
    X_test_minus = X_test.drop(columns=[feature])
    y_reference = pd.to_numeric(X_reference[feature], errors="coerce").to_numpy(dtype=float)
    valid_reference = np.isfinite(y_reference)
    if valid_reference.sum() < 2:
        raise ValueError(f"Continuous feature {feature!r} has fewer than two finite reference values")

    preprocessor = _make_ard_preprocessor(X_reference_minus, categorical_features)
    X_reference_prepared = preprocessor.fit_transform(X_reference_minus.iloc[valid_reference])
    X_test_prepared = preprocessor.transform(X_test_minus)
    X_reference_prepared = np.asarray(X_reference_prepared, dtype=float)
    X_test_prepared = np.asarray(X_test_prepared, dtype=float)

    model = ARDRegression(**(ard_params or {}))
    model.fit(X_reference_prepared, y_reference[valid_reference])
    mu, sigma = model.predict(X_test_prepared, return_std=True)
    sigma = np.asarray(sigma, dtype=float)
    invalid_sigma = ~np.isfinite(sigma) | (sigma < min_std)
    sigma[invalid_sigma] = min_std

    clip_bounds = None
    if clip_continuous_samples:
        if continuous_clip_bounds and feature in continuous_clip_bounds:
            clip_bounds = continuous_clip_bounds[feature]
        else:
            finite_ref = y_reference[valid_reference]
            clip_bounds = (float(np.min(finite_ref)), float(np.max(finite_ref)))

    return ContinuousConditionalModel(
        preprocessor=preprocessor,
        model=model,
        mu=np.asarray(mu, dtype=float),
        sigma=sigma,
        sigma_replaced_share=float(np.mean(invalid_sigma)),
        clip_bounds=clip_bounds,
    )


def _fit_binary_conditional_model(
    feature: str,
    X_reference: pd.DataFrame,
    X_test: pd.DataFrame,
    categorical_features: list[str],
    *,
    random_state: int,
    binary_conditional_model_params: dict | None,
) -> BinaryConditionalModel:
    reference_values = pd.Series(X_reference[feature]).dropna().unique()
    if len(reference_values) == 1:
        return BinaryConditionalModel(
            model=None,
            values=(reference_values[0],),
            positive_probability=np.zeros(len(X_test), dtype=float),
        )
    if len(reference_values) != 2:
        raise ValueError(f"Binary feature {feature!r} must have exactly two non-missing values; got {len(reference_values)}")
    values = (reference_values[0], reference_values[1])
    value_to_code = {values[0]: 0, values[1]: 1}
    y_reference = X_reference[feature].map(value_to_code)
    valid_reference = y_reference.notna().to_numpy()
    if valid_reference.sum() < 2 or y_reference.iloc[valid_reference].nunique() != 2:
        raise ValueError(f"Binary feature {feature!r} needs both classes in the reference data")

    X_reference_minus = X_reference.drop(columns=[feature])
    X_test_minus = X_test.drop(columns=[feature])
    cat_features = [column for column in categorical_features if column in X_reference_minus.columns]
    params = {
        "loss_function": "Logloss",
        "random_seed": random_state,
        "verbose": False,
        "allow_writing_files": False,
        **(binary_conditional_model_params or {}),
    }
    model = CatBoostClassifier(**params)
    model.fit(
        X_reference_minus.iloc[valid_reference],
        y_reference.iloc[valid_reference].astype(int),
        cat_features=cat_features or None,
    )
    probabilities = np.asarray(model.predict_proba(X_test_minus))
    positive_probability = probabilities[:, 1].astype(float)
    return BinaryConditionalModel(
        model=model,
        values=values,
        positive_probability=np.clip(positive_probability, 0.0, 1.0),
    )


def _conditional_diagnostics(
    feature: str,
    feature_type: FeatureType,
    conditional_model: ContinuousConditionalModel | BinaryConditionalModel,
    X_test: pd.DataFrame,
    rng: np.random.Generator,
) -> dict:
    original = X_test[feature]
    if feature_type == "binary":
        model = conditional_model
        if len(model.values) == 1:
            return {
                "degenerate_reference_distribution": True,
                "constant_generated_value": model.values[0],
                "original_constant_match_rate": float(np.mean(original == model.values[0])),
                "mean_predicted_probability": 0.0,
                "generated_positive_rate_expected": 0.0,
            }
        value_to_code = {model.values[0]: 0, model.values[1]: 1}
        y_binary = original.map(value_to_code)
        valid = y_binary.notna().to_numpy()
        diagnostics = {
            "original_positive_rate": float(np.mean(y_binary.iloc[valid])) if valid.any() else np.nan,
            "mean_predicted_probability": float(np.mean(model.positive_probability)),
            "generated_positive_rate_expected": float(np.mean(model.positive_probability)),
        }
        if valid.any() and y_binary.iloc[valid].nunique() == 2:
            diagnostics["conditional_logloss"] = float(
                log_loss(y_binary.iloc[valid].astype(int), model.positive_probability[valid], labels=[0, 1])
            )
            diagnostics["brier_score"] = float(
                brier_score_loss(y_binary.iloc[valid].astype(int), model.positive_probability[valid])
            )
        return diagnostics

    model = conditional_model
    y_cont = pd.to_numeric(original, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y_cont)
    diag_sample = rng.normal(model.mu, model.sigma)
    if model.clip_bounds is not None:
        diag_sample = np.clip(diag_sample, model.clip_bounds[0], model.clip_bounds[1])
    standardized_residuals = (y_cont[valid] - model.mu[valid]) / model.sigma[valid] if valid.any() else np.array([])
    return {
        "rmse_mu": float(np.sqrt(mean_squared_error(y_cont[valid], model.mu[valid]))) if valid.any() else np.nan,
        "sigma_mean": float(np.mean(model.sigma)),
        "sigma_median": float(np.median(model.sigma)),
        "sigma_replaced_share": model.sigma_replaced_share,
        "original_mean": float(np.nanmean(y_cont)),
        "original_std": float(np.nanstd(y_cont)),
        "original_quantiles": np.nanquantile(y_cont, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist(),
        "generated_mean_one_draw": float(np.mean(diag_sample)),
        "generated_std_one_draw": float(np.std(diag_sample)),
        "generated_quantiles_one_draw": np.quantile(diag_sample, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist(),
        "standardized_residual_mean": float(np.mean(standardized_residuals)) if standardized_residuals.size else np.nan,
        "standardized_residual_std": float(np.std(standardized_residuals)) if standardized_residuals.size else np.nan,
        "clip_bounds": model.clip_bounds,
    }


def _generate_conditional_samples(
    conditional_model: ContinuousConditionalModel | BinaryConditionalModel,
    feature_type: FeatureType,
    draw_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if feature_type == "continuous":
        model = conditional_model
        samples = rng.normal(model.mu[None, :], model.sigma[None, :], size=(draw_count, model.mu.size))
        if model.clip_bounds is not None:
            samples = np.clip(samples, model.clip_bounds[0], model.clip_bounds[1])
        return samples

    model = conditional_model
    if len(model.values) == 1:
        return np.full((draw_count, model.positive_probability.size), model.values[0], dtype=object)
    draws = rng.random(size=(draw_count, model.positive_probability.size)) < model.positive_probability[None, :]
    samples = np.empty(draws.shape, dtype=object)
    samples[~draws] = model.values[0]
    samples[draws] = model.values[1]
    return samples


def _apply_multiple_testing(results: pd.DataFrame, multiple_testing: str | None, alpha: float) -> pd.DataFrame:
    if multiple_testing is None or results.empty:
        return results
    multiple_testing = multiple_testing.lower()
    p_values = results["p_value_one_sided"].to_numpy(dtype=float)
    if multiple_testing in {"holm", "both"}:
        reject, p_adj, _, _ = multipletests(p_values, alpha=alpha, method="holm")
        results["p_value_holm"] = p_adj
        results["reject_holm"] = reject
    if multiple_testing in {"bh", "fdr_bh", "both"}:
        reject, p_adj, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")
        results["p_value_bh"] = p_adj
        results["reject_bh"] = reject
    if multiple_testing not in {"holm", "bh", "fdr_bh", "both"}:
        raise ValueError("multiple_testing must be None, 'holm', 'bh', 'fdr_bh', or 'both'")
    return results


def estimate_cpi(
    prediction_model,
    X_reference: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    feature_types: dict[str, FeatureType],
    features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    n_conditional_samples: int = 100,
    alpha: float = 0.05,
    cov_type: CovType = "HC1",
    random_state: int = 42,
    min_std: float = 1e-8,
    probability_eps: float = 1e-15,
    ard_params: dict | None = None,
    binary_conditional_model_params: dict | None = None,
    clip_continuous_samples: bool = False,
    continuous_clip_bounds: dict[str, tuple[float, float]] | None = None,
    batch_size: int | None = None,
    store_delta_draws: bool = False,
    return_details: bool = True,
    multiple_testing: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Estimate feature-wise Conditional Predictive Impact for a fixed model.

    The prediction model is never refit. For each tested feature, this function
    learns an approximation of P(X_j | X_-j) on X_reference, draws conditional
    replacements on X_test, and tests whether binary log-loss increases.

    P-values and confidence intervals rely on the estimated conditional model;
    poor knockoff/conditional samples can make the inference unreliable.
    """

    features = list(features or X_test.columns)
    categorical_features = list(categorical_features or [])
    y = _validate_inputs(
        prediction_model,
        X_reference,
        X_test,
        y_test,
        feature_types,
        features,
        alpha,
        cov_type,
        n_conditional_samples,
    )
    X_reference = X_reference.copy(deep=True)
    X_test = X_test.copy(deep=True)
    p_original = _predict_positive_proba(prediction_model, X_test, probability_eps)
    original_loss = _binary_logloss_vector(y, p_original, probability_eps)
    n_test = len(X_test)
    max_modified_rows = batch_size or (n_test * n_conditional_samples)
    draws_per_batch = max(1, min(n_conditional_samples, max_modified_rows // max(n_test, 1)))
    seed_sequence = np.random.SeedSequence(random_state)
    feature_seeds = seed_sequence.spawn(len(features))

    rows = []
    details: dict[str, dict] = {}

    for feature, feature_seed in zip(features, feature_seeds):
        feature_type = feature_types[feature]
        rng = np.random.default_rng(feature_seed)
        if feature_type == "continuous":
            conditional_model = _fit_continuous_conditional_model(
                feature,
                X_reference,
                X_test,
                categorical_features,
                min_std=min_std,
                ard_params=ard_params,
                clip_continuous_samples=clip_continuous_samples,
                continuous_clip_bounds=continuous_clip_bounds,
            )
        else:
            conditional_model = _fit_binary_conditional_model(
                feature,
                X_reference,
                X_test,
                categorical_features,
                random_state=int(rng.integers(0, np.iinfo(np.int32).max)),
                binary_conditional_model_params=binary_conditional_model_params,
            )

        delta_sum = np.zeros(n_test, dtype=float)
        conditional_loss_sum = np.zeros(n_test, dtype=float)
        conditional_probability_sum = np.zeros(n_test, dtype=float)
        delta_draws = [] if store_delta_draws else None
        draws_done = 0
        while draws_done < n_conditional_samples:
            draw_count = min(draws_per_batch, n_conditional_samples - draws_done)
            samples = _generate_conditional_samples(conditional_model, feature_type, draw_count, rng)
            modified_frames = []
            for draw_idx in range(draw_count):
                X_modified = X_test.copy(deep=False)
                X_modified = X_modified.copy()
                X_modified[feature] = samples[draw_idx]
                modified_frames.append(X_modified)
            X_modified_batch = pd.concat(modified_frames, axis=0, ignore_index=True)
            p_conditional = _predict_positive_proba(prediction_model, X_modified_batch, probability_eps)
            conditional_loss = _binary_logloss_vector(
                np.tile(y, draw_count),
                p_conditional,
                probability_eps,
            ).reshape(draw_count, n_test)
            conditional_probability = p_conditional.reshape(draw_count, n_test)
            delta = conditional_loss - original_loss[None, :]
            delta_sum += delta.sum(axis=0)
            conditional_loss_sum += conditional_loss.sum(axis=0)
            conditional_probability_sum += conditional_probability.sum(axis=0)
            if store_delta_draws:
                delta_draws.append(delta)
            draws_done += draw_count

        delta_bar = delta_sum / n_conditional_samples
        conditional_loss_mean = conditional_loss_sum / n_conditional_samples
        conditional_probability_mean = conditional_probability_sum / n_conditional_samples
        inference = _inference_from_delta(delta_bar, alpha=alpha, cov_type=cov_type)
        diagnostics_rng = np.random.default_rng(feature_seed.spawn(1)[0])
        diagnostics = _conditional_diagnostics(feature, feature_type, conditional_model, X_test, diagnostics_rng)

        row = {
            "feature": feature,
            "feature_type": feature_type,
            **inference,
            "n_test": n_test,
            "n_conditional_samples": n_conditional_samples,
            "mean_original_logloss": float(np.mean(original_loss)),
            "mean_conditional_logloss": float(np.mean(conditional_loss_mean)),
        }
        rows.append(row)

        if return_details:
            details[feature] = {
                "delta_per_observation": delta_bar,
                "delta_per_draw": np.vstack(delta_draws) if store_delta_draws else None,
                "p_original": p_original,
                "p_conditional_mean": conditional_probability_mean,
                "conditional_model": conditional_model.model,
                "preprocessor": getattr(conditional_model, "preprocessor", None),
                "diagnostics": diagnostics,
                "generation_params": {
                    "feature_type": feature_type,
                    "n_conditional_samples": n_conditional_samples,
                    "min_std": min_std,
                    "clip_continuous_samples": clip_continuous_samples,
                    "clip_bounds": getattr(conditional_model, "clip_bounds", None),
                    "batch_size": batch_size,
                },
            }

    results = pd.DataFrame(rows).sort_values("cpi", ascending=False).reset_index(drop=True)
    results = _apply_multiple_testing(results, multiple_testing, alpha)
    return results, details
