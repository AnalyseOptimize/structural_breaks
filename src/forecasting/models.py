from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import DIRECTION_CLASSES, DIRECTION_MU_COLUMNS, DIRECTION_PROB_COLUMNS


def finite_feature_mask(frame: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    values = frame[feature_names].to_numpy(dtype=float)
    return np.isfinite(values).all(axis=1)


def normalize_probabilities(probabilities: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=float)
    probs = np.where(np.isfinite(probs), probs, 0.0)
    probs = np.clip(probs, 0.0, None)
    row_sum = probs.sum(axis=1, keepdims=True)
    zero_rows = row_sum[:, 0] <= eps
    if np.any(zero_rows):
        probs[zero_rows, :] = 0.0
        probs[zero_rows, DIRECTION_CLASSES.index(0)] = 1.0
        row_sum = probs.sum(axis=1, keepdims=True)
    return probs / row_sum


def assert_probability_rows(probabilities: np.ndarray, atol: float = 1e-8) -> None:
    probs = np.asarray(probabilities, dtype=float)
    if probs.ndim != 2 or probs.shape[1] != len(DIRECTION_CLASSES):
        raise AssertionError(f"Expected probability matrix with {len(DIRECTION_CLASSES)} columns")
    if not np.all(np.isfinite(probs)):
        raise AssertionError("Probability matrix contains non-finite values")
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=atol)


def probabilities_to_frame(probabilities: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            DIRECTION_PROB_COLUMNS[klass]: probabilities[:, idx]
            for idx, klass in enumerate(DIRECTION_CLASSES)
        }
    )


def _class_weight_dict(y: np.ndarray) -> dict[int, float]:
    y = np.asarray(y, dtype=int)
    classes, counts = np.unique(y, return_counts=True)
    n = y.size
    k = classes.size
    return {int(cls): float(n / (k * count)) for cls, count in zip(classes, counts)}


def _align_columns(classes: np.ndarray, values: np.ndarray, fill: float = 0.0) -> np.ndarray:
    aligned = np.full((values.shape[0], len(DIRECTION_CLASSES)), fill, dtype=float)
    for col, cls in enumerate(classes.astype(int)):
        if int(cls) in DIRECTION_CLASSES:
            aligned[:, DIRECTION_CLASSES.index(int(cls))] = values[:, col]
    return aligned


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - np.nanmax(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)


@dataclass
class ConstantDirectionModel:
    probabilities_: np.ndarray | None = None

    def fit(self, y: np.ndarray) -> "ConstantDirectionModel":
        y = np.asarray(y, dtype=int)
        counts = np.array([(y == klass).sum() for klass in DIRECTION_CLASSES], dtype=float)
        if counts.sum() == 0:
            counts[DIRECTION_CLASSES.index(0)] = 1.0
        self.probabilities_ = counts / counts.sum()
        return self

    def predict_proba(self, n_rows: int) -> np.ndarray:
        if self.probabilities_ is None:
            raise ValueError("ConstantDirectionModel must be fitted before predict_proba")
        return np.repeat(self.probabilities_[None, :], n_rows, axis=0)


@dataclass
class SeasonalDirectionModel:
    table_: dict[int, np.ndarray] | None = None
    fallback_: ConstantDirectionModel | None = None

    def fit(self, minute_of_day: np.ndarray, y: np.ndarray) -> "SeasonalDirectionModel":
        y = np.asarray(y, dtype=int)
        minute_of_day = np.asarray(minute_of_day, dtype=int)
        fallback = ConstantDirectionModel().fit(y)
        table = {}
        for minute in np.unique(minute_of_day):
            mask = minute_of_day == minute
            table[int(minute)] = ConstantDirectionModel().fit(y[mask]).probabilities_
        self.table_ = table
        self.fallback_ = fallback
        return self

    def predict_proba(self, minute_of_day: np.ndarray) -> np.ndarray:
        if self.table_ is None or self.fallback_ is None or self.fallback_.probabilities_ is None:
            raise ValueError("SeasonalDirectionModel must be fitted before predict_proba")
        rows = []
        for minute in np.asarray(minute_of_day, dtype=int):
            rows.append(self.table_.get(int(minute), self.fallback_.probabilities_))
        return normalize_probabilities(np.asarray(rows, dtype=float))


class CatBoostDirectionClassifier:
    def __init__(
        self,
        *,
        iterations: int,
        learning_rate: float,
        depth: int,
        l2_leaf_reg: float,
        random_seed: int,
        calibration_fraction: float = 0.0,
    ):
        self.params = {
            "iterations": iterations,
            "learning_rate": learning_rate,
            "depth": depth,
            "l2_leaf_reg": l2_leaf_reg,
        }
        self.random_seed = random_seed
        self.calibration_fraction = calibration_fraction
        self.model_ = None
        self.constant_: ConstantDirectionModel | None = None
        self.temperature_: float | None = None

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> "CatBoostDirectionClassifier":
        y = np.asarray(y, dtype=int)
        if y.size == 0:
            raise ValueError("Cannot fit classifier on an empty sample")
        if np.unique(y).size < 2:
            self.constant_ = ConstantDirectionModel().fit(y)
            return self

        from catboost import CatBoostClassifier, Pool

        fit_x = x
        fit_y = y
        cal_x = None
        cal_y = None
        if 0.0 < self.calibration_fraction < 0.5 and len(y) >= 100:
            cal_size = max(20, int(round(len(y) * self.calibration_fraction)))
            split = len(y) - cal_size
            if split > 0 and np.unique(y[:split]).size >= 2 and np.unique(y[split:]).size >= 2:
                fit_x = x.iloc[:split]
                fit_y = y[:split]
                cal_x = x.iloc[split:]
                cal_y = y[split:]

        model = CatBoostClassifier(
            **self.params,
            loss_function="MultiClass",
            class_weights=_class_weight_dict(fit_y),
            random_seed=self.random_seed,
            allow_writing_files=False,
            verbose=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(Pool(fit_x, fit_y, feature_names=list(fit_x.columns)))
        self.model_ = model

        if cal_x is not None and cal_y is not None:
            self.temperature_ = self._fit_temperature(cal_x, cal_y)
        return self

    def _fit_temperature(self, x: pd.DataFrame, y: np.ndarray) -> float:
        logits = self._raw_logits(x)
        y_idx = np.array([DIRECTION_CLASSES.index(int(label)) for label in y], dtype=int)
        best_temperature = 1.0
        best_loss = np.inf
        for temperature in np.geomspace(0.3, 3.0, 31):
            probs = normalize_probabilities(_softmax(logits / temperature))
            loss = -np.log(np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-15, 1.0)).mean()
            if loss < best_loss:
                best_loss = float(loss)
                best_temperature = float(temperature)
        return best_temperature

    def _raw_logits(self, x: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise ValueError("Classifier must be fitted before raw logits are requested")
        raw = self.model_.predict(x, prediction_type="RawFormulaVal")
        raw = np.asarray(raw, dtype=float)
        if raw.ndim == 1:
            raw = raw[:, None]
        classes = np.asarray(getattr(self.model_, "classes_", DIRECTION_CLASSES), dtype=int)
        return _align_columns(classes, raw, fill=-1e9)

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        if self.constant_ is not None:
            return self.constant_.predict_proba(len(x))
        if self.model_ is None:
            raise ValueError("Classifier must be fitted before predict_proba")
        if self.temperature_ is not None:
            return normalize_probabilities(_softmax(self._raw_logits(x) / self.temperature_))
        probs = np.asarray(self.model_.predict_proba(x), dtype=float)
        classes = np.asarray(getattr(self.model_, "classes_", DIRECTION_CLASSES), dtype=int)
        return normalize_probabilities(_align_columns(classes, probs, fill=0.0))

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        model_path = path.with_suffix(".joblib")
        joblib.dump(self, model_path)
        return model_path


class ConditionalVolatilityRegressor:
    def __init__(
        self,
        *,
        iterations: int,
        learning_rate: float,
        depth: int,
        l2_leaf_reg: float,
        random_seed: int,
        epsilon: float,
    ):
        self.params = {
            "iterations": iterations,
            "learning_rate": learning_rate,
            "depth": depth,
            "l2_leaf_reg": l2_leaf_reg,
        }
        self.random_seed = random_seed
        self.epsilon = epsilon
        self.model_ = None
        self.constant_log_: float | None = None
        self.smearing_: float = 1.0

    @staticmethod
    def _scenario_name(z: int) -> str:
        return {-1: "downward_break", 0: "no_qualifying_break", 1: "upward_break"}[int(z)]

    def _with_scenario(self, x: pd.DataFrame, z: np.ndarray | int) -> pd.DataFrame:
        result = x.copy()
        if np.isscalar(z):
            result["scenario_z"] = self._scenario_name(int(z))
        else:
            result["scenario_z"] = [self._scenario_name(int(value)) for value in np.asarray(z, dtype=int)]
        return result

    def fit(self, x: pd.DataFrame, z: np.ndarray, v: np.ndarray) -> "ConditionalVolatilityRegressor":
        y = np.log(np.maximum(np.asarray(v, dtype=float), self.epsilon))
        train = self._with_scenario(x, z)
        if len(train) == 0:
            raise ValueError("Cannot fit regressor on an empty sample")
        if len(train) < 10:
            self.constant_log_ = float(np.mean(y))
            residuals = y - self.constant_log_
            self.smearing_ = float(np.mean(np.exp(residuals)))
            return self

        from catboost import CatBoostRegressor, Pool

        model = CatBoostRegressor(
            **self.params,
            loss_function="RMSE",
            random_seed=self.random_seed,
            allow_writing_files=False,
            verbose=False,
        )
        pool = Pool(train, y, cat_features=["scenario_z"], feature_names=list(train.columns))
        model.fit(pool)
        self.model_ = model
        pred_log = np.asarray(model.predict(pool), dtype=float)
        self.smearing_ = float(np.mean(np.exp(y - pred_log)))
        if not np.isfinite(self.smearing_) or self.smearing_ <= 0:
            self.smearing_ = 1.0
        return self

    def predict_scenario(self, x: pd.DataFrame, z: int) -> np.ndarray:
        if self.constant_log_ is not None:
            pred_log = np.full(len(x), self.constant_log_, dtype=float)
        elif self.model_ is not None:
            pred_log = np.asarray(self.model_.predict(self._with_scenario(x, z)), dtype=float)
        else:
            raise ValueError("Regressor must be fitted before predict")
        return np.maximum(np.exp(pred_log) * self.smearing_, self.epsilon)

    def predict_all(self, x: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                DIRECTION_MU_COLUMNS[klass]: self.predict_scenario(x, klass)
                for klass in DIRECTION_CLASSES
            }
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        model_path = path.with_suffix(".joblib")
        joblib.dump(self, model_path)
        return model_path


class DirectVolatilityRegressor:
    def __init__(
        self,
        *,
        iterations: int,
        learning_rate: float,
        depth: int,
        l2_leaf_reg: float,
        random_seed: int,
        epsilon: float,
    ):
        self.params = {
            "iterations": iterations,
            "learning_rate": learning_rate,
            "depth": depth,
            "l2_leaf_reg": l2_leaf_reg,
        }
        self.random_seed = random_seed
        self.epsilon = epsilon
        self.model_ = None
        self.constant_log_: float | None = None
        self.smearing_: float = 1.0

    def fit(self, x: pd.DataFrame, v: np.ndarray) -> "DirectVolatilityRegressor":
        y = np.log(np.maximum(np.asarray(v, dtype=float), self.epsilon))
        if len(x) == 0:
            raise ValueError("Cannot fit direct regressor on an empty sample")
        if len(x) < 10:
            self.constant_log_ = float(np.mean(y))
            self.smearing_ = float(np.mean(np.exp(y - self.constant_log_)))
            return self

        from catboost import CatBoostRegressor, Pool

        model = CatBoostRegressor(
            **self.params,
            loss_function="RMSE",
            random_seed=self.random_seed,
            allow_writing_files=False,
            verbose=False,
        )
        pool = Pool(x, y, feature_names=list(x.columns))
        model.fit(pool)
        self.model_ = model
        pred_log = np.asarray(model.predict(pool), dtype=float)
        self.smearing_ = float(np.mean(np.exp(y - pred_log)))
        if not np.isfinite(self.smearing_) or self.smearing_ <= 0:
            self.smearing_ = 1.0
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        if self.constant_log_ is not None:
            pred_log = np.full(len(x), self.constant_log_, dtype=float)
        elif self.model_ is not None:
            pred_log = np.asarray(self.model_.predict(x), dtype=float)
        else:
            raise ValueError("Direct regressor must be fitted before predict")
        return np.maximum(np.exp(pred_log) * self.smearing_, self.epsilon)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        model_path = path.with_suffix(".joblib")
        joblib.dump(self, model_path)
        return model_path


def mixture_forecast(probabilities: np.ndarray, mu_frame: pd.DataFrame) -> np.ndarray:
    mu = mu_frame[[DIRECTION_MU_COLUMNS[klass] for klass in DIRECTION_CLASSES]].to_numpy(dtype=float)
    probs = normalize_probabilities(probabilities)
    return np.sum(probs * mu, axis=1)


def oracle_probabilities(z_true: np.ndarray) -> np.ndarray:
    z_true = np.asarray(z_true, dtype=int)
    probs = np.zeros((z_true.size, len(DIRECTION_CLASSES)), dtype=float)
    for idx, klass in enumerate(DIRECTION_CLASSES):
        probs[:, idx] = z_true == klass
    return probs


def assert_positive_finite(values: np.ndarray, name: str) -> None:
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise AssertionError(f"{name} contains non-finite values")
    if not np.all(arr > 0):
        raise AssertionError(f"{name} contains non-positive values")
