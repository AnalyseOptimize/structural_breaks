from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class Fold:
    fold_id: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    embargo: int


class ExpandingWindowSplit:
    def __init__(self, n_splits: int, max_lag: int, horizon: int):
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        self.n_splits = int(n_splits)
        self.max_lag = int(max_lag)
        self.horizon = int(horizon)
        self.embargo = self.max_lag + self.horizon

    def split(self, n_samples: int) -> Iterator[Fold]:
        if n_samples <= 0:
            return
        fold_size = n_samples // self.n_splits
        if fold_size <= 0:
            raise ValueError(f"n_samples={n_samples} is too small for n_splits={self.n_splits}")
        for k in range(self.n_splits - 1):
            train_end = (k + 1) * fold_size
            test_start = train_end + self.embargo
            test_end = min((k + 2) * fold_size, n_samples)
            if test_start >= test_end:
                continue
            yield Fold(
                fold_id=k + 1,
                train_idx=np.arange(0, train_end, dtype=int),
                test_idx=np.arange(test_start, test_end, dtype=int),
                embargo=self.embargo,
            )


def assert_no_information_overlap(train_idx: np.ndarray, test_idx: np.ndarray, max_lag: int, horizon: int) -> None:
    if train_idx.size == 0 or test_idx.size == 0:
        return
    latest_train_information = int(train_idx.max()) + int(horizon)
    earliest_test_information = int(test_idx.min()) - int(max_lag)
    if latest_train_information >= earliest_test_information:
        raise AssertionError(
            "Training and test information windows overlap: "
            f"max_train+h={latest_train_information}, min_test-lag={earliest_test_information}"
        )

