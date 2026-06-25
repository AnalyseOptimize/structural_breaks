from typing import List

import pandas as pd
import statsmodels.api as sm


class HARRV:
    def __init__(self, y, use_lags: List[int]):
        self.y = pd.Series(y).dropna()
        self.rv = self.y**2
        self.lags = use_lags
        self.model = None
        self.train_data = None

    def fit(self):
        # Use standard OLS from statsmodels.
        if not self.lags:
            raise ValueError("use_lags must contain at least one positive integer")

        x = pd.DataFrame(index=self.rv.index)
        for lag in self.lags:
            if lag < 1:
                raise ValueError("all lags must be positive integers")
            x[f"rv_lag_{lag}"] = self.rv.shift(1).rolling(window=lag).mean()

        train_data = pd.concat([self.rv.rename("rv"), x], axis=1).dropna()
        if train_data.empty:
            raise ValueError("not enough observations to fit HARRV with selected lags")

        y = train_data["rv"]
        x = sm.add_constant(train_data.drop(columns="rv"), has_constant="add")
        self.model = sm.OLS(y, x).fit()
        self.train_data = train_data
        return self

    def summary(self):
        if self.model is None:
            raise ValueError("fit the model before calling summary")
        print(self.model.summary())
