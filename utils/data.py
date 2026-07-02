from torch.utils.data import Dataset, Subset
from utils.features import make_features, micro_features
import torch
import numpy as np


class Data(Dataset):
    def __init__(self, df, lags, target_name, h):
        super().__init__()

        if isinstance(lags, int):
            lags = range(1, lags + 1)

        self.lags = list(lags)
        self.max_lag = max(self.lags)
        data, feature_names = make_features(df, self.lags)
        self.data = data.iloc[self.max_lag:, :].reset_index(drop=True)
        self.feature_names = feature_names
        self.lagges_features = [s for s in self.data.columns if "lag" in s]
        self.available_features = [
                                "prev_day_close",
                                "price_upper_limit",
                                "price_lower_limit", 
                                "hour", 
                                "minute"
                                ]
        self.available_features += self.lagges_features
        self.target_name = target_name
        self.h = h

    def __getitem__(self, idx):

        X = self.data.iloc[idx][self.available_features]
        y = self.data.iloc[idx+self.h][self.target_name]

        return X, y

    def __len__(self):
        return len(self.data) - self.h


class NeuralData(Dataset):
    def __init__(self, df, lags, target_name, h, device):
        super().__init__()

        self.data = Data(df, lags, target_name, h)
        self.device = device

    def __getitem__(self, idx):
        X,y = self.data[idx]

        return (
            torch.tensor(X.values, dtype = torch.float32).to(self.device), 
            torch.tensor(y, dtype = torch.float32).to(self.device), 
        )

    def __len__(self):
        return len(self.data)


class TimeSeriesDataset(Dataset):
    def __init__(self, df, seq_len, target_name, h):
        super().__init__()

        self.seq_len = seq_len
        self.target_name = target_name
        self.h = h
        self.embargo_size = self.seq_len + self.h

        data = micro_features(df.copy())
        feature_names = [
            "range",
            "close_location",
            "close__minus_open",
            "high_minus_close",
            "close_minus_low",
            "log_volume",
            "amihud",
            "prev_day_close",
            "price_upper_limit",
            "price_lower_limit",
            "distance_up",
            "distance_low",
            "rv",
            "bv",
            "log_returns",
            "abs_log_returns",
        ]

        self.available_features = [
                                "prev_day_close",
                                "price_upper_limit",
                                "price_lower_limit",
                                "hour",
                                "minute"
                                ]
        self.available_features += feature_names
        self.available_features = list(dict.fromkeys(self.available_features))

        columns = self.available_features + [self.target_name]
        self.data = (
            data
            .replace([np.inf, -np.inf], np.nan)
            .dropna(subset=columns)
            .reset_index(drop=True)
        )

    def __getitem__(self, idx):
        X = self.data.iloc[idx:idx+self.seq_len][self.available_features]
        y = self.data.iloc[idx+self.seq_len+self.h-1][self.target_name]

        return (
            torch.tensor(X.values, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.data) - self.seq_len - self.h + 1

    def targets(self, idx):
        idx = list(idx)
        return self.data.iloc[[i+self.seq_len+self.h-1 for i in idx]][self.target_name].to_numpy(dtype=float)

    def naive_targets(self, idx):
        idx = list(idx)
        return self.data.iloc[[i+self.seq_len-1 for i in idx]][self.target_name].to_numpy(dtype=float)


class PurgedCV:
    def __init__(self, 
                k_folds, 
                lags, 
                data):
        if isinstance(lags, int):
            lags = range(1, lags + 1) if lags > 0 else []

        self.k_folds = k_folds
        self.lags = list(lags)
        self.max_lag = max(self.lags) if self.lags else 0
        self.data = data

    def __iter__(self):
        embargo_size = getattr(self.data, "embargo_size", max(self.data.h, self.max_lag))
        fold_size = len(self.data) // self.k_folds

        for k in range(self.k_folds-1):
            end_test = min((k+2)* fold_size, len(self.data))
            train = Subset(self.data, range(0, (k+1) * fold_size))

            test = Subset(self.data, range((k+1) * fold_size + embargo_size, end_test))

            yield train, test
