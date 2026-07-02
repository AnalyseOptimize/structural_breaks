import pandas as pd
import numpy as np


def add_price_limits(df, limit_pct=0.10):
    times = pd.to_datetime(df["time"])
    trading_day = times.dt.normalize()

    if times.is_monotonic_increasing:
        daily_close = df.groupby(trading_day, sort=True)["close"].last()
    else:
        order = np.argsort(times.to_numpy(), kind="mergesort")
        daily_close = df.iloc[order].groupby(trading_day.iloc[order], sort=True)["close"].last()

    df["prev_day_close"] = trading_day.map(daily_close.shift(1)).to_numpy(dtype=float)
    df["price_upper_limit"] = df["prev_day_close"] * (1.0 + limit_pct)
    df["price_lower_limit"] = df["prev_day_close"] * (1.0 - limit_pct)

    return df


def micro_features(df, limit_pct=0.10):
    df["range"] = df["high"] / df["low"]
    df["close_location"] = (2*df["close"] - df["high"] - df["low"]) / (df["high"] - df["low"])
    df["close__minus_open"] = df["close"] - df["open"]
    df["high_minus_close"] = df["high"] - df["close"]
    df["close_minus_low"] = df["close"] - df["low"]
    df["log_volume"] = np.log1p(df["volume"])
    df["amihud"] = df["log_returns"].abs() / (df["close"] * df["volume"])

    df = add_price_limits(df, limit_pct=limit_pct)
    df["distance_up"] = (df["price_upper_limit"] - df["close"]) / df["close"]
    df["distance_low"] = (df["close"] - df["price_lower_limit"]) / df["close"]
    
    df["rv"] = df["log_returns"] ** 2
    df["bv"] = (df["log_returns"] * df["log_returns"].shift(1)).abs()
    df["abs_log_returns"] = df["log_returns"].abs()

    df["hour"] = df["time"].dt.hour
    df["minute"] = df["time"].dt.minute
    return df

    

def rolling_features(df, lags, features_set):

    lagged_features = []

    for l in lags:
        feature_names = [s + f"_lag{l}" for s in features_set]
        lagged = df[features_set].shift(l)
        lagged.columns = feature_names
        lagged_features.append(lagged)

    return pd.concat([df] + lagged_features, axis=1)
    

def make_features(df, lags = 10):
    df = df.copy()
    df=micro_features(df)
    features_set = [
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
        "abs_log_returns"
    ]
    df = rolling_features(df, lags, features_set)

    return df, features_set
