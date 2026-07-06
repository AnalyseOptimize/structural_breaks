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


def micro_features(df, limit_pct=0.10, h=(5, 10)):
    df["range"] = df["high"] - df["low"]
    df["close_location"] = (2*df["close"] - df["high"] - df["low"]) / (df["high"] - df["low"])
    df["close_minus_open"] = df["close"] - df["open"]
    df["high_minus_close"] = df["high"] - df["close"]
    df["close_minus_low"] = df["close"] - df["low"]
    df["log_volume"] = np.log1p(df["volume"])
    df["amihud"] = df["log_returns"].abs() / (df["close"] * df["volume"])
    df["gap"] = df["open"] - df["close"].shift(1)

    df = add_price_limits(df, limit_pct=limit_pct)
    df["distance_up"] = (df["price_upper_limit"] - df["close"]) / df["close"]
    df["distance_low"] = (df["close"] - df["price_lower_limit"]) / df["close"]
    
    df["rv"] = df["log_returns"] ** 2
    df["bv"] = (df["log_returns"] * df["log_returns"].shift(1)).abs()
    df["abs_log_returns"] = df["log_returns"].abs()

    df["hour"] = df["time"].dt.hour
    df["minute"] = df["time"].dt.minute

    # change points
    if "cp" in df.columns:
        for l in h:
            df[f"cp_last_{l}"] = (
                            df["cp"].shift(1)
                            .rolling(l, min_periods=1)
                            .max()
                            .fillna(0)
                            .astype(int)   
                            )

    # historical (expanding) features
    df["historical_bv_max"] = (
        df["bv"].shift(1).expanding(1).max()
    ) 
    df["historical_bv_min"] = (
        df["bv"].shift(1).expanding(1).min()
    )
    df["historical_abs_log_returns_max"] = (
        df["abs_log_returns"].shift(1).expanding(1).max()
    )
    df["historical_abs_log_returns_min"] = (
        df["abs_log_returns"].shift(1).expanding(1).min()
    )
    df["historical_bv_quantile_99"] = (
        df["bv"].shift(1).expanding(1).quantile(q=0.99)
    )
    df["historical_bv_quantile_999"] = (
        df["bv"].shift(1).expanding(1).quantile(q=0.999)
    )

    # breach of historical features
    df["quantile_99_breach"] = df["bv"] > df["historical_bv_quantile_99"]
    df["quantile_999_breach"] = df["bv"] > df["historical_bv_quantile_999"]
    # breach in last 1,5,10 observations
    df["quantile_99_breach_last1"] = df["quantile_99_breach"].shift(1)
    df["quantile_999_breach_last1"] = df["quantile_999_breach"].shift(1)

    df["quantile_99_breach_last5"] = (
        df["quantile_99_breach"].shift(1).rolling(5).max()
    )
    df["quantile_999_breach_last5"] = (
        df["quantile_999_breach"].shift(1).rolling(5).max()
    )

    df["quantile_99_breach_last10"] = (
        df["quantile_99_breach"].shift(1).rolling(10).max()
    )
    df["quantile_999_breach_last10"] = (
        df["quantile_999_breach"].shift(1).rolling(10).max()
    )
    

    # rolling features
    df["low_min_last14"] = (
        df["low"].shift(1).rolling(14).min()
    )
    df["high_max_last14"] = (
        df["high"].shift(1).rolling(14).max()
    )
    df["k_14"] = 100*(df["close"].shift(1) - df["low_min_last14"]) / (df["high_max_last14"] - df["low_min_last14"])
    df["slow_k14"] = df["k_14"].ewm(span=3, adjust=False).mean()

    # ewma
    df["close_ewma12"] = df["close"].shift(1).ewm(span=12, adjust=False).mean()
    df["close_ewma26"] = df["close"].shift(1).ewm(span=26, adjust=False).mean()

    df["std_close"] = df["close"].shift(1).rolling(12).std()

    df["bv_ewma12"] = df["bv"].shift(1).ewm(span=12, adjust=False).mean()
    df["bv_ewma26"] = df["bv"].shift(1).ewm(span=26, adjust=False).mean()
    
    # bollinger bounds
    df["upper_bollinger_bound"] = df["close_ewma12"] + 3 * df["std_close"]
    df["lower_bollinger_bound"] = df["close_ewma12"] - 3 * df["std_close"]

    df["close_bollinger"] = (df["close"].shift(1) - df["lower_bollinger_bound"])/(df["upper_bollinger_bound"] - df["lower_bollinger_bound"])
    df["bollinger_width"] = (df["upper_bollinger_bound"] - df["lower_bollinger_bound"]) / df["close_ewma12"]

    # momentum
    df["mom_2"] = np.log(df["close"].shift(1)) - np.log(df["close"].shift(3))
    df["mom_5"] = np.log(df["close"].shift(1)) - np.log(df["close"].shift(6))
    df["mom_10"] = np.log(df["close"].shift(1)) - np.log(df["close"].shift(11))

    # acceleration
    df["acc_2_5"] = df["mom_2"] / 2 - df["mom_5"] / 5
    df["acc_5_10"] = df["mom_5"] / 5 - df["mom_10"] / 10

    # macd
    df["macd_price"] = df["close_ewma12"] - df["close_ewma26"]
    df["signal_price"] = df["macd_price"].shift(1).ewm(span=9, adjust=False).mean()

    df["macd_bv"] = df["bv_ewma12"] - df["bv_ewma26"]
    df["signal_bv"] = df["macd_bv"].shift(1).ewm(span=9, adjust=False).mean()

    # rsi
    df["g"] = df["log_returns"].apply(lambda x: max(0,x))
    df["d"] = df["log_returns"].apply(lambda x: max(0,-x))

    df["rs_5"] = (
        df["g"].shift(1).ewm(span=5, adjust=False).mean() / 
        df["d"].shift(1).ewm(span=5, adjust=False).mean()
    )

    df["rs_10"] = (
        df["g"].shift(1).ewm(span=10, adjust=False).mean() / 
        df["d"].shift(1).ewm(span=10, adjust=False).mean()
    )

    df["rsi_5"] = 100 - 100 / (1+df["rs_5"])
    df["rsi_10"] = 100 - 100 / (1+df["rs_10"])

    # fraction of zero returns in last 3, 5, 10 obs
    df["zero_returns"] = df["log_returns"] == 0
    df["zero__returns_frac_3"] = df["zero_returns"].shift(1).rolling(3).mean()
    df["zero__returns_frac_5"] = df["zero_returns"].shift(1).rolling(5).mean()
    df["zero__returns_frac_10"] = df["zero_returns"].shift(1).rolling(10).mean()

    # tailcount
    df["bv_std"] = df["bv"].shift(1).rolling(12).std()
    df["rolling_breach_rate3"] = df["bv"].shift(1) > df["bv"].shift(2) + 3*df["bv_std"]
    df["rolling_breach_rate5"] = df["bv"].shift(1) > df["bv"].shift(2) + 5*df["bv_std"] 
 
    df["tailcount3"] = df["rolling_breach_rate3"].rolling(12).mean()
    df["tailcount5"] = df["rolling_breach_rate5"].rolling(12).mean()



    return df

    

def make_lagged_features(df, lags, features_set):

    lagged_features = []

    for l in lags:
        feature_names = [s + f"_lag{l}" for s in features_set]
        lagged = df[features_set].shift(l)
        lagged.columns = feature_names
        lagged_features.append(lagged)

    return pd.concat([df] + lagged_features, axis=1)
    

def make_features(df, lags = 5, cp = None):
    df = df.copy()
    if isinstance(lags, int):
        lags = range(1, lags + 1) if lags > 0 else []
    if cp is not None:
        df["cp"] = 0
        cp = np.array(cp)
        cp = cp[(cp + 1 >= 0) & (cp + 1 < len(df))]
        df.loc[cp+1, "cp"] = 1
    df=micro_features(df)
    features_set = [
        "range",
        "close_location",
        "close_minus_open",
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
        "nonzero_volume",
        "gap"
    ]
    df = make_lagged_features(df, lags, features_set)

    return df, features_set
