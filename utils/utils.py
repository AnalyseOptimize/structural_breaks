from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd
import datetime


class ThresholdTuner:
    def __init__(self, n_thresholds: int = 1001):
        if n_thresholds < 2:
            raise ValueError("n_thresholds must be at least 2")

        self.n_thresholds = n_thresholds
        self.threshold_ = None
        self.best_score_ = None

    def fit(self, y_true, y_score):
        from sklearn.metrics import f1_score

        y_true = np.asarray(y_true, dtype=int)
        y_score = np.asarray(y_score, dtype=float)

        if y_true.ndim != 1 or y_score.ndim != 1:
            raise ValueError("y_true and y_score must be one-dimensional")
        if y_true.size != y_score.size:
            raise ValueError("y_true and y_score must have the same length")
        if y_true.size == 0:
            raise ValueError("y_true and y_score must be non-empty")
        if not np.all(np.isfinite(y_score)):
            raise ValueError("y_score must contain only finite values")

        best_threshold = 1.0
        best_score = -np.inf

        for threshold in np.linspace(1.0, 0.0, self.n_thresholds):
            y_pred = (y_score >= threshold).astype(int)
            score = f1_score(y_true, y_pred, zero_division=0)
            if score > best_score:
                best_score = float(score)
                best_threshold = float(threshold)

        self.threshold_ = best_threshold
        self.best_score_ = best_score
        return self

    def predict(self, y_score):
        if self.threshold_ is None:
            raise ValueError("ThresholdTuner must be fitted before predict")

        y_score = np.asarray(y_score, dtype=float)
        if not np.all(np.isfinite(y_score)):
            raise ValueError("y_score must contain only finite values")

        return (y_score >= self.threshold_).astype(int)

    def fit_predict(self, y_true, y_score):
        return self.fit(y_true, y_score).predict(y_score)


def load_data() -> List[pd.DataFrame]:
    # read all data frames from data/ and return List[pd.DataFrame]
    data_dir = Path(__file__).resolve().parents[1] / "data"
    dataframes = []

    for csv_path in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"])
            df = df.sort_values("time").reset_index(drop=True)
        dataframes.append(df)

    return dataframes

def calculate_returns(df):

    LUNCH_START = datetime.time(11,30)
    LUNCH_END = datetime.time(13,00)
    OPEN = datetime.time(9,30)
    CLOSE = datetime.time(15,00)

    times = df["time"].dt.time

    is_valid_times = (
        (times >= OPEN) & 
        (times <= CLOSE) & 
        ~((times >= LUNCH_START) & (times < LUNCH_END))
    )

    is_valid_volume = df["volume"].gt(0)
    
    # additional feature
    df["nonzero_volume"] = 1
    df.loc[is_valid_volume, "nonzero_volume"] = 0  

    valid_rows = is_valid_times & is_valid_volume

    result = df.loc[valid_rows].copy()

    result.sort_values(
        by = "time", 
        inplace = True, 
        ignore_index = True, 
    )

    trading_days = result["time"].dt.date

    result["log_returns"] = (
        np.log(result["close"])
        .groupby(trading_days, sort=False)
        .diff() 
    )

    # first bar

    first_row_of_day = ~trading_days.duplicated()
    result.loc[first_row_of_day, "log_returns"] = np.log(
        result.loc[first_row_of_day, "close"] / result.loc[first_row_of_day, "open"]
    )


    return result



def plot_cp(
    signal,
    change_points: Iterable[int],
    fig=None,
    title: Optional[str] = None,
    signal_label: str = "Signal",
    segmented_label: str = "Piecewise-constant signal",
    y_size: Optional[float] = None,
) -> object:
    """Plot a signal and its segment-wise mean values.

    ``change_points`` are 0-based split indices: a point ``c`` starts a new
    segment at ``signal[c]``.
    """
    import plotly.graph_objects as go

    if isinstance(signal, pd.Series):
        index = signal.index
        values = signal.to_numpy(dtype=float)
    else:
        values = np.asarray(signal, dtype=float)
        index = np.arange(values.size)

    if values.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    if values.size == 0:
        raise ValueError("signal must contain at least one observation")
    if not np.all(np.isfinite(values)):
        raise ValueError("signal must contain only finite values")
    if y_size is not None and y_size <= 0:
        raise ValueError("y_size must be positive")

    cps = sorted(set(int(cp) for cp in change_points if 0 < int(cp) < values.size))
    boundaries = [0, *cps, values.size]
    segmented_signal = np.empty_like(values, dtype=float)

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        segmented_signal[start:end] = values[start:end].mean()

    if fig is None:
        fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=index,
            y=values,
            mode="lines",
            name=signal_label,
            line={"width": 1},
            opacity=0.45,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=index,
            y=segmented_signal,
            mode="lines",
            name=segmented_label,
            line={"width": 2, "shape": "hv"},
        )
    )

    for cp in cps:
        fig.add_vline(
            x=index[cp],
            line_width=1,
            line_dash="dash",
            line_color="rgba(0, 0, 0, 0.35)",
        )

    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Signal",
        hovermode="x unified",
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    fig.update_xaxes(rangeslider_visible=True)
    if y_size is not None:
        fig.update_yaxes(range=[0, y_size])

    return fig


plot_bv_with_segments = plot_cp
plot_rv_with_segments = plot_cp
