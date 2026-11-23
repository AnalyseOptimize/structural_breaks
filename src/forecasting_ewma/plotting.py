from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_representative_tickers(
    predictions: pd.DataFrame,
    out_dir: Path,
    max_tickers: int = 3,
    max_points: int = 5000,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    tickers = predictions["ticker"].drop_duplicates().iloc[:max_tickers]
    for ticker in tickers:
        ticker_data = predictions.loc[predictions["ticker"].eq(ticker)]
        horizon = int(ticker_data["horizon"].min())
        data = ticker_data.loc[ticker_data["horizon"].eq(horizon)].sort_values("timestamp")
        if data.empty:
            continue
        if len(data) > max_points:
            step = max(1, len(data) // max_points)
            change_rows = data.loc[data["is_change_point"]]
            data = pd.concat([data.iloc[::step], change_rows]).drop_duplicates("row_id").sort_values("timestamp")
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(data["timestamp"], data["target"], label="Target", color="black", linewidth=1.0)
        ax.plot(data["timestamp"], data["forecast_fixed"], label="Fixed EWMA", linewidth=0.9)
        ax.plot(data["timestamp"], data["forecast_fast"], label="Fast EWMA", linewidth=0.9)
        ax.plot(data["timestamp"], data["forecast_break_aware"], label="Break-aware EWMA", linewidth=1.1)
        break_times = data.loc[data["is_change_point"], "timestamp"].drop_duplicates()
        for idx, timestamp in enumerate(break_times):
            ax.axvline(timestamp, color="red", alpha=0.25, linewidth=0.7, label="Change point" if idx == 0 else None)
        ax.set_title(f"{ticker}, h={horizon}")
        ax.set_ylabel("Mean future bipower variation")
        ax.legend(loc="upper left")
        probability_axis = ax.twinx()
        probability_axis.plot(
            data["timestamp"], data["break_probability"], label="Break probability", color="purple", alpha=0.35
        )
        probability_axis.set_ylim(0, 1)
        probability_axis.set_ylabel("OOS break probability")
        fig.tight_layout()
        path = out_dir / f"ewma_{ticker}_h{horizon}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths
