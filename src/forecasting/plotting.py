from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_actual_vs_forecasts(predictions: pd.DataFrame, out_dir: Path, max_points: int = 1200) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    if predictions.empty:
        return saved

    for (ticker, horizon), group in predictions.groupby(["ticker", "h"], sort=True):
        data = group.sort_values("timestamp").head(max_points)
        if data.empty:
            continue
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(data["timestamp"], data["actual_v"], label="Actual V", linewidth=1.2, color="black", alpha=0.8)
        ax.plot(data["timestamp"], data["forecast_predictive_raw"], label="PredictiveRaw", linewidth=1.0, color="#1f77b4")
        ax.plot(data["timestamp"], data["forecast_predictive_qlike"], label="PredictiveQLIKE", linewidth=1.0, color="#9467bd")
        ax.plot(data["timestamp"], data["forecast_constant"], label="Constant", linewidth=0.9, color="#7f7f7f", alpha=0.8)
        ax.plot(data["timestamp"], data["forecast_no_qualifying_break"], label="NoQualifyingBreak", linewidth=0.9, color="#2ca02c")
        ax.plot(data["timestamp"], data["forecast_direct"], label="Direct", linewidth=0.9, color="#d62728", alpha=0.85)
        ax.set_title(f"{ticker}, h={horizon}: realized and forecast volatility")
        ax.set_xlabel("Time")
        ax.set_ylabel("Future mean BV")
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
        ax.legend(frameon=False, ncol=3)
        fig.autofmt_xdate()
        fig.tight_layout()
        png_path = out_dir / f"actual_vs_forecast_{ticker}_h{horizon}.png"
        pdf_path = out_dir / f"actual_vs_forecast_{ticker}_h{horizon}.pdf"
        fig.savefig(png_path, dpi=160, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)
        saved.extend([png_path, pdf_path])
    return saved


def plot_threshold_curves(curves: pd.DataFrame, out_dir: Path, max_panels: int = 12) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    if curves.empty:
        return saved

    grouped = list(curves.groupby(["ticker", "h", "fold"], sort=True))
    for (ticker, horizon, fold), group in grouped[:max_panels]:
        data = group.sort_values("threshold")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(data["threshold"], data["validation_qlike"], color="#1f77b4", linewidth=1.4)
        best = data.loc[data["validation_qlike"].eq(data["validation_qlike"].min())].tail(1)
        if not best.empty:
            ax.axvline(float(best["threshold"].iloc[0]), color="#d62728", linestyle="--", linewidth=1.0)
        ax.set_title(f"{ticker}, h={horizon}, fold={fold}: validation QLIKE")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Validation QLIKE")
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35)
        fig.tight_layout()
        png_path = out_dir / f"threshold_curve_{ticker}_h{horizon}_fold{int(fold):04d}.png"
        pdf_path = out_dir / f"threshold_curve_{ticker}_h{horizon}_fold{int(fold):04d}.pdf"
        fig.savefig(png_path, dpi=160, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)
        saved.extend([png_path, pdf_path])
    return saved
