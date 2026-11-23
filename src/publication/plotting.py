"""Only figures appearing in the manuscript; all numerical inputs are computed."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from scipy.stats import t

from .data import REGIMES

COLORS = ("#f0f0f0", "#91bfdb", "#fee08b", "#d73027")


def set_style():
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.labelsize": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 120, "savefig.dpi": 300, "pdf.fonttype": 42})


def save_figure(fig, directory, name):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(directory / f"{name}.{extension}", bbox_inches="tight")
    return fig


def piecewise_mean(values, starts):
    values = np.asarray(values, dtype=float)
    boundaries = np.r_[0, np.asarray(starts, dtype=int), len(values)]
    result = np.empty_like(values)
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        result[left:right] = np.nanmean(values[left:right])
    return result


def detection_example(stock, start, end):
    bv = stock.frame.bv.iloc[1:].to_numpy()
    if not 0 <= start < end <= len(bv):
        raise ValueError("Detection fragment lies outside the BV series")
    fitted = piecewise_mean(bv, stock.change_points)
    fig, ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
    x = np.arange(start, end)
    ax.plot(x, bv[start:end], color=".65", linewidth=.8, label="Bipower variation")
    ax.step(x, fitted[start:end], where="post", color=".1", linewidth=1.5, label="Segment-wise mean")
    for cp in stock.change_points:
        if start < cp < end:
            ax.axvline(cp, color=".5", linestyle="--", linewidth=.6)
    ax.set(xlabel="Trading observation index (BV)", ylabel="Bipower variation")
    ax.legend(frameon=False)
    return fig


def intraday_breaks(stocks):
    import pandas as pd
    data = pd.concat([s.frame[["minute_of_day", "cp", "volume"]] for s in stocks.values()])
    table = data.groupby("minute_of_day").agg(cp_count=("cp", "sum"), mean_volume=("volume", "mean"))
    fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
    ax.bar(table.index, table.cp_count, color=".35", width=1, label="Number of change points")
    ax.set(yscale="log", xlabel="Time of day", ylabel="Number of change points")
    volume_ax = ax.twinx()
    for mask in (table.index < 690, table.index >= 780):
        volume_ax.plot(table.index[mask], table.mean_volume[mask], color="#B24745", linewidth=1.2)
    volume_ax.set_ylabel("Mean volume", color="#B24745")
    ax.axvspan(690, 780, color=".9")
    ax.set_xticks(np.arange(570, 901, 30))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value)//60:02d}:{int(value)%60:02d}"))
    ax.legend(handles=[Patch(color=".35", label="Number of change points"),
                       plt.Line2D([], [], color="#B24745", label="Mean volume")], frameon=False)
    return fig, table


def cluster_counts(selection):
    selected = selection.loc[selection.selected].set_index("ticker")
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    bars = ax.bar(selected.index, selected.k, color=".35")
    ax.bar_label(bars, padding=3)
    ax.set(ylabel="Number of clusters selected by ICL", ylim=(0, selection.k.max()+1))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return fig


def profiles(table):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for column, label, marker, color in (("len_segment", "Segment length", "o", ".15"),
                                        ("log_volume", "log(Volume)", "s", ".45"),
                                        ("mean_log_returns", "Signed return", "^", ".65")):
        ax.plot(REGIMES, table[column], marker=marker, color=color, label=label)
    ax.axhline(.5, color=".4", linestyle=":", label="Zero-return level")
    ax.set(ylabel="Median normalized feature", xlabel="Volatility regime", ylim=(-.03, 1.03))
    ax.legend(frameon=False)
    return fig


def intraday_regimes(table):
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    x = np.arange(len(table))
    for i, regime in enumerate(REGIMES):
        ax.bar(x+(i-1.5)*.19, table[regime], width=.19, label=regime,
               color=str(.85-.2*i), hatch=("", "//", "..", "xx")[i], edgecolor=".2", linewidth=.5)
    ax.set_xticks(x, [str(v).replace("–", "–\n") for v in table.index])
    ax.set(ylabel="Median share of segment starts (%)", xlabel="Trading interval")
    ax.legend(frameon=False, ncol=2)
    return fig


def intersections(panel):
    fig, ax = plt.subplots(figsize=(12, 4.8), layout="constrained")
    cmap = ListedColormap(COLORS)
    im = ax.imshow(panel.to_numpy().T, aspect="auto", interpolation="nearest", cmap=cmap,
                   norm=BoundaryNorm(np.arange(-.5, 4.5), 4), rasterized=True)
    ax.set_yticks(np.arange(len(panel.columns)), panel.columns)
    ticks = np.linspace(0, len(panel)-1, 7).astype(int)
    ax.set_xticks(ticks, panel.index[ticks].strftime("%Y-%m-%d"), rotation=25, ha="right")
    ax.set(xlabel="Common observed trading timestamps", ylabel="Ticker")
    colorbar = fig.colorbar(im, ax=ax, ticks=range(4), fraction=.025, pad=.02)
    colorbar.ax.set_yticklabels(REGIMES)
    return fig


def walk_forward(n_blocks, embargo):
    """Diagram of PurgedCV: n_blocks blocks yield n_blocks-1 test windows."""
    fig, ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
    for fold in range(1, n_blocks):
        y = n_blocks-fold
        ax.broken_barh([(0, fold)], (y-.3, .6), facecolor=".8", edgecolor=".2")
        ax.broken_barh([(fold, embargo)], (y-.3, .6), facecolor="white", edgecolor=".2", hatch="////")
        ax.broken_barh([(fold+embargo, 1-embargo)], (y-.3, .6), facecolor=".35", edgecolor=".2")
    ax.set_yticks(range(1, n_blocks), [f"Split {i}" for i in range(n_blocks-1, 0, -1)])
    ax.set_xlim(0, n_blocks)
    ax.set_xticks([])
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.legend(handles=[Patch(facecolor=".8", label="Training window"),
                       Patch(facecolor="white", hatch="////", label="Embargo (schematic width)"),
                       Patch(facecolor=".35", label="Test window")], frameon=False, ncol=3,
              loc="lower center", bbox_to_anchor=(.5, 1.03))
    return fig


def prediction_example(frame, start, end):
    if not 0 <= start < end <= len(frame):
        raise ValueError("Prediction fragment lies outside the saved OOF rows")
    starts = np.flatnonzero(frame.cp.to_numpy())
    fitted = piecewise_mean(frame.bv, starts)
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True, layout="constrained")
    x = np.arange(start, end)
    axes[0].plot(x, frame.bv.iloc[start:end], color=".6", linewidth=.8, label="BV")
    axes[0].step(x, fitted[start:end], where="post", color=".1", label="Mean within saved CP boundaries")
    axes[1].plot(x, frame.predicted_proba.iloc[start:end], color=".2", linewidth=1)
    for cp in starts[(starts >= start) & (starts < end)]:
        for ax in axes:
            ax.axvline(cp, color=".5", linewidth=.6, linestyle="--")
    axes[0].set_ylabel("Bipower variation")
    axes[1].set(ylabel="Predicted probability", xlabel="Saved OOF row index", ylim=(-.02, 1.02))
    axes[0].legend(frameon=False)
    return fig


def cpi_lags(summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    data = summary.set_index("feature")
    for ax, feature, title in zip(axes, ("bv", "range"), ("Bipower variation", "Range (high minus low)")):
        part = data.loc[[f"{feature}_lag{i}" for i in range(1, 6)]]
        # Welch-Satterthwaite df from the fold summaries, not an invented sample size.
        half = t.ppf(.975, part.df_satterthwaite) * part.se_weighted
        x = np.arange(1, 6)
        ax.plot(x, part.cpi_mean, marker="o", color=".15", label="Mean CPI")
        ax.fill_between(x, part.cpi_mean-half, part.cpi_mean+half, color=".8", alpha=.6, label="Approximate 95% CI")
        ax.axhline(0, color=".4", linestyle="--", linewidth=.6)
        ax.set(xticks=x, xlabel="Lag", ylabel="Conditional Predictive Impact", title=title)
        ax.legend(frameon=False)
    return fig


def dependency_graph():
    """Figure 11 schematic; dashed edges are hypotheses, not fitted significance."""
    positions = {"hour_lag": (0, 3), "hour": (2, 3), "vol_lag": (0, 1.7), "vol": (2, 1.7),
                 "bv_lag": (4, 3.2), "bv": (4, 2.2), "r_lag": (4, -.2), "r": (4, .8),
                 "history": (6, -.2), "y": (6, 1.7)}
    labels = {"hour_lag": r"Hour$_{t-1}$", "hour": r"Hour$_t$", "vol_lag": r"Volume$_{t-1}$",
              "vol": r"Volume$_t$", "bv_lag": r"Volatility$_{t-1}$", "bv": r"Volatility$_t$",
              "r_lag": r"Return$_{t-1}$", "r": r"Return$_t$", "history": r"$Y_{<t}$", "y": r"$Y_t$"}
    edges = [("hour_lag", "vol_lag"), ("hour", "vol"), ("vol_lag", "vol"), ("bv_lag", "bv"),
             ("vol", "bv"), ("vol", "r"), ("r_lag", "r"), ("bv", "y"), ("r", "y"), ("history", "y")]
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    boxes = {}
    for node, (x, y) in positions.items():
        boxes[node] = ax.text(x, y, labels[node], ha="center", va="center", color="white" if node == "y" else ".1",
                              bbox=dict(boxstyle="round,pad=.55", facecolor=".2" if node == "y" else ".95", edgecolor=".5"))
    for source, target in edges:
        ax.add_patch(FancyArrowPatch(positions[source], positions[target], arrowstyle="->", mutation_scale=12,
                                    patchA=boxes[source].get_bbox_patch(), patchB=boxes[target].get_bbox_patch(),
                                    shrinkA=14, shrinkB=14, color=".35", connectionstyle="arc3,rad=0.05",
                                    linestyle="--" if source == "vol" and target in ("bv", "r") else "-"))
    ax.set(xlim=(-1, 7), ylim=(-.9, 3.9))
    ax.axis("off")
    return fig
