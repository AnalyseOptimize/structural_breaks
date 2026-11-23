from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
METRICS_DIR = ROOT / "src" / "prediction" / "out"
TABLES_DIR = ROOT / "report" / "tables"

METRIC_COLUMNS = ["roc_auc", "pr_auc", "f1", "accuracy", "recall", "precision", "fpr"]
LATEX_HEADERS = {
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "f1": "F1",
    "accuracy": "Accuracy",
    "recall": "Recall",
    "precision": "Precision",
    "fpr": "FPR",
}
LOWER_IS_BETTER = {"fpr"}


def ticker_from_filename(filename: str) -> str:
    suffix = "_1min_2022_2024.csv"
    if not filename.endswith(suffix):
        raise ValueError(f"Unexpected data filename: {filename}")
    return filename[: -len(suffix)]


def load_tickers() -> list[str]:
    # Keep the folder enumeration order requested for df_index -> ticker mapping.
    filenames = [
        name
        for name in os.listdir(DATA_DIR)
        if name.endswith("_1min_2022_2024.csv") and (DATA_DIR / name).is_file()
    ]
    if not filenames:
        raise FileNotFoundError(f"No ticker CSV files found in {DATA_DIR}")
    return [ticker_from_filename(name) for name in filenames]


def load_family_metrics(
    *,
    family: str,
    run_id: str,
    tickers: list[str],
) -> pd.DataFrame:
    frames = []
    for df_index, ticker in enumerate(tickers):
        path = METRICS_DIR / f"{family}_train_classification_metrics_df_{df_index}_{run_id}.csv"
        if not path.exists():
            raise FileNotFoundError(path)

        frame = pd.read_csv(path)
        missing_columns = {"model", *METRIC_COLUMNS} - set(frame.columns)
        if missing_columns:
            raise ValueError(f"{path} misses columns: {sorted(missing_columns)}")

        frame = frame[["model", *METRIC_COLUMNS]].copy()
        frame.insert(0, "ticker", ticker)
        frame.insert(0, "df_index", df_index)
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def escape_latex(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def best_mask(group: pd.DataFrame, metric: str) -> pd.Series:
    values = group[metric].astype(float)
    best_value = values.min() if metric in LOWER_IS_BETTER else values.max()
    return pd.Series(np.isclose(values, best_value, rtol=1e-12, atol=1e-12), index=group.index)


def format_metric(value: float, is_best: bool) -> str:
    formatted = f"{value:.4f}"
    if is_best:
        return rf"\textbf{{{formatted}}}"
    return formatted


def make_latex_table(df: pd.DataFrame, *, caption: str, label: str) -> str:
    lines = [
        r"% Requires: \usepackage{booktabs,longtable,multirow}",
        r"% Bold values are ticker-level best metrics; FPR is lower-is-better.",
        r"\begin{longtable}{@{}llrrrrrrr@{}}",
        rf"\caption{{{escape_latex(caption)}}}\label{{{label}}}\\",
        r"\toprule",
        r"\textbf{Ticker} & \textbf{Model} & "
        + " & ".join(rf"\textbf{{{header}}}" for header in LATEX_HEADERS.values())
        + r" \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"\textbf{Ticker} & \textbf{Model} & "
        + " & ".join(rf"\textbf{{{header}}}" for header in LATEX_HEADERS.values())
        + r" \\",
        r"\midrule",
        r"\endhead",
        r"\midrule",
        rf"\multicolumn{{9}}{{r}}{{Продолжение на следующей странице}} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]

    for _, group in df.groupby("ticker", sort=False):
        group = group.reset_index(drop=True)
        best_by_metric = {metric: best_mask(group, metric) for metric in METRIC_COLUMNS}
        row_count = len(group)

        for row_position, row in group.iterrows():
            ticker_cell = rf"\multirow{{{row_count}}}{{*}}{{{escape_latex(row['ticker'])}}}" if row_position == 0 else ""
            metric_cells = [
                format_metric(float(row[metric]), bool(best_by_metric[metric].iloc[row_position]))
                for metric in METRIC_COLUMNS
            ]
            lines.append(
                " & ".join([ticker_cell, escape_latex(row["model"]), *metric_cells]) + r" \\"
            )
        lines.append(r"\midrule")

    if lines[-1] == r"\midrule":
        lines.pop()
    lines.append(r"\end{longtable}")
    lines.append("")
    return "\n".join(lines)


def write_outputs(df: pd.DataFrame, *, family: str, caption: str, label: str) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / f"classification_metrics_{family}.csv"
    tex_path = TABLES_DIR / f"classification_metrics_{family}.tex"

    df.to_csv(csv_path, index=False)
    tex_path.write_text(make_latex_table(df, caption=caption, label=label), encoding="utf-8")
    print(f"saved {csv_path.relative_to(ROOT)}")
    print(f"saved {tex_path.relative_to(ROOT)}")


def main() -> None:
    tickers = load_tickers()
    configs = [
        {
            "family": "catboost",
            "run_id": "0003",
            "caption": "Метрики классификации CatBoost по тикерам",
            "label": "tab:classification-metrics-catboost",
        },
        {
            "family": "logreg",
            "run_id": "0004",
            "caption": "Метрики классификации LogReg по тикерам",
            "label": "tab:classification-metrics-logreg",
        },
    ]

    for config in configs:
        df = load_family_metrics(
            family=config["family"],
            run_id=config["run_id"],
            tickers=tickers,
        )
        write_outputs(
            df,
            family=config["family"],
            caption=config["caption"],
            label=config["label"],
        )


if __name__ == "__main__":
    main()
