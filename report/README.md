# Segment Pattern Report

This folder contains a reproducible exploratory analysis of the segment
clustering outputs from `segment_clustering_0..15.csv` and the last aggregation
cell of `notebooks/cp_eda.ipynb`.

Run:

```bash
.venv/bin/python report/build_segment_report.py
```

Classification metric tables:

```bash
.venv/bin/python report/build_classification_metrics_tables.py
```

Main outputs:

- `segment_patterns_report.pdf` - final PDF report, 81 pages in the current run.
- `tables/hypothesis_results.csv` - all tested hypotheses with method, statistic,
  p-value, BH-FDR q-value, effect note, and decision.
- `tables/segment_master.csv` - enriched segment-level dataset with ticker,
  time-of-day fields, local cluster roles, and diagnostic ranks.
- `tables/cluster_profiles.csv` - local cluster x ticker profiles used for
  interpretation.
- `tables/last_cell_like_cluster_summary.csv` - aggregation mirroring the final
  notebook cell.
- `tables/classification_metrics_catboost.tex` and
  `tables/classification_metrics_logreg.tex` - LaTeX metric tables with
  ticker-level `multirow` blocks and bold best values.
