# Structural breaks in high-frequency volatility

Reproduction code for *Predictability of Volatility Structural Breaks in
High-Frequency Financial Data*. The submission workflow is in
[`notebooks/publication`](notebooks/publication); exploratory notebooks and older
experiments are retained outside that directory.

## Run the publication notebooks

From the repository root, with Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-publication.txt
python -m ipykernel install --user --name structural-breaks --display-name "Structural breaks"
python -m src.publication.run --kernel structural-breaks
```

With an existing `python3` Jupyter kernel, use `python -m src.publication.run`.
Run only clustering with `python -m src.publication.run 02`.
Notebook `03` now additionally fits `logreg_no_aware` and `catboost_no_aware`;
install `requirements-placebo.txt` before running it. These variants omit CP-history
features and the offline eligibility mask at training, prediction and evaluation.
`artifacts/publication/tables/table_06_all_metrics.csv` (and `.tex`) combines them
with every historical model row, preserving the source run and evaluation population.
In Jupyter, choose the same environment and run each notebook from top to bottom;
each notebook is independent of the others.

| Notebook | Manuscript results | Input |
| --- | --- | --- |
| [01_segmentation](notebooks/publication/01_segmentation.ipynb) | Figures 1–2; coverage, segment lengths; Tables 3, 25, 26 | Stock CSVs and cached breakpoints |
| [02_regimes](notebooks/publication/02_regimes.ipynb) | Figures 3–6; Tables 4–5; Appendix A | Stock CSVs and cached breakpoints; refits GMMs |
| [03_break_prediction](notebooks/publication/03_break_prediction.ipynb) | Figures 7–11; Table 6 plus no-aware variants; Table 7 | Saved runs and CPI; stock CSVs, breakpoints and CatBoost parameters for new fits |
| [04_volatility_forecasting](notebooks/publication/04_volatility_forecasting.ipynb) | Table 8 | Saved EWMA metrics and configuration |

Outputs go to `artifacts/publication/`: executed notebooks in `executed/`, figures
in `figures/` (PDF, SVG, PNG), and tables in `tables/` (CSV and LaTeX). Manifests
record parameters, input/source SHA-256 hashes and library versions. The original
data and historical model artifacts are not overwritten. The source notebooks
contain no execution output or hidden interactive state.

## Required local inputs

- The 16 `data/*_1min_*.csv` files, ordered lexicographically by filename.
- `out/HFT_cp_{df_index}_1000_0.0001.npy` for indices 0–15.
- Classification metric and prediction CSVs for CatBoost run `0007` and LogReg
  run `0008`, plus `baseline_train_classification_0007.log` and `..._0008.log`,
  under `src/prediction/out/`.
- `src/prediction/out/catboost_classifier_tuning_best_by_df_0002.json` for the
  no-aware models' per-stock hyperparameters.
- `notebooks/feature_importance_outputs/catboost_cpi_by_fold_0007.csv` and
  `feature_categories.json` in the same directory.
- `src/forecasting_ewma/out/ewma_forecast_metrics.csv` and `run_config.json`.

Data and most experimental outputs are ignored by Git. A fresh clone alone does
not contain every required input: distribute the authorized inputs with a
reproduction package or provide their download instructions. The notebooks fail
on missing inputs; they never substitute sample data or transcribed results.

The original detection and training commands remain in `src/cp_script.py`,
`src/prediction/baseline_train_classification.py`, and
[`src/forecasting_ewma/README.md`](src/forecasting_ewma/README.md). Reproducing the
saved classification runs from current source is subject to the review findings
below; plotting them does not certify their experimental validity.

## GMM workflow

[`configs/publication.json`](configs/publication.json) specifies all run IDs and
GMM parameters. Each ticker is standardized independently using four segment
features. All K=1,…,6 searches finish before the final pass begins. The final pass
fits a fresh K=4 GMM for each ticker and orders occupied components by their
observed mean segment BV: Background, Normal, Elevated volatility, Stress.

`gmm_selection.csv` preserves every candidate's BIC, entropy and ICL.
`segments.csv` contains selected and final labels and ordered posterior
probabilities; `selected_to_final.csv` gives their cross-tabulation.
`gmm_models.joblib` stores both models, the scaler and semantic mapping for each
ticker. This is a four-component refit, not a label-merging algorithm.

Figure 5 uses the author's specified denominator: within each stock and intraday
interval, the fraction of **segment starts** belonging to each regime, followed
by a median across stocks. Figure 6 uses only timestamps observed for all stocks.

## Validation and review

```bash
python -m pytest -q tests/test_publication.py
```

The tests cover BV-to-return alignment, change-point validity, the two fitting
passes, semantic ordering, transition boundaries, segment-start denominators,
normalization, and summary statistics. All four notebooks have also been
executed on the available 16-stock dataset.

Read [`docs/publication_review.md`](docs/publication_review.md) before submission.
The notebook workflow is reproducible, but the intermediate manuscript and
historical forecasting experiments have unresolved methodological discrepancies.
