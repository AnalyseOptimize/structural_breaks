# Notebook entry points

Use [`publication/`](publication/) for the manuscript reproduction. These four
notebooks have explicit inputs, a common calculation module and automatic exports:

1. [Segmentation and break intensity](publication/01_segmentation.ipynb)
2. [GMM selection and final four-regime fit](publication/02_regimes.ipynb)
3. [Break prediction and feature interpretation](publication/03_break_prediction.ipynb)
4. [EWMA comparison](publication/04_volatility_forecasting.ipynb)

`03_break_prediction.ipynb` also trains `logreg_no_aware` and
`catboost_no_aware` without past-break features or the `can_cp` constraint.
It requires `requirements-placebo.txt` and the saved per-stock CatBoost
hyperparameters. `table_06_all_metrics.csv`/`.tex` contains all original and new
models, with the evaluation population recorded for each row. New training
artifacts go to `artifacts/publication/no_aware/`.

[`placebo_test.ipynb`](placebo_test.ipynb) is a new simulation experiment: 10,000
jump-diffusion bars with independent structural-break events, fresh LSTV*
detection and only `catboost_no_aware` / `logreg_no_aware`, without past-break
features or the eligibility constraint. Install `requirements-placebo.txt`, then
restart the kernel and run all cells. Parameters are in `configs/publication.json`
under `placebo`; the notebook overrides only the model list in a copy. Exports go
to `artifacts/placebo/no_aware/`. The final section repeats the full pipeline
`N_SIMULATIONS` times with independent child seeds and otherwise identical settings.
Each `simulations/batch_*` saves per-replicate artifacts, per-fold checkpoints,
`metrics_by_simulation.csv`, and `final_metrics_summary.csv`/`.tex`.
The notebook explicitly documents offline labels and same-OOF threshold tuning.
Run its regression checks from the repository root with
`python -m pytest -q tests/test_placebo.py tests/test_placebo_repetitions.py`.

The other notebooks directly in this directory are historical exploration and training
work. They contain manual results, older run IDs and experiments absent from the
article; do not use them as the submission's figure-generation entry points.
They remain available to trace the earlier analysis. See the
[project review](../docs/publication_review.md) for numerical and methodological
differences from the intermediate PDF.
