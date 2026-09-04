# Break-Aware Volatility Forecasting

This package implements a walk-forward forecasting pipeline for future mean
bipower variation using structural-break direction probabilities.

Run the full experiment from the repository root:

```bash
python -m src.forecasting.run_forecasting \
    --horizons 5 15 30 \
    --late-break-buffer 2 \
    --threshold-objective qlike \
    --threshold-grid-size 201 \
    --n-splits 5 \
    --seed 42
```

Fast smoke run:

```bash
python -m src.forecasting.run_forecasting \
    --smoke \
    --horizons 5 \
    --late-break-buffer 2 \
    --seed 42
```

In this repository's local environment the same command can be run as
`./.venv/bin/python -m src.forecasting.run_forecasting ...`.

Outputs are written under `src/forecasting/out/forecasting_XXXX/`:

- `config.json`
- `tables/segment_volatility_regimes.csv`
- `tables/test_predictions.csv`
- `tables/classification_metrics.csv`
- `tables/volatility_forecast_metrics.csv`
- `tables/benchmark_comparison.csv`
- `tables/confusion_matrices.csv`
- `tables/qlike_thresholds.csv`
- `tables/threshold_curves.csv`
- `tables/model_comparison.csv`
- `tables/model_comparison_summary.csv`
- `models/`
- `plots/`

Compatibility copies of the original core tables are also written at the run
directory root.

The pipeline reuses the existing data loading, trading-period filtering,
return calculation, technical features, HFT change-point files, and
expanding-window validation style. The forecasting split uses an embargo of
`max_lag + h`; each fold builds directional labels from adjacent segment mean
bipower variation, then refits the direction classifier, probability-augmented
volatility regressor, and direct regressor using only training information.
At a qualifying change point, `Z_t = 1` when the next segment has higher
`mean_bv`, `Z_t = -1` when it has lower `mean_bv`, and `Z_t = 0` when there is
no qualifying change point. The volatility regressor is a single model whose
inputs are the original forecasting features plus the classifier probabilities
for downward break, no qualifying break, and upward break.

For each `ticker x h x outer fold`, the pipeline takes the chronological tail
of the outer training window as an internal validation window. It fits temporary
inner models on the earlier training part, predicts validation probabilities
and probability-augmented forecasts, then chooses the largest threshold tied
for minimum validation QLIKE on `np.linspace(0, 1, 201)` by default. Outer test
targets are not used in threshold selection.

The saved predictions keep both forecasts:

- `PredictiveRaw`: the single regressor evaluated with classifier probabilities
- `PredictiveQLIKE`: the same regressor evaluated with a no-break probability
  vector when `p_down + p_up <= c`, otherwise `PredictiveRaw`

Volatility metrics are stored in long format with `aggregation_level`, `ticker`,
`h`, `d`, `fold`, `z_class`, `break_eval_group`, `model`, `n`, `qlike`, `mae`,
`rmse`, `log_mae`, `log_rmse`, and `bias`. Non-applicable dimensions use
`all`; empty required event/class groups keep `n=0` and `NaN` metrics.
