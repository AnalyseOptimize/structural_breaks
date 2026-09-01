# Break-Aware Volatility Forecasting

This package implements a walk-forward forecasting pipeline for future mean
bipower variation conditional on structural-break direction.

Run the full experiment from the repository root:

```bash
python -m src.forecasting.run_forecasting \
    --horizons 5 15 30 \
    --late-break-buffer 2 \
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
- `gmm_segment_regimes.csv`
- `test_predictions.csv`
- `classification_metrics.csv`
- `volatility_forecast_metrics.csv`
- `benchmark_comparison.csv`
- `confusion_matrices.csv`
- `models/`
- `plots/`

The pipeline reuses the existing data loading, trading-period filtering,
return calculation, technical features, HFT change-point files, and
expanding-window validation style. The forecasting split uses an embargo of
`max_lag + h`; each fold refits the GMM scaler, GMM, direction classifier,
conditional volatility regressor, and direct regressor using only training
information.
