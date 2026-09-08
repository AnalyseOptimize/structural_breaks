# EWMA volatility experiment

Run from the repository root:

```bash
python -m src.forecasting_ewma.run_experiment
```

The experiment reuses `src.forecasting` data preparation, targets, expanding
window splits and direction classifier without modifying classification code.
The break probability is the out-of-sample sum of downward- and upward-break
class probabilities. Outputs are written to `src/forecasting_ewma/out`.

The project target is retained exactly: `bv_t = |r_t r_(t-1)|` and the target
at `t` is mean BV over the continuous intraday window `t+1,...,t+h`.

The tuning objective is Break-aware EWMA validation QLIKE. Fixed and Fast EWMA
are evaluated using the slow and fast decays from that jointly selected pair,
which always satisfies `lambda_f < lambda_s`.

