# Feature importance CatBoost CPI и Logistic Regression

Дата сборки отчёта: 2026-07-17 23:57:28.

## 1. Title page

**Тема.** Эмпирическое сравнение feature importance для CatBoost и Logistic Regression в задаче прогнозирования structural break на следующей минуте.

**Данные.** Minute-level stock data, 16 датасетов/акций. Целевая переменная бинарная: наличие structural break в следующий момент времени.

**Методы.** CatBoost CPI как loss-based conditional feature relevance и Logistic Regression как signed partial linear effect через коэффициенты, log-odds и odds ratio.

## 2. Executive summary

Главный вывод нужно читать на двух уровнях. На уровне отдельных признаков agreement между CatBoost CPI и Logistic Regression измеряется напрямую через rank correlation и top-k overlap. На уровне economic feature families agreement обычно более содержателен, потому что несколько коррелированных признаков могут описывать один economic mechanism: volatility state, threshold breach, liquidity stress, intraday seasonality, gap/discrete information arrival или short-memory dynamics.

Глобальные метрики agreement:

| metric | value | n_features |
| --- | --- | --- |
| Spearman rank agreement: CatBoost CPI rank vs logreg abs-effect rank | -0.4888 | 136 |
| Kendall rank agreement: CatBoost CPI rank vs logreg abs-effect rank | -0.3334 | 136 |
| Pearson: CatBoost CPI abs mean vs abs(logreg coefficient) | -0.1405 | 145 |
| Pearson: CatBoost CPI abs mean vs abs(odds ratio - 1) | -0.02789 | 136 |
| Pearson: CatBoost CPI rank vs logreg abs-effect rank | -0.4888 | 136 |

Top-k overlap:

| k | overlap_count | overlap_fraction | jaccard | rank_biased_overlap_p09_depth_k | shared_features |
| --- | --- | --- | --- | --- | --- |
| 5 | 0 | 0 | 0 | 0 |  |
| 10 | 0 | 0 | 0 | 0 |  |
| 15 | 1 | 0.06667 | 0.03448 | 0.003341 | hour |
| 20 | 2 | 0.1 | 0.05263 | 0.0105 | hour, log_volume_lag3 |

Наиболее robust predictors по итоговому summary-index:

| feature | family | robust_score | cpi_abs_mean | log_odds_1sd_abs_mean | direction_stability | divergence_type |
| --- | --- | --- | --- | --- | --- | --- |
| bv_ewma26 | EWMA / MACD | 1.784 | 0.01141 | 1.188e-09 | 0.9688 | CatBoost-only nonlinear predictor |
| hour | Time-of-day | 1.696 | 0.01082 | 0.4586 | 0.8125 | Both models agree |
| low_min_last14 | Oscillators / RSI | 1.64 | 8.968e-06 | 4.694 | 0.875 | Logreg-only linear predictor |
| high_max_last14 | Oscillators / RSI | 1.635 | 1.142e-05 | 5.856 | 0.8281 | Logreg-only linear predictor |
| bv_lag1 | Volatility / realized variation | 1.228 | 0.004389 | 5.153e-09 | 0.9844 | CatBoost-only nonlinear predictor |
| lower_bollinger_bound | Bollinger / range position | 1.199 | 5.845e-07 | 3.021 | 0.5938 | Logreg-only linear predictor |
| upper_bollinger_bound | Bollinger / range position | 1.152 | 6.193e-08 | 3.587 | 0.5312 | Logreg-only linear predictor |
| bv_ewma12 | EWMA / MACD | 1.118 | 0.004442 | 1.564e-09 | 0.9688 | CatBoost-only nonlinear predictor |
| g | Oscillators / RSI | 1.036 | 0.004109 | 0.0002938 | 0.9688 | CatBoost-only nonlinear predictor |
| close_ewma26 | EWMA / MACD | 0.9635 | 5.079e-07 | 2.405 | 0.7969 | Logreg-only linear predictor |
| d | Oscillators / RSI | 0.852 | 0.002932 | 0.0001109 | 0.9219 | CatBoost-only nonlinear predictor |
| rv_lag1 | Volatility / realized variation | 0.8202 | 0.002676 | 1.095e-08 | 0.9688 | CatBoost-only nonlinear predictor |
| abs_log_returns_lag1 | Volatility / realized variation | 0.7905 | 0.002882 | 0.0001403 | 0.9219 | CatBoost-only nonlinear predictor |
| rsi_10 | Oscillators / RSI | 0.6521 | 6.919e-05 | 1.295 | 0.5156 | Logreg-only linear predictor |
| rsi_5 | Oscillators / RSI | 0.6241 | 8.61e-05 | 0.9332 | 0.625 | Logreg-only linear predictor |
| close_ewma12 | EWMA / MACD | 0.6197 | 2.753e-08 | 0.798 | 0.5312 | Logreg-only linear predictor |
| slow_k14 | Oscillators / RSI | 0.6193 | 0.0001525 | 0.8547 | 0.6562 | Logreg-only linear predictor |
| rs_5 | Oscillators / RSI | 0.6159 | 0.0003172 | 3.516 | 0.5469 | Directionally unstable predictor |
| log_volume_lag1 | Liquidity / volume | 0.6046 | 0.0002757 | 0.5149 | 0.8281 | Both models agree |
| rs_10 | Oscillators / RSI | 0.597 | 0.0001405 | 0.8113 | 0.7344 | Logreg-only linear predictor |

## 3. Data and files

Скрипт сначала выбирает свежие непустые версии файлов по шаблонам, включая варианты с `(1)`/`(2)`, а затем сохраняет diagnostics до интерпретации.

Файлы:

| key | selected_path | selected_size_bytes | n_candidates | read_error |
| --- | --- | --- | --- | --- |
| catboost_cpi_summary | notebooks/feature_importance_outputs/catboost_cpi_summary_0005.csv | 2.399e+04 | 1 |  |
| catboost_cpi_by_fold | notebooks/feature_importance_outputs/catboost_cpi_by_fold_0005.csv | 1.976e+06 | 1 |  |
| catboost_cpi_errors | notebooks/feature_importance_outputs/catboost_cpi_errors_0005.csv | 1 | 1 | EmptyDataError: No columns to parse from file |
| catboost_cpi_signed_extremes | notebooks/feature_importance_outputs/catboost_cpi_signed_extremes_0005.csv | 5704 | 1 |  |
| ranked_joint | notebooks/feature_importance_outputs/feature_importance_ranked_logreg_0006_catboost_cpi_0005.csv | 2.01e+04 | 1 |  |
| logreg_odds_summary | notebooks/feature_importance_outputs/logreg_odds_summary_0006.csv | 2.281e+04 | 1 |  |
| logreg_signed_extremes | notebooks/feature_importance_outputs/logreg_signed_extremes_0006.csv | 5580 | 1 |  |
| cpi_py | src/prediction/cpi.py | 2.467e+04 | 1 |  |
| features_py | utils/features.py | 7756 | 1 |  |

Схемы таблиц:

| table | rows | columns | unique_features | unique_datasets | unique_folds | duplicate_rows |
| --- | --- | --- | --- | --- | --- | --- |
| catboost_cpi_summary | 145 | 11 | 145 | NA | NA | 0 |
| catboost_cpi_by_fold | 9280 | 18 | 145 | 16 | 4 | 0 |
| catboost_cpi_errors | 0 | 0 | NA | NA | NA | 0 |
| catboost_cpi_signed_extremes | 30 | 12 | 30 | NA | NA | 0 |
| ranked_joint | 145 | 10 | 145 | NA | NA | 0 |
| logreg_odds_summary | 145 | 11 | 145 | NA | NA | 0 |
| logreg_signed_extremes | 30 | 12 | 30 | NA | NA | 0 |

Полная диагностика колонок, пропусков, дубликатов и диапазонов сохранена в `outputs/tables`.

## 4. Feature engineering: feature families

Группы восстановлены из `utils/features.py` и фактических имён признаков:

- **Volatility / realized variation:** `rv`, `bv`, `abs_log_returns`, `log_returns`, rolling dispersion and their lags.
- **Historical extremes:** expanding historical maxima/minima and high quantiles for `bv` and `abs_log_returns`.
- **Quantile breaches:** indicators of 0.99/0.999 threshold breaches and recent breach windows.
- **Recent structural breaks:** `cp_last_5`, `cp_last_10`.
- **Price geometry / candle structure:** intrabar range and close/open/high/low geometry.
- **Liquidity / volume:** `log_volume`, `nonzero_volume`, zero-return fractions, `amihud`.
- **Price limits:** previous close, daily limits, distances to upper/lower limits.
- **Gaps:** `gap`.
- **Momentum / acceleration:** `mom_*`, `acc_*`.
- **EWMA / MACD:** price and `bv` EWMA/MACD features.
- **Bollinger / range position:** Bollinger bounds, normalized close location, width.
- **Oscillators / RSI:** stochastic oscillator, RSI, rolling high/low inputs.
- **Tailcount / local exceedance:** local breach-rate and tailcount variables.
- **Time-of-day:** `hour`, `minute`.
- **Lagged features:** suffixes `_lag1` ... `_lag5`; lag decay is analysed separately.

## 5. Methodology

### Logistic Regression odds effects

Logistic Regression estimates signed partial linear effects. Coefficient `beta_j` changes log-odds conditional on the other regressors; `odds ratio = exp(beta_j)`. In the report, the main comparable magnitude is the 1-SD log-odds effect, because raw unit effects are not comparable across features with different scales. The sign is meaningful: positive increases the predicted odds of structural break, negative decreases them, subject to the usual limitations of multicollinearity and non-causal interpretation.

### CatBoost CPI as log loss increase

CatBoost CPI here is computed as:

`CPI_j = mean(log_loss after conditional replacement of feature j) - mean(original log_loss)`.

Positive CPI means conditional replacement worsens log loss, so the feature carries unique predictive information not fully recoverable from the other features. CPI is loss-based conditional relevance; it is not a directional economic effect unless a separate signed direction is estimated.

### Why ranking, sign, and interpretation agreement are separated

CatBoost CPI and Logistic Regression coefficients answer different questions. Therefore this report separates: ranking agreement, sign stability for Logistic Regression, positive-CPI stability for CatBoost, and economic interpretation agreement at feature-family level. It does not compare logreg sign directly with CPI magnitude.

### Formal definitions used in the empirical summaries

Пусть `j` индексирует feature, `d` индексирует dataset, `q` индексирует fold/model, а `F` обозначает feature family.

**CatBoost CPI.** Для одного fold/model:

`CPI_jdq = mean_i log_loss(y_i, p_i after conditional replacement of feature j) - mean_i log_loss(y_i, p_i original)`.

Глобальные агрегаты:

`cpi_mean_j = mean_dq(CPI_jdq)`.

`cpi_abs_mean_j = mean_dq(abs(CPI_jdq))`.

`positive_cpi_share_j = mean_dq(1[CPI_jdq > 0])`.

**Logistic Regression effect.** Для coefficient `beta_jdq` и train standard deviation `s_jdq`:

`log_odds_1sd_jdq = beta_jdq * s_jdq`.

`abs_log_odds_1sd_jdq = abs(log_odds_1sd_jdq)`.

`odds_ratio_unit_jdq = exp(beta_jdq)`.

`odds_ratio_1sd_jdq = exp(log_odds_1sd_jdq)`.

`odds_effect_1sd_j = median_dq(odds_ratio_1sd_jdq) - 1`.

Глобальные агрегаты:

`log_odds_1sd_mean_j = mean_dq(log_odds_1sd_jdq)`.

`log_odds_1sd_abs_mean_j = mean_dq(abs(log_odds_1sd_jdq))`.

`positive_share_j = mean_dq(1[beta_jdq > 0])`.

`negative_share_j = 1 - positive_share_j`.

`direction_stability_j = max(positive_share_j, negative_share_j)`.

`sign_entropy_j = - positive_share_j * log2(positive_share_j) - negative_share_j * log2(negative_share_j)`, with entropy set to zero when one sign has share 1.

**Ranks.** All importance ranks are descending ranks with best feature equal to rank 1. Ties use average rank, matching `pandas.rank(ascending=False, method="average")`.

`rank_cpi_abs_j = rank_desc(cpi_abs_mean_j)`.

`rank_cpi_signed_j = rank_desc(cpi_mean_j)`.

`rank_logreg_abs_j = rank_desc(log_odds_1sd_abs_mean_j)`.

Dataset-level ranks are computed inside each dataset:

`rank_cpi_abs_dj = rank_desc_within_dataset(cpi_abs_mean_dj)`.

`rank_logreg_abs_dj = rank_desc_within_dataset(log_odds_1sd_abs_mean_dj)`.

Fold-level ranks are computed inside each `(dataset, fold)` pair:

`rank_cpi_dqj = rank_desc_within_dataset_fold(CPI_jdq)`.

`rank_logreg_abs_dqj = rank_desc_within_dataset_fold(abs_log_odds_1sd_jdq)`.

**Rank agreement.** Spearman agreement is Pearson correlation between the rank variables. Kendall agreement is Kendall tau between the same rank variables. Pearson effect agreement is computed on raw importance magnitudes, for example `corr(cpi_abs_mean_j, log_odds_1sd_abs_mean_j)`.

**Top-k overlap and Jaccard.** Let `C_k` be the top-k CatBoost feature list and `L_k` be the top-k Logistic Regression feature list.

`topk_overlap_count = size(intersection(C_k, L_k))`.

`topk_overlap_fraction = topk_overlap_count / k`.

`Jaccard_k = size(intersection(C_k, L_k)) / size(union(C_k, L_k))`.

The finite-depth rank-biased overlap approximation uses `p = 0.9`:

`RBO = (1 - p) * sum_over_depth_d p^(d - 1) * overlap_at_depth_d / d`.

**Min-max normalization.** For a nonnegative importance vector `x`:

`norm_i = (x_i - min(x)) / (max(x) - min(x))`.

If `max(x) = min(x)`, all finite values receive `1`; missing values are filled with `0` after normalization. These normalized values are used only for plotting, typology thresholds, family differences, and robust score components.

**Feature-family aggregation.** For CatBoost family `F`:

`catboost_sum_abs_cpi_F = sum over features j in F of cpi_abs_mean_j`.

`catboost_mean_abs_cpi_F = mean over features j in F of cpi_abs_mean_j`.

`catboost_max_abs_cpi_F = max over features j in F of cpi_abs_mean_j`.

`catboost_top20_count_F = sum over features j in F of 1[rank_cpi_abs_j <= 20]`.

For Logistic Regression family `F`:

`logreg_sum_abs_effect_F = sum over features j in F of log_odds_1sd_abs_mean_j`.

`logreg_mean_abs_effect_F = mean over features j in F of log_odds_1sd_abs_mean_j`.

`logreg_max_abs_effect_F = max over features j in F of log_odds_1sd_abs_mean_j`.

`logreg_sign_weighted_mean_effect_F = mean over features j in F of log_odds_1sd_mean_j`.

Family-level normalized shares:

`catboost_family_norm_F = catboost_sum_abs_cpi_F / sum_all_families(catboost_sum_abs_cpi_F)`.

`logreg_family_norm_F = logreg_sum_abs_effect_F / sum_all_families(logreg_sum_abs_effect_F)`.

`family_difference_F = catboost_family_norm_F - logreg_family_norm_F`.

**Fold stability.** Pairwise fold stability is computed as Spearman/Kendall correlation between fold-specific ranks. Feature-level top-k frequency is:

`topk_frequency_j = mean_dq(1[rank_dqj <= k])`.

For CatBoost:

`cv_cpi_j = std_dq(CPI_jdq) / abs(mean_dq(CPI_jdq))`, when the denominator is nonzero.

For dataset coverage:

`dataset_top20_coverage_j = mean_d(1[feature j appears in dataset-level top-20])`.

**Lag structure.** For features named `base_feature_lag1` through `base_feature_lag5`, the script parses `base_feature` and `lag`. For each base feature:

`catboost_lag_spearman = Spearman(lag, catboost_cpi_abs_mean_by_lag)`.

`logreg_lag_spearman = Spearman(lag, logreg_abs_effect_mean_by_lag)`.

`memory_horizon = max lag where importance_lag >= 0.5 * max_lag_importance`.

`lag1_to_lag5_ratio = importance_lag1 / importance_lag5`, when lag 5 importance is nonzero.

**Divergence typology thresholds.** `High` CatBoost CPI and `high` logreg effect mean values above the 75th percentile of their global distributions. `Low` CPI means below the median. Stable sign means `direction_stability >= 0.75`; sign-unstable means `direction_stability < 0.65`. Asset-specific features have top-20 dataset coverage below `0.25`. Fold-unstable features have rank dispersion above the 75th percentile of rank standard deviations.

**Robust score.** The final robust ranking is a descriptive index:

`score_catboost_j = minmax(catboost_median_abs_cpi_j)`.

`score_logreg_j = minmax(logreg_abs_effect_median_j)`.

`topk_frequency_bonus_j = (catboost_top10_frequency_j + logreg_top10_frequency_j) / 2`.

`dataset_coverage_bonus_j = (catboost_dataset_top20_coverage_j + logreg_dataset_top20_coverage_j) / 2`.

`sign_stability_bonus_j = direction_stability_j`, with missing values filled by `0.5`.

`fold_instability_penalty_j = minmax(mean(catboost_rank_std_j, logreg_rank_std_j))`.

`robust_score_j = score_catboost_j + score_logreg_j + 0.5 * topk_frequency_bonus_j + 0.4 * sign_stability_bonus_j + 0.5 * dataset_coverage_bonus_j - 0.35 * fold_instability_penalty_j`.

**Multiple testing.** When CatBoost p-values are present, the report stores raw `p < 0.05`, Holm-adjusted `p < 0.05`, and BH/FDR-adjusted `p < 0.05`. These are reported separately from predictive importance.

**Feature similarity.** The clustered heatmap uses Spearman similarity between feature importance profiles. A feature profile concatenates CatBoost `cpi_abs` values across `(dataset, fold)` and reconstructed logreg `abs_log_odds_1sd` values across `(dataset, fold)`. When sampled source feature values are available, an additional Spearman feature-value correlation matrix is saved separately.

## 6. Global comparison between CatBoost and Logistic Regression

Top CatBoost CPI features:

| feature | family | cpi_mean | cpi_abs_mean | positive_cpi_share | rank_cpi_abs |
| --- | --- | --- | --- | --- | --- |
| bv_ewma26 | EWMA / MACD | 0.0114 | 0.01141 | 0.9375 | 1 |
| hour | Time-of-day | 0.01064 | 0.01082 | 0.9062 | 2 |
| bv_ewma12 | EWMA / MACD | 0.004323 | 0.004442 | 0.9062 | 3 |
| bv_lag1 | Volatility / realized variation | 0.00431 | 0.004389 | 0.9219 | 4 |
| g | Oscillators / RSI | 0.004089 | 0.004109 | 0.8906 | 5 |
| d | Oscillators / RSI | 0.002838 | 0.002932 | 0.8594 | 6 |
| abs_log_returns_lag1 | Volatility / realized variation | 0.002163 | 0.002882 | 0.7812 | 7 |
| rv_lag1 | Volatility / realized variation | 0.002245 | 0.002676 | 0.7969 | 8 |
| macd_bv | EWMA / MACD | 0.0007332 | 0.001406 | 0.6875 | 9 |
| amihud_lag1 | Liquidity / volume | 0.001115 | 0.001349 | 0.7188 | 10 |
| bv_std | Volatility / realized variation | 0.0008281 | 0.001308 | 0.7031 | 11 |
| minute | Time-of-day | 0.00107 | 0.00124 | 0.6875 | 12 |
| historical_bv_quantile_99 | Historical extremes | 0.0001647 | 0.0009533 | 0.4375 | 13 |
| signal_bv | EWMA / MACD | 0.0002625 | 0.0008369 | 0.6094 | 14 |
| amihud_lag2 | Liquidity / volume | 0.0002193 | 0.0007325 | 0.5156 | 15 |

Top Logistic Regression features:

| feature | family | log_odds_1sd_mean | log_odds_1sd_abs_mean | positive_share | direction_stability | rank_logreg_abs |
| --- | --- | --- | --- | --- | --- | --- |
| high_max_last14 | Oscillators / RSI | 5.739 | 5.856 | 0.8281 | 0.8281 | 1 |
| low_min_last14 | Oscillators / RSI | -4.115 | 4.694 | 0.125 | 0.875 | 2 |
| upper_bollinger_bound | Bollinger / range position | 0.0239 | 3.587 | 0.4688 | 0.5312 | 3 |
| rs_5 | Oscillators / RSI | -3.153 | 3.516 | 0.5469 | 0.5469 | 4 |
| lower_bollinger_bound | Bollinger / range position | -0.1171 | 3.021 | 0.4062 | 0.5938 | 5 |
| close_ewma26 | EWMA / MACD | -1.956 | 2.405 | 0.2031 | 0.7969 | 6 |
| rsi_10 | Oscillators / RSI | 0.1525 | 1.295 | 0.5156 | 0.5156 | 7 |
| rsi_5 | Oscillators / RSI | 0.4611 | 0.9332 | 0.625 | 0.625 | 8 |
| slow_k14 | Oscillators / RSI | 0.4394 | 0.8547 | 0.6562 | 0.6562 | 9 |
| rs_10 | Oscillators / RSI | -0.4193 | 0.8113 | 0.2656 | 0.7344 | 10 |
| close_ewma12 | EWMA / MACD | -0.05218 | 0.798 | 0.5312 | 0.5312 | 11 |
| k_14 | Oscillators / RSI | -0.436 | 0.7218 | 0.3594 | 0.6406 | 12 |
| log_volume_lag1 | Liquidity / volume | 0.2906 | 0.5149 | 0.8281 | 0.8281 | 13 |
| hour | Time-of-day | -0.002579 | 0.4586 | 0.8125 | 0.8125 | 14 |
| zero__returns_frac_10 | Liquidity / volume | -0.4318 | 0.4443 | 0.0625 | 0.9375 | 15 |

The scatter and rank plots are saved as:

- `outputs/figures/03_rank_scatter.png`
- `outputs/figures/04_cpi_vs_logreg_effect.png`

## 7. Dataset-level stability across 16 stocks

Dataset-level agreement is computed from CatBoost fold averages and reconstructed per-dataset/per-fold Logistic Regression coefficients when available.

Summary across datasets:

| stat | spearman_rank | kendall_rank | top10_overlap_fraction | top20_overlap_fraction | top10_family_jaccard |
| --- | --- | --- | --- | --- | --- |
| mean | -0.4565 | -0.305 | 0.025 | 0.075 | 0.3741 |
| median | -0.4626 | -0.3084 | 0 | 0.05 | 0.3542 |
| min | -0.5889 | -0.4318 | 0 | 0 | 0.125 |
| max | -0.3383 | -0.1979 | 0.2 | 0.15 | 0.8 |

Per-dataset table:

| df_index | n_features | spearman_rank | kendall_rank | pearson_abs_importance | top10_overlap | top10_overlap_fraction | top20_overlap | top20_overlap_fraction | top10_family_overlap | top10_family_jaccard | mean_sign_logreg_top20 | share_positive_logreg_top20 | share_negative_logreg_top20 | logreg_source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 145 | -0.3777 | -0.2433 | 0.009552 | 2 | 0.2 | 3 | 0.15 | 3 | 0.5 | -0.03449 | 0.5 | 0.5 | per-dataset reconstructed logreg coefficients |
| 1 | 145 | -0.4483 | -0.3002 | -0.07062 | 0 | 0 | 1 | 0.05 | 4 | 0.8 | -0.01406 | 0.45 | 0.55 | per-dataset reconstructed logreg coefficients |
| 2 | 145 | -0.3383 | -0.1979 | -0.03025 | 0 | 0 | 1 | 0.05 | 3 | 0.5 | -0.0878 | 0.55 | 0.45 | per-dataset reconstructed logreg coefficients |
| 3 | 145 | -0.465 | -0.3081 | -0.07786 | 0 | 0 | 0 | 0 | 2 | 0.3333 | 0.001151 | 0.55 | 0.45 | per-dataset reconstructed logreg coefficients |
| 4 | 145 | -0.3659 | -0.2122 | -0.06566 | 0 | 0 | 1 | 0.05 | 2 | 0.4 | 0.08523 | 0.6 | 0.4 | per-dataset reconstructed logreg coefficients |
| 5 | 145 | -0.3804 | -0.2211 | -0.06517 | 0 | 0 | 1 | 0.05 | 2 | 0.3333 | 0.01244 | 0.55 | 0.45 | per-dataset reconstructed logreg coefficients |
| 6 | 145 | -0.4988 | -0.3409 | -0.03753 | 0 | 0 | 2 | 0.1 | 1 | 0.1429 | -0.05332 | 0.45 | 0.55 | per-dataset reconstructed logreg coefficients |
| 7 | 145 | -0.5346 | -0.3725 | -0.01907 | 1 | 0.1 | 1 | 0.05 | 3 | 0.4286 | 0.1069 | 0.6 | 0.4 | per-dataset reconstructed logreg coefficients |
| 8 | 145 | -0.5889 | -0.4318 | -0.04173 | 0 | 0 | 3 | 0.15 | 1 | 0.1429 | 0.03195 | 0.45 | 0.55 | per-dataset reconstructed logreg coefficients |
| 9 | 145 | -0.4699 | -0.3111 | -0.04993 | 0 | 0 | 2 | 0.1 | 2 | 0.2857 | -0.1279 | 0.3 | 0.7 | per-dataset reconstructed logreg coefficients |
| 10 | 145 | -0.5827 | -0.4141 | -0.01795 | 0 | 0 | 2 | 0.1 | 3 | 0.375 | -0.4192 | 0.55 | 0.45 | per-dataset reconstructed logreg coefficients |
| 11 | 145 | -0.4757 | -0.3243 | -0.08104 | 0 | 0 | 1 | 0.05 | 2 | 0.2857 | -0.01357 | 0.55 | 0.45 | per-dataset reconstructed logreg coefficients |
| 12 | 145 | -0.4602 | -0.3318 | -0.07886 | 0 | 0 | 3 | 0.15 | 3 | 0.5 | -0.0594 | 0.55 | 0.45 | per-dataset reconstructed logreg coefficients |
| 13 | 145 | -0.4594 | -0.3087 | -0.1189 | 0 | 0 | 2 | 0.1 | 1 | 0.125 | 0.002921 | 0.55 | 0.45 | per-dataset reconstructed logreg coefficients |
| 14 | 145 | -0.4668 | -0.2985 | -0.04014 | 1 | 0.1 | 1 | 0.05 | 3 | 0.5 | -1.981 | 0.5 | 0.5 | per-dataset reconstructed logreg coefficients |
| 15 | 145 | -0.3918 | -0.264 | -0.1052 | 0 | 0 | 0 | 0 | 2 | 0.3333 | 0.05125 | 0.6 | 0.4 | per-dataset reconstructed logreg coefficients |

Interpretation: low individual-feature agreement with stronger family agreement indicates that the two models may use different members of the same correlated economic bundle. High agreement at both levels indicates robust predictive mechanisms rather than a model-specific artifact.

## 8. Fold-level stability

CatBoost fold-level stability:

| stat | mean_pairwise_spearman | min_pairwise_spearman | mean_top10_overlap_fraction | mean_top20_overlap_fraction |
| --- | --- | --- | --- | --- |
| mean | 0.147 | 0.01097 | 0.6125 | 0.5063 |
| median | 0.1214 | -0.00282 | 0.6 | 0.5 |
| min | 0.04297 | -0.09018 | 0.3333 | 0.3083 |
| max | 0.3064 | 0.1822 | 0.8333 | 0.6583 |

Stable high-CPI features combine high median/mean CPI, frequent top-k inclusion, broad dataset coverage, and high positive-CPI share. Fold-specific features have high rank dispersion or low top-k frequency despite occasional large CPI.

Top CatBoost fold-stability rows:

| feature | family | median_abs_cpi | mean_cpi | positive_cpi_share | top10_frequency | dataset_top20_coverage | rank_std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bv_ewma26 | EWMA / MACD | 0.006934 | 0.01137 | 0.9375 | 0.9219 | 1 | 31.2 |
| hour | Time-of-day | 0.005299 | 0.01062 | 0.9062 | 0.6875 | 0.9375 | 31.57 |
| bv_lag1 | Volatility / realized variation | 0.003404 | 0.004314 | 0.9219 | 0.8594 | 1 | 36.65 |
| bv_ewma12 | EWMA / MACD | 0.00282 | 0.00432 | 0.9062 | 0.8438 | 1 | 40.33 |
| g | Oscillators / RSI | 0.002479 | 0.004079 | 0.8906 | 0.7812 | 1 | 40.1 |
| abs_log_returns_lag1 | Volatility / realized variation | 0.00172 | 0.002147 | 0.7812 | 0.75 | 0.9375 | 56.67 |
| d | Oscillators / RSI | 0.001632 | 0.002827 | 0.8594 | 0.625 | 1 | 40.15 |
| rv_lag1 | Volatility / realized variation | 0.00161 | 0.002231 | 0.7969 | 0.6875 | 1 | 53.22 |
| macd_bv | EWMA / MACD | 0.0006702 | 0.0007241 | 0.6875 | 0.3281 | 1 | 58.2 |
| amihud_lag1 | Liquidity / volume | 0.0005905 | 0.001123 | 0.7188 | 0.3594 | 0.9375 | 54.01 |
| bv_std | Volatility / realized variation | 0.0005658 | 0.0008211 | 0.7031 | 0.3594 | 1 | 56.98 |
| signal_bv | EWMA / MACD | 0.0004914 | 0.0002632 | 0.6094 | 0.2344 | 0.875 | 60.1 |
| bv_lag2 | Volatility / realized variation | 0.0003593 | 0.0005252 | 0.7188 | 0.25 | 0.9375 | 51.22 |
| minute | Time-of-day | 0.0003007 | 0.001068 | 0.6875 | 0.2344 | 1 | 54.7 |
| log_returns_lag1 | Volatility / realized variation | 0.0002733 | 0.0001456 | 0.5 | 0.0625 | 0.75 | 57.55 |
| amihud_lag2 | Liquidity / volume | 0.0002515 | 0.0002197 | 0.5156 | 0.1406 | 0.875 | 57.79 |
| bv_lag5 | Volatility / realized variation | 0.0002269 | 0.0002044 | 0.6562 | 0.1094 | 0.875 | 53.35 |
| abs_log_returns_lag3 | Volatility / realized variation | 0.0002134 | 0.0001404 | 0.5781 | 0.1094 | 0.625 | 53.83 |
| rs_5 | Oscillators / RSI | 0.0002127 | 7.689e-05 | 0.5938 | 0.0625 | 0.8125 | 55.16 |
| historical_bv_quantile_99 | Historical extremes | 0.0002095 | 0.0001625 | 0.4375 | 0.04688 | 0.5 | 58.2 |

## 9. Sign stability

Logistic Regression sign stability is based on the share of positive coefficients across reconstructed models. `sign stability score = max(share positive, share negative)`.

Top logreg stability rows:

| feature | family | log_odds_1sd_mean | log_odds_1sd_abs_mean | positive_share | direction_stability | sign_entropy | top10_frequency | dataset_top20_coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| high_max_last14 | Oscillators / RSI | 5.739 | 5.856 | 0.8281 | 0.8281 | 0.662 | 0.8281 | 0.9375 |
| low_min_last14 | Oscillators / RSI | -4.115 | 4.694 | 0.125 | 0.875 | 0.5436 | 0.8281 | 1 |
| upper_bollinger_bound | Bollinger / range position | 0.0239 | 3.587 | 0.4688 | 0.5312 | 0.9972 | 0.7812 | 0.9375 |
| rs_5 | Oscillators / RSI | -3.153 | 3.516 | 0.5469 | 0.5469 | 0.9937 | 0.375 | 1 |
| lower_bollinger_bound | Bollinger / range position | -0.1171 | 3.021 | 0.4062 | 0.5938 | 0.9745 | 0.8438 | 1 |
| close_ewma26 | EWMA / MACD | -1.956 | 2.405 | 0.2031 | 0.7969 | 0.7281 | 0.6719 | 1 |
| rsi_10 | Oscillators / RSI | 0.1525 | 1.295 | 0.5156 | 0.5156 | 0.9993 | 0.7031 | 1 |
| rsi_5 | Oscillators / RSI | 0.4611 | 0.9332 | 0.625 | 0.625 | 0.9544 | 0.625 | 1 |
| slow_k14 | Oscillators / RSI | 0.4394 | 0.8547 | 0.6562 | 0.6562 | 0.9284 | 0.5469 | 1 |
| rs_10 | Oscillators / RSI | -0.4193 | 0.8113 | 0.2656 | 0.7344 | 0.8351 | 0.5156 | 1 |
| close_ewma12 | EWMA / MACD | -0.05218 | 0.798 | 0.5312 | 0.5312 | 0.9972 | 0.375 | 0.9375 |
| k_14 | Oscillators / RSI | -0.436 | 0.7218 | 0.3594 | 0.6406 | 0.9422 | 0.4062 | 1 |
| log_volume_lag1 | Liquidity / volume | 0.2906 | 0.5149 | 0.8281 | 0.8281 | 0.662 | 0.3594 | 0.9375 |
| hour | Time-of-day | -0.002579 | 0.4586 | 0.8125 | 0.8125 | 0.6962 | 0.2344 | 1 |
| zero__returns_frac_10 | Liquidity / volume | -0.4318 | 0.4443 | 0.0625 | 0.9375 | 0.3373 | 0.3125 | 0.6875 |
| log_volume_lag3 | Liquidity / volume | 0.2366 | 0.3556 | 0.7812 | 0.7812 | 0.7579 | 0.1406 | 0.875 |
| zero__returns_frac_3 | Liquidity / volume | -0.04124 | 0.3203 | 0.3438 | 0.6562 | 0.9284 | 0.1562 | 0.8125 |
| cp_last_10 | Recent structural breaks | -0.3006 | 0.3155 | 0.09375 | 0.9062 | 0.4489 | 0.25 | 0.625 |
| close_location_lag1 | Price geometry / candle structure | -0.06201 | 0.2539 | 0.375 | 0.625 | 0.9544 | 0.04688 | 0.75 |
| zero__returns_frac_5 | Liquidity / volume | 0.05762 | 0.2504 | 0.4219 | 0.5781 | 0.9823 | 0.1406 | 0.6875 |

Dataset-level Logistic Regression stability:

| df_index | positive_coef_share | negative_coef_share | mean_feature_sign_stability_across_folds | mean_pairwise_rank_spearman | mean_top10_overlap_fraction |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.5845 | 0.4155 | 0.8638 | 0.9149 | 0.6167 |
| 1 | 0.4379 | 0.5621 | 0.9069 | 0.9464 | 0.85 |
| 2 | 0.5517 | 0.4483 | 0.8966 | 0.9683 | 0.8333 |
| 3 | 0.531 | 0.469 | 0.9034 | 0.9076 | 0.7167 |
| 4 | 0.4983 | 0.5017 | 0.9017 | 0.9282 | 0.7833 |
| 5 | 0.6017 | 0.3983 | 0.9121 | 0.894 | 0.5667 |
| 6 | 0.531 | 0.469 | 0.9276 | 0.969 | 0.8167 |
| 7 | 0.4276 | 0.5724 | 0.9138 | 0.9617 | 0.7167 |
| 8 | 0.5155 | 0.4845 | 0.8914 | 0.9518 | 0.75 |
| 9 | 0.5672 | 0.4328 | 0.9293 | 0.9565 | 0.7333 |
| 10 | 0.5414 | 0.4586 | 0.9138 | 0.9497 | 0.55 |
| 11 | 0.5569 | 0.4431 | 0.8914 | 0.9155 | 0.5833 |
| 12 | 0.5155 | 0.4845 | 0.8776 | 0.9381 | 0.6 |
| 13 | 0.5759 | 0.4241 | 0.8552 | 0.9376 | 0.5667 |
| 14 | 0.5448 | 0.4552 | 0.7897 | 0.9093 | 0.5 |
| 15 | 0.5017 | 0.4983 | 0.9155 | 0.941 | 0.8333 |

## 10. Feature-family analysis

Family-level comparison:

| family | catboost_sum_abs_cpi_normalized | logreg_sum_abs_effect_normalized | catboost_minus_logreg_normalized | catboost_top20_count | logreg_top20_count |
| --- | --- | --- | --- | --- | --- |
| EWMA / MACD | 0.271 | 0.08926 | 0.1817 | 4 | 2 |
| Volatility / realized variation | 0.2466 | 0.0005024 | 0.2461 | 7 | 0 |
| Time-of-day | 0.1791 | 0.01883 | 0.1602 | 2 | 1 |
| Oscillators / RSI | 0.1174 | 0.5038 | -0.3865 | 2 | 8 |
| Liquidity / volume | 0.07238 | 0.07027 | 0.002113 | 3 | 5 |
| Price geometry / candle structure | 0.02965 | 0.06061 | -0.03097 | 0 | 1 |
| Historical extremes | 0.02361 | 0.0001361 | 0.02348 | 2 | 0 |
| Momentum / acceleration | 0.02341 | 2.727e-05 | 0.02338 | 0 | 0 |
| Gaps | 0.01436 | 0.003919 | 0.01044 | 0 | 0 |
| Bollinger / range position | 0.009746 | 0.1823 | -0.1726 | 0 | 2 |
| Quantile breaches | 0.004313 | 0.02335 | -0.01904 | 0 | 0 |
| Recent structural breaks | 0.003349 | 0.01189 | -0.008541 | 0 | 1 |
| Price limits | 0.00334 | 0.0271 | -0.02376 | 0 | 0 |
| Tailcount / local exceedance | 0.001837 | 0.00793 | -0.006093 | 0 | 0 |

Dataset-level family agreement:

| df_index | spearman_family_rank | kendall_family_rank | top5_family_overlap | top5_family_jaccard | catboost_top_families | logreg_top_families |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.02857 | -0.01099 | 3 | 0.4286 | Volatility / realized variation, EWMA / MACD, Liquidity / volume, Time-of-day, Oscillators / RSI | Oscillators / RSI, Liquidity / volume, Bollinger / range position, EWMA / MACD, Price geometry / candle structure |
| 1 | 0.3451 | 0.1868 | 4 | 0.6667 | EWMA / MACD, Volatility / realized variation, Liquidity / volume, Oscillators / RSI, Price geometry / candle structure | Oscillators / RSI, Bollinger / range position, Liquidity / volume, EWMA / MACD, Price geometry / candle structure |
| 2 | 0.2923 | 0.1648 | 3 | 0.4286 | Time-of-day, EWMA / MACD, Volatility / realized variation, Liquidity / volume, Oscillators / RSI | Oscillators / RSI, Bollinger / range position, EWMA / MACD, Price geometry / candle structure, Liquidity / volume |
| 3 | 0.2264 | 0.1868 | 2 | 0.25 | Oscillators / RSI, Volatility / realized variation, EWMA / MACD, Liquidity / volume, Momentum / acceleration | Oscillators / RSI, EWMA / MACD, Bollinger / range position, Price geometry / candle structure, Price limits |
| 4 | 0.08132 | -0.01099 | 3 | 0.4286 | Oscillators / RSI, Volatility / realized variation, Time-of-day, EWMA / MACD, Liquidity / volume | Oscillators / RSI, Bollinger / range position, Price geometry / candle structure, Liquidity / volume, EWMA / MACD |
| 5 | 0.1165 | 0.05495 | 3 | 0.4286 | EWMA / MACD, Volatility / realized variation, Oscillators / RSI, Time-of-day, Liquidity / volume | Oscillators / RSI, Bollinger / range position, Price geometry / candle structure, Liquidity / volume, EWMA / MACD |
| 6 | -0.09451 | -0.03297 | 2 | 0.25 | Time-of-day, EWMA / MACD, Volatility / realized variation, Oscillators / RSI, Liquidity / volume | Oscillators / RSI, Bollinger / range position, Liquidity / volume, Recent structural breaks, Price limits |
| 7 | 0.2396 | 0.1868 | 2 | 0.25 | Time-of-day, EWMA / MACD, Volatility / realized variation, Oscillators / RSI, Liquidity / volume | Oscillators / RSI, Bollinger / range position, Price geometry / candle structure, EWMA / MACD, Price limits |
| 8 | 0.06813 | 0.03297 | 3 | 0.4286 | EWMA / MACD, Time-of-day, Volatility / realized variation, Oscillators / RSI, Liquidity / volume | Oscillators / RSI, Bollinger / range position, Liquidity / volume, Quantile breaches, Time-of-day |
| 9 | 0.1033 | 0.07692 | 3 | 0.4286 | EWMA / MACD, Time-of-day, Volatility / realized variation, Oscillators / RSI, Liquidity / volume | Oscillators / RSI, Bollinger / range position, EWMA / MACD, Liquidity / volume, Price geometry / candle structure |
| 10 | -0.006593 | 0.01099 | 2 | 0.25 | EWMA / MACD, Oscillators / RSI, Volatility / realized variation, Liquidity / volume, Price geometry / candle structure | Oscillators / RSI, Liquidity / volume, Quantile breaches, Tailcount / local exceedance, Price limits |
| 11 | 0.0989 | 0.0989 | 3 | 0.4286 | Volatility / realized variation, EWMA / MACD, Time-of-day, Price geometry / candle structure, Oscillators / RSI | Oscillators / RSI, Bollinger / range position, EWMA / MACD, Liquidity / volume, Price geometry / candle structure |
| 12 | 0.2132 | 0.1868 | 3 | 0.4286 | Volatility / realized variation, Oscillators / RSI, EWMA / MACD, Liquidity / volume, Time-of-day | Oscillators / RSI, EWMA / MACD, Liquidity / volume, Bollinger / range position, Price limits |
| 13 | -0.01978 | 0.03297 | 2 | 0.25 | Volatility / realized variation, Oscillators / RSI, EWMA / MACD, Historical extremes, Liquidity / volume | Oscillators / RSI, Liquidity / volume, Price geometry / candle structure, Quantile breaches, Bollinger / range position |
| 14 | 0.2484 | 0.1868 | 3 | 0.4286 | EWMA / MACD, Volatility / realized variation, Liquidity / volume, Oscillators / RSI, Momentum / acceleration | Oscillators / RSI, EWMA / MACD, Bollinger / range position, Price geometry / candle structure, Liquidity / volume |
| 15 | -0.03297 | -0.01099 | 3 | 0.4286 | Volatility / realized variation, EWMA / MACD, Liquidity / volume, Time-of-day, Oscillators / RSI | Oscillators / RSI, Bollinger / range position, Price geometry / candle structure, EWMA / MACD, Liquidity / volume |

This section is critical because individual features can disagree while economic mechanisms agree. For example, CatBoost may place CPI on a nonlinear threshold member of a volatility bundle, while Logistic Regression assigns signed effect to a smoother proxy from the same family.

## 11. Lag structure

Lagged features are parsed into base feature and lag. Negative Spearman relation between lag and importance is evidence of short-memory decay; flatter or delayed profiles indicate longer memory horizon or interaction effects.

Lag memory summary:

| base_feature | family | catboost_lag_spearman | logreg_lag_spearman | catboost_memory_horizon_lag_ge_50pct_max | logreg_memory_horizon_lag_ge_50pct_max | catboost_lag1_to_lag5_ratio | logreg_lag1_to_lag5_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| close_minus_low | Price geometry / candle structure | -0.4 | -0.9 | 5 | 2 | 1.253 | 3.147 |
| price_upper_limit | Price limits | 0.9 | NA | 5 | 5 | 0.08371 | 1 |
| close_location | Price geometry / candle structure | 0.2 | -0.5 | 5 | 5 | 1.109 | 1.293 |
| distance_low | Price limits | 0.1 | -0.9 | 5 | 5 | 0.7015 | 1.054 |
| close_minus_open | Price geometry / candle structure | -0.3 | 0.3 | 5 | 5 | 1.69 | 0.6153 |
| distance_up | Price limits | -0.2 | 0.9 | 5 | 5 | 0.9125 | 0.9627 |
| gap | Gaps | -0.7 | 0.5 | 5 | 5 | 1.642 | 0.455 |
| price_lower_limit | Price limits | 0 | NA | 5 | 5 | 0.5021 | 1 |
| prev_day_close | Price limits | 0.7 | NA | 5 | 5 | 0.1228 | 1 |
| log_volume | Liquidity / volume | -0.6 | -0.9 | 3 | 3 | 1.566 | 2.227 |
| log_returns | Volatility / realized variation | -0.6 | 0.9 | 2 | 5 | 2.293 | 0.45 |
| amihud | Liquidity / volume | -0.7 | -0.7 | 2 | 2 | 3.246 | 3.276 |
| abs_log_returns | Volatility / realized variation | -0.9 | -1 | 1 | 3 | 16.1 | 2.215 |
| bv | Volatility / realized variation | -1 | -0.5 | 1 | 5 | 12.54 | 1.517 |
| high_minus_close | Price geometry / candle structure | -0.9 | -0.8 | 1 | 3 | 6.154 | 2.289 |
| range | Price geometry / candle structure | -0.9 | -0.9 | 1 | 1 | 8.12 | 2.79 |
| rv | Volatility / realized variation | -0.7 | 0.1 | 1 | 5 | 11.99 | 0.6984 |
| nonzero_volume | Liquidity / volume | NA | NA | NA | NA | NA | NA |

## 12. Nonlinear vs linear effects

The typology table separates:

1. Both models agree.
2. CatBoost-only nonlinear predictors.
3. Logreg-only linear predictors.
4. Directionally unstable predictors.
5. Redundant predictors.
6. Asset-specific predictors.
7. Fold-unstable predictors.

Features where both models agree:

| feature | family | cpi_abs_mean | log_odds_1sd_abs_mean | direction_stability | divergence_reason |
| --- | --- | --- | --- | --- | --- |
| hour | Time-of-day | 0.01082 | 0.4586 | 0.8125 | high CatBoost CPI, high abs logreg effect, and stable logreg direction |
| log_volume_lag3 | Liquidity / volume | 0.0004644 | 0.3556 | 0.7812 | high CatBoost CPI, high abs logreg effect, and stable logreg direction |
| range_lag1 | Price geometry / candle structure | 0.0002894 | 0.21 | 0.9844 | high CatBoost CPI, high abs logreg effect, and stable logreg direction |
| log_volume_lag1 | Liquidity / volume | 0.0002757 | 0.5149 | 0.8281 | high CatBoost CPI, high abs logreg effect, and stable logreg direction |

CatBoost-only predictors:

| feature | family | cpi_abs_mean | log_odds_1sd_abs_mean | positive_cpi_share | divergence_reason |
| --- | --- | --- | --- | --- | --- |
| bv_ewma26 | EWMA / MACD | 0.01141 | 1.188e-09 | 0.9375 | high conditional predictive relevance with weaker linear odds effect |
| bv_ewma12 | EWMA / MACD | 0.004442 | 1.564e-09 | 0.9062 | high conditional predictive relevance with weaker linear odds effect |
| bv_lag1 | Volatility / realized variation | 0.004389 | 5.153e-09 | 0.9219 | high conditional predictive relevance with weaker linear odds effect |
| g | Oscillators / RSI | 0.004109 | 0.0002938 | 0.8906 | high conditional predictive relevance with weaker linear odds effect |
| d | Oscillators / RSI | 0.002932 | 0.0001109 | 0.8594 | high conditional predictive relevance with weaker linear odds effect |
| abs_log_returns_lag1 | Volatility / realized variation | 0.002882 | 0.0001403 | 0.7812 | high conditional predictive relevance with weaker linear odds effect |
| rv_lag1 | Volatility / realized variation | 0.002676 | 1.095e-08 | 0.7969 | high conditional predictive relevance with weaker linear odds effect |
| macd_bv | EWMA / MACD | 0.001406 | 1.529e-10 | 0.6875 | high conditional predictive relevance with weaker linear odds effect |
| amihud_lag1 | Liquidity / volume | 0.001349 | 3.988e-14 | 0.7188 | high conditional predictive relevance with weaker linear odds effect |
| bv_std | Volatility / realized variation | 0.001308 | 1.987e-09 | 0.7031 | high conditional predictive relevance with weaker linear odds effect |
| historical_bv_quantile_99 | Historical extremes | 0.0009533 | 7.466e-09 | 0.4375 | high conditional predictive relevance with weaker linear odds effect |
| signal_bv | EWMA / MACD | 0.0008369 | 6.661e-11 | 0.6094 | high conditional predictive relevance with weaker linear odds effect |
| amihud_lag2 | Liquidity / volume | 0.0007325 | 2.093e-14 | 0.5156 | high conditional predictive relevance with weaker linear odds effect |
| bv_lag2 | Volatility / realized variation | 0.0007065 | 3.295e-09 | 0.7188 | high conditional predictive relevance with weaker linear odds effect |
| log_returns_lag1 | Volatility / realized variation | 0.0004816 | 5.66e-05 | 0.5 | high conditional predictive relevance with weaker linear odds effect |

Logreg-only predictors:

| feature | family | cpi_abs_mean | log_odds_1sd_abs_mean | direction_stability | log_odds_1sd_mean | divergence_reason |
| --- | --- | --- | --- | --- | --- | --- |
| high_max_last14 | Oscillators / RSI | 1.142e-05 | 5.856 | 0.8281 | 5.739 | large signed linear effect but lower conditional CPI |
| low_min_last14 | Oscillators / RSI | 8.968e-06 | 4.694 | 0.875 | -4.115 | large signed linear effect but lower conditional CPI |
| upper_bollinger_bound | Bollinger / range position | 6.193e-08 | 3.587 | 0.5312 | 0.0239 | large signed linear effect but lower conditional CPI |
| lower_bollinger_bound | Bollinger / range position | 5.845e-07 | 3.021 | 0.5938 | -0.1171 | large signed linear effect but lower conditional CPI |
| close_ewma26 | EWMA / MACD | 5.079e-07 | 2.405 | 0.7969 | -1.956 | large signed linear effect but lower conditional CPI |
| rsi_10 | Oscillators / RSI | 6.919e-05 | 1.295 | 0.5156 | 0.1525 | large signed linear effect but lower conditional CPI |
| rsi_5 | Oscillators / RSI | 8.61e-05 | 0.9332 | 0.625 | 0.4611 | large signed linear effect but lower conditional CPI |
| slow_k14 | Oscillators / RSI | 0.0001525 | 0.8547 | 0.6562 | 0.4394 | large signed linear effect but lower conditional CPI |
| rs_10 | Oscillators / RSI | 0.0001405 | 0.8113 | 0.7344 | -0.4193 | large signed linear effect but lower conditional CPI |
| close_ewma12 | EWMA / MACD | 2.753e-08 | 0.798 | 0.5312 | -0.05218 | large signed linear effect but lower conditional CPI |
| k_14 | Oscillators / RSI | 7.915e-05 | 0.7218 | 0.6406 | -0.436 | large signed linear effect but lower conditional CPI |
| zero__returns_frac_10 | Liquidity / volume | 0.0001337 | 0.4443 | 0.9375 | -0.4318 | large signed linear effect but lower conditional CPI |
| zero__returns_frac_3 | Liquidity / volume | 7.091e-05 | 0.3203 | 0.6562 | -0.04124 | large signed linear effect but lower conditional CPI |
| cp_last_10 | Recent structural breaks | 0.0002001 | 0.3155 | 0.9062 | -0.3006 | large signed linear effect but lower conditional CPI |
| close_location_lag1 | Price geometry / candle structure | 9.396e-05 | 0.2539 | 0.625 | -0.06201 | large signed linear effect but lower conditional CPI |

Directionally unstable predictors:

| feature | family | cpi_abs_mean | log_odds_1sd_abs_mean | direction_stability | positive_share | divergence_reason |
| --- | --- | --- | --- | --- | --- | --- |
| minute | Time-of-day | 0.00124 | 0.2395 | 0.5156 | 0.4844 | importance is nontrivial, but logreg sign is unstable |
| rs_5 | Oscillators / RSI | 0.0003172 | 3.516 | 0.5469 | 0.5469 | importance is nontrivial, but logreg sign is unstable |

## 13. Correlated feature bundles and redundancy

Feature bundles are inferred from similarity of importance profiles across datasets/folds, and from sampled feature-value correlations when source feature values are available. This avoids treating correlated proxies as independent discoveries. Clustered heatmap: `outputs/figures/13_clustered_feature_similarity.png`.

Qualitatively, redundancy is expected among volatility features, breach indicators, volume/liquidity proxies, oscillator variables, and lagged versions of the same base signal. Low conditional CPI with moderate logreg coefficient is consistent with redundancy: the linear partial effect exists, but CatBoost can recover the same information from correlated neighbours.

## 14. Most robust predictors

The robust score is a summary index, not a statistical truth. It combines normalized median CatBoost CPI, normalized median abs logreg effect, top-k frequency, sign stability, dataset coverage, and a fold instability penalty.

| feature | family | robust_score | cpi_abs_mean | log_odds_1sd_abs_mean | direction_stability | divergence_type |
| --- | --- | --- | --- | --- | --- | --- |
| bv_ewma26 | EWMA / MACD | 1.784 | 0.01141 | 1.188e-09 | 0.9688 | CatBoost-only nonlinear predictor |
| hour | Time-of-day | 1.696 | 0.01082 | 0.4586 | 0.8125 | Both models agree |
| low_min_last14 | Oscillators / RSI | 1.64 | 8.968e-06 | 4.694 | 0.875 | Logreg-only linear predictor |
| high_max_last14 | Oscillators / RSI | 1.635 | 1.142e-05 | 5.856 | 0.8281 | Logreg-only linear predictor |
| bv_lag1 | Volatility / realized variation | 1.228 | 0.004389 | 5.153e-09 | 0.9844 | CatBoost-only nonlinear predictor |
| lower_bollinger_bound | Bollinger / range position | 1.199 | 5.845e-07 | 3.021 | 0.5938 | Logreg-only linear predictor |
| upper_bollinger_bound | Bollinger / range position | 1.152 | 6.193e-08 | 3.587 | 0.5312 | Logreg-only linear predictor |
| bv_ewma12 | EWMA / MACD | 1.118 | 0.004442 | 1.564e-09 | 0.9688 | CatBoost-only nonlinear predictor |
| g | Oscillators / RSI | 1.036 | 0.004109 | 0.0002938 | 0.9688 | CatBoost-only nonlinear predictor |
| close_ewma26 | EWMA / MACD | 0.9635 | 5.079e-07 | 2.405 | 0.7969 | Logreg-only linear predictor |
| d | Oscillators / RSI | 0.852 | 0.002932 | 0.0001109 | 0.9219 | CatBoost-only nonlinear predictor |
| rv_lag1 | Volatility / realized variation | 0.8202 | 0.002676 | 1.095e-08 | 0.9688 | CatBoost-only nonlinear predictor |
| abs_log_returns_lag1 | Volatility / realized variation | 0.7905 | 0.002882 | 0.0001403 | 0.9219 | CatBoost-only nonlinear predictor |
| rsi_10 | Oscillators / RSI | 0.6521 | 6.919e-05 | 1.295 | 0.5156 | Logreg-only linear predictor |
| rsi_5 | Oscillators / RSI | 0.6241 | 8.61e-05 | 0.9332 | 0.625 | Logreg-only linear predictor |
| close_ewma12 | EWMA / MACD | 0.6197 | 2.753e-08 | 0.798 | 0.5312 | Logreg-only linear predictor |
| slow_k14 | Oscillators / RSI | 0.6193 | 0.0001525 | 0.8547 | 0.6562 | Logreg-only linear predictor |
| rs_5 | Oscillators / RSI | 0.6159 | 0.0003172 | 3.516 | 0.5469 | Directionally unstable predictor |
| log_volume_lag1 | Liquidity / volume | 0.6046 | 0.0002757 | 0.5149 | 0.8281 | Both models agree |
| rs_10 | Oscillators / RSI | 0.597 | 0.0001405 | 0.8113 | 0.7344 | Logreg-only linear predictor |

## 15. CatBoost-only predictors

CatBoost-only predictors have high conditional predictive relevance and weaker Logistic Regression effect. These are candidates for nonlinear effects, threshold effects, interactions, or model-specific use of correlated proxies. They should not be interpreted as causal nonlinear mechanisms without additional validation.

## 16. Logreg-only predictors

Logreg-only predictors have high signed linear effect but weak conditional CPI. This can happen when a feature is linearly aligned with the target but redundant after conditional replacement, or when CatBoost prefers a correlated nonlinear proxy.

## 17. Unstable / suspicious predictors

Suspicious predictors include high-magnitude but sign-unstable logreg features, features with positive CPI only in a minority of folds, and features whose rank is driven by a small number of datasets. These are useful diagnostic markers but weak candidates for stable economic interpretation.

## 18. Economic interpretation

The guiding hypothesis is that next-minute structural break prediction is closer to local regime-state recognition than to price-direction prediction. The empirical checks in this report look for concentration around recent instability, volatility extremes, threshold breaches, gap/discrete information arrival, intraday seasonality, liquidity/volume stress, and short-memory momentum/exhaustion. The feature-family tables and lag profiles are the main evidence for or against this hypothesis.

The report avoids causal claims: feature importance is predictive, conditional on the model, data split, engineered features, and replacement/sign-estimation procedure.

## 19. Literature-based discussion

The CPI interpretation follows Watson & Wright: conditional replacement targets unique predictive contribution under feature dependence. This is closer to conditional independence testing than naive permutation importance. Fisher, Rudin & Dominici motivate model reliance and the distinction between predictive reliance and causal importance. Molnar/Casalicchio/Bischl and Hooker/Mentch/Zhou are especially relevant because dependent features can make unconditional permutation importance extrapolate into unrealistic regions.

Financially, realized volatility and bipower variation connect the feature set to high-frequency volatility/jump measurement. Barndorff-Nielsen & Shephard motivate bipower variation as a way to distinguish continuous variation from jumps. Andersen/Bollerslev/Diebold/Labys motivate realized volatility as a core state variable. Hawkes-type and mutually exciting jump-process literature motivates self-excitation and clustering of jump/break risk. Intraday seasonality literature motivates `hour`/`minute`, volume and volatility U-shapes.

Bibliography:


1. Watson, D. S., & Wright, M. N. (2021). Testing conditional independence in supervised learning algorithms. *Machine Learning*, 110, 2107-2129. DOI: 10.1007/s10994-021-06030-6; arXiv: https://arxiv.org/abs/1901.09917.
2. Fisher, A., Rudin, C., & Dominici, F. (2019). All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously. *Journal of Machine Learning Research*, 20(177), 1-81. https://jmlr.org/papers/v20/18-760.html.
3. Molnar, C., Casalicchio, G., & Bischl, B. (2020). Interpretable Machine Learning: A Brief History, State-of-the-Art and Challenges. *ECML PKDD Workshops*, CCIS 1323, 417-431. DOI: 10.1007/978-3-030-65965-3_28.
4. Hooker, G., Mentch, L., & Zhou, S. (2021). Unrestricted permutation forces extrapolation: variable importance requires at least one more model, or there is no free variable importance. *Statistics and Computing*, 31, 82. DOI: 10.1007/s11222-021-10057-z.
5. Barndorff-Nielsen, O. E., & Shephard, N. (2004). Power and bipower variation with stochastic volatility and jumps. *Journal of Financial Econometrics*, 2(1), 1-37. DOI: 10.1093/jjfinec/nbh001.
6. Andersen, T. G., Bollerslev, T., Diebold, F. X., & Labys, P. (2003). Modeling and forecasting realized volatility. *Econometrica*, 71(2), 579-625. DOI: 10.1111/1468-0262.00418.
7. Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika*, 58(1), 83-90. DOI: 10.2307/2334319.
8. Ait-Sahalia, Y., Cacho-Diaz, J., & Laeven, R. J. A. (2015). Modeling financial contagion using mutually exciting jump processes. *Journal of Financial Economics*, 117(3), 585-606. DOI: 10.1016/j.jfineco.2015.03.002.
9. Wood, R. A., McInish, T. H., & Ord, J. K. (1985). An investigation of transactions data for NYSE stocks. *The Journal of Finance*, 40(3), 723-739. DOI: 10.1111/j.1540-6261.1985.tb04996.x.
10. Dacorogna, M. M., Gençay, R., Müller, U., Olsen, R. B., & Pictet, O. V. (2001). *An Introduction to High-Frequency Finance*. Academic Press.


## 20. Limitations

- Could not read catboost_cpi_errors: EmptyDataError: No columns to parse from file
- Logistic Regression p-values/adjusted p-values are not present in the available tables.

Additional methodological limitations:

- CPI depends on the quality of the conditional replacement model.
- CPI is measured in log loss units and is not a signed price effect.
- Logistic Regression signs can be unstable under multicollinearity and regime shifts.
- The robust score is a descriptive index, not a p-value or causal ranking.
- Dataset-level conclusions depend on the 16 available stocks and the chosen folds.
- Statistical significance and predictive importance are not the same object.

## 21. Conclusions

The correct comparison is not “which model is right,” but where their evidence aligns. Individual feature agreement measures exact proxy agreement; feature-family agreement measures economic-mechanism agreement. Stable predictors are those that survive dataset, fold, rank, sign, and family-level checks.

## 22. Appendix

### Exact column mapping

| table | role | matched_column |
| --- | --- | --- |
| catboost_cpi_summary | feature | feature |
| catboost_cpi_summary | dataset | None |
| catboost_cpi_summary | fold | None |
| catboost_cpi_summary | catboost_cpi | cpi_mean |
| catboost_cpi_summary | catboost_cpi_abs | cpi_abs_mean |
| catboost_cpi_summary | catboost_cpi_rank | cpi_mean |
| catboost_cpi_summary | catboost_se | se_weighted |
| catboost_cpi_summary | catboost_p_value | p_value_one_sided_median |
| catboost_cpi_summary | catboost_positive_share | positive_cpi_share |
| catboost_cpi_summary | logreg_coef | None |
| catboost_cpi_summary | logreg_odds_ratio | None |
| catboost_cpi_summary | logreg_log_odds_1sd | None |
| catboost_cpi_summary | logreg_abs_effect | cpi_abs_mean |
| catboost_cpi_summary | logreg_rank | None |
| catboost_cpi_summary | logreg_positive_share | None |
| catboost_cpi_summary | adjusted_p_value | cpi_mean |
| catboost_cpi_by_fold | feature | feature |
| catboost_cpi_by_fold | dataset | df_index |
| catboost_cpi_by_fold | fold | fold |
| catboost_cpi_by_fold | catboost_cpi | cpi |
| catboost_cpi_by_fold | catboost_cpi_abs | cpi |
| catboost_cpi_by_fold | catboost_cpi_rank | cpi |
| catboost_cpi_by_fold | catboost_se | se |
| catboost_cpi_by_fold | catboost_p_value | p_value_one_sided |
| catboost_cpi_by_fold | catboost_positive_share | None |
| catboost_cpi_by_fold | logreg_coef | None |
| catboost_cpi_by_fold | logreg_odds_ratio | None |
| catboost_cpi_by_fold | logreg_log_odds_1sd | None |
| catboost_cpi_by_fold | logreg_abs_effect | None |
| catboost_cpi_by_fold | logreg_rank | None |
| catboost_cpi_by_fold | logreg_positive_share | None |
| catboost_cpi_by_fold | adjusted_p_value | cpi |
| catboost_cpi_errors | feature | None |
| catboost_cpi_errors | dataset | None |
| catboost_cpi_errors | fold | None |
| catboost_cpi_errors | catboost_cpi | None |
| catboost_cpi_errors | catboost_cpi_abs | None |
| catboost_cpi_errors | catboost_cpi_rank | None |
| catboost_cpi_errors | catboost_se | None |
| catboost_cpi_errors | catboost_p_value | None |
| catboost_cpi_errors | catboost_positive_share | None |
| catboost_cpi_errors | logreg_coef | None |
| catboost_cpi_errors | logreg_odds_ratio | None |
| catboost_cpi_errors | logreg_log_odds_1sd | None |
| catboost_cpi_errors | logreg_abs_effect | None |
| catboost_cpi_errors | logreg_rank | None |
| catboost_cpi_errors | logreg_positive_share | None |
| catboost_cpi_errors | adjusted_p_value | None |
| catboost_cpi_signed_extremes | feature | feature |
| catboost_cpi_signed_extremes | dataset | None |
| catboost_cpi_signed_extremes | fold | None |
| catboost_cpi_signed_extremes | catboost_cpi | cpi_mean |
| catboost_cpi_signed_extremes | catboost_cpi_abs | cpi_abs_mean |
| catboost_cpi_signed_extremes | catboost_cpi_rank | cpi_mean |
| catboost_cpi_signed_extremes | catboost_se | se_weighted |
| catboost_cpi_signed_extremes | catboost_p_value | p_value_one_sided_median |
| catboost_cpi_signed_extremes | catboost_positive_share | positive_cpi_share |
| catboost_cpi_signed_extremes | logreg_coef | None |
| catboost_cpi_signed_extremes | logreg_odds_ratio | None |
| catboost_cpi_signed_extremes | logreg_log_odds_1sd | None |
| catboost_cpi_signed_extremes | logreg_abs_effect | cpi_abs_mean |
| catboost_cpi_signed_extremes | logreg_rank | None |
| catboost_cpi_signed_extremes | logreg_positive_share | None |
| catboost_cpi_signed_extremes | adjusted_p_value | cpi_mean |
| ranked_joint | feature | feature |
| ranked_joint | dataset | None |
| ranked_joint | fold | None |
| ranked_joint | catboost_cpi | cpi_mean |
| ranked_joint | catboost_cpi_abs | cpi_mean |
| ranked_joint | catboost_cpi_rank | rank_cpi_abs |
| ranked_joint | catboost_se | None |
| ranked_joint | catboost_p_value | p_value_one_sided_median |
| ranked_joint | catboost_positive_share | positive_cpi_share |
| ranked_joint | logreg_coef | None |
| ranked_joint | logreg_odds_ratio | None |
| ranked_joint | logreg_log_odds_1sd | log_odds_1sd_mean |
| ranked_joint | logreg_abs_effect | log_odds_1sd_abs_mean_rank_logreg_abs |
| ranked_joint | logreg_rank | rank_logreg_abs |
| ranked_joint | logreg_positive_share | None |
| ranked_joint | adjusted_p_value | cpi_mean |

_Показаны первые 80 строк из 112._

### Multiple testing and significance

| feature | family | cpi_mean | cpi_abs_mean | p_value_one_sided_median | raw_p_lt_005 | holm_p | bh_fdr_p | holm_p_lt_005 | bh_fdr_p_lt_005 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bv_ewma26 | EWMA / MACD | 0.0114 | 0.01141 | 1.924e-05 | 1 | 0.00279 | 0.00279 | 1 | 1 |
| hour | Time-of-day | 0.01064 | 0.01082 | 0.002521 | 1 | 0.3605 | 0.1058 | 0 | 0 |
| bv_ewma12 | EWMA / MACD | 0.004323 | 0.004442 | 0.0007777 | 1 | 0.112 | 0.05638 | 0 | 0 |
| bv_lag1 | Volatility / realized variation | 0.00431 | 0.004389 | 0.002918 | 1 | 0.4144 | 0.1058 | 0 | 0 |
| g | Oscillators / RSI | 0.004089 | 0.004109 | 0.01841 | 1 | 1 | 0.5338 | 0 | 0 |
| d | Oscillators / RSI | 0.002838 | 0.002932 | 0.04082 | 1 | 1 | 0.7399 | 0 | 0 |
| abs_log_returns_lag1 | Volatility / realized variation | 0.002163 | 0.002882 | 0.02891 | 1 | 1 | 0.6403 | 0 | 0 |
| rv_lag1 | Volatility / realized variation | 0.002245 | 0.002676 | 0.03091 | 1 | 1 | 0.6403 | 0 | 0 |
| macd_bv | EWMA / MACD | 0.0007332 | 0.001406 | 0.2938 | 0 | 1 | 1 | 0 | 0 |
| amihud_lag1 | Liquidity / volume | 0.001115 | 0.001349 | 0.1857 | 0 | 1 | 1 | 0 | 0 |
| bv_std | Volatility / realized variation | 0.0008281 | 0.001308 | 0.1502 | 0 | 1 | 1 | 0 | 0 |
| minute | Time-of-day | 0.00107 | 0.00124 | 0.2265 | 0 | 1 | 1 | 0 | 0 |
| historical_bv_quantile_99 | Historical extremes | 0.0001647 | 0.0009533 | 0.5764 | 0 | 1 | 1 | 0 | 0 |
| signal_bv | EWMA / MACD | 0.0002625 | 0.0008369 | 0.2543 | 0 | 1 | 1 | 0 | 0 |
| amihud_lag2 | Liquidity / volume | 0.0002193 | 0.0007325 | 0.4862 | 0 | 1 | 1 | 0 | 0 |
| bv_lag2 | Volatility / realized variation | 0.0005278 | 0.0007065 | 0.1662 | 0 | 1 | 1 | 0 | 0 |
| log_returns_lag1 | Volatility / realized variation | 0.0001486 | 0.0004816 | 0.488 | 0 | 1 | 1 | 0 | 0 |
| log_volume_lag3 | Liquidity / volume | -0.000162 | 0.0004644 | 0.4647 | 0 | 1 | 1 | 0 | 0 |
| bv_lag3 | Volatility / realized variation | 0.0002679 | 0.0004603 | 0.2462 | 0 | 1 | 1 | 0 | 0 |
| historical_bv_quantile_999 | Historical extremes | 0.0001879 | 0.0004281 | 0.422 | 0 | 1 | 1 | 0 | 0 |
| bv_lag4 | Volatility / realized variation | -2.018e-05 | 0.0004248 | 0.3607 | 0 | 1 | 1 | 0 | 0 |
| amihud_lag5 | Liquidity / volume | 0.0001588 | 0.0004155 | 0.5318 | 0 | 1 | 1 | 0 | 0 |
| bollinger_width | Bollinger / range position | 0.000195 | 0.0003918 | 0.3459 | 0 | 1 | 1 | 0 | 0 |
| amihud_lag3 | Liquidity / volume | 2.072e-06 | 0.0003748 | 0.5451 | 0 | 1 | 1 | 0 | 0 |
| mom_10 | Momentum / acceleration | -0.000211 | 0.0003653 | 0.6092 | 0 | 1 | 1 | 0 | 0 |
| acc_2_5 | Momentum / acceleration | -0.0002524 | 0.0003533 | 0.7879 | 0 | 1 | 1 | 0 | 0 |
| bv_lag5 | Volatility / realized variation | 0.0002058 | 0.0003501 | 0.1697 | 0 | 1 | 1 | 0 | 0 |
| mom_2 | Momentum / acceleration | -0.0001207 | 0.0003422 | 0.6574 | 0 | 1 | 1 | 0 | 0 |
| abs_log_returns_lag3 | Volatility / realized variation | 0.0001421 | 0.0003397 | 0.3448 | 0 | 1 | 1 | 0 | 0 |
| rv_lag3 | Volatility / realized variation | 3.343e-05 | 0.0003295 | 0.4453 | 0 | 1 | 1 | 0 | 0 |

_Показаны первые 30 строк из 145._

### Saved figures

- `outputs/figures/01_top20_catboost_cpi.png`
- `outputs/figures/02_top20_logreg_effect.png`
- `outputs/figures/03_rank_scatter.png`
- `outputs/figures/04_cpi_vs_logreg_effect.png`
- `outputs/figures/05_topk_overlap_curve.png`
- `outputs/figures/06_dataset_agreement_heatmap.png`
- `outputs/figures/06b_dataset_agreement_distribution.png`
- `outputs/figures/07_fold_rank_stability_heatmap.png`
- `outputs/figures/08_family_importance_comparison.png`
- `outputs/figures/09_lag_decay_profiles.png`
- `outputs/figures/10_logreg_sign_stability.png`
- `outputs/figures/11_catboost_fold_stability_top_features.png`
- `outputs/figures/12_typology_quadrants.png`
- `outputs/figures/13_clustered_feature_similarity.png`
- `outputs/figures/14_robust_score_top_features.png`
- `outputs/figures/15_family_difference_by_dataset.png`

### Reproducibility details

- Script: `run_feature_importance_research.py`
- Output directory: `outputs`
- Tables: `outputs/tables/*.csv`
- Figures: `outputs/figures/*.png` and `outputs/figures/*.pdf`
- JSON summary: `outputs/analysis_summary.json`
- PDF report: `outputs/feature_importance_catboost_logreg_report.pdf`
