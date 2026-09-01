# CatBoost CPI fold stability report

Источник: `catboost_cpi_by_fold_0007.csv`.

CPI в `src/prediction/cpi.py` считается как `conditional_logloss - original_logloss`: для каждой фичи условная замена значения повышает или снижает logloss, затем усредняется `delta`. Поэтому ранжирование ниже выполнено по убыванию `cpi`: чем больше CPI, тем выше фича.

Категории фичей перечитаны из текущего `feature_categories.json`. Каждая фича проверена на принадлежность ровно к одной категории срочности (`short_term`/`long_term`) и ровно к одной категории сигнала (`price`/`volatility`/`volume`).

## 1. Согласованность ранжирования по фолдам

Для каждого датасета top-k набор выбран по top-k фичам с наибольшим средним CPI по четырём фолдам. В ячейке указано среднее шести попарных Spearman-корреляций между fold-рэнкингами на выбранном наборе фичей. Колонка `all` использует все 145 фичей.

| dataset | top-5 | top-10 | top-20 | all |
| --- | --- | --- | --- | --- |
| 0 | 0.683 | 0.432 | 0.159 | -0.001 |
| 1 | 0.800 | 0.495 | 0.195 | 0.075 |
| 2 | 0.800 | 0.552 | 0.431 | 0.207 |
| 3 | 0.683 | 0.471 | 0.222 | 0.064 |
| 4 | 0.050 | 0.182 | 0.087 | 0.117 |
| 5 | 0.633 | 0.467 | 0.233 | 0.122 |
| 6 | 0.667 | 0.517 | 0.371 | 0.155 |
| 7 | 0.583 | 0.427 | 0.289 | 0.115 |
| 8 | -0.083 | 0.281 | 0.319 | 0.143 |
| 9 | 0.717 | 0.648 | 0.477 | 0.236 |
| 10 | 0.750 | 0.341 | 0.094 | 0.058 |
| 11 | 0.333 | 0.562 | 0.402 | 0.248 |
| 12 | 0.250 | 0.244 | 0.084 | 0.028 |
| 13 | 0.717 | 0.341 | 0.186 | 0.138 |
| 14 | 0.500 | 0.455 | 0.273 | 0.122 |
| 15 | 0.083 | 0.471 | 0.345 | 0.140 |

## 2. Top-10 фичей по агрегированному CPI

Агрегация выполнена как средний CPI по четырём фолдам внутри датасета.

### Dataset 0

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma12 | 0.026320 | long_term | volatility |
| 2 | bv_ewma26 | 0.020247 | long_term | volatility |
| 3 | hour | 0.004447 | short_term | volatility |
| 4 | signal_bv | 0.004399 | long_term | volatility |
| 5 | close_minus_low_lag2 | 0.004268 | short_term | price |
| 6 | close_minus_low_lag5 | 0.001869 | short_term | price |
| 7 | close_minus_low_lag4 | 0.000854 | short_term | price |
| 8 | zero__returns_frac_5 | 0.000730 | short_term | volatility |
| 9 | tailcount3 | 0.000526 | short_term | volatility |
| 10 | close_location_lag3 | 0.000416 | short_term | price |

### Dataset 1

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.028938 | long_term | volatility |
| 2 | bv_ewma12 | 0.010080 | long_term | volatility |
| 3 | bollinger_width | 0.003658 | long_term | volatility |
| 4 | close_location_lag4 | 0.000687 | short_term | price |
| 5 | zero__returns_frac_3 | 0.000578 | short_term | volatility |
| 6 | mom_5 | 0.000458 | short_term | price |
| 7 | gap_lag4 | 0.000347 | short_term | price |
| 8 | close_minus_low_lag5 | 0.000341 | short_term | price |
| 9 | quantile_99_breach | 0.000331 | short_term | volatility |
| 10 | abs_log_returns_lag3 | 0.000295 | short_term | volatility |

### Dataset 2

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.072759 | long_term | volatility |
| 2 | hour | 0.032795 | short_term | volatility |
| 3 | bv_ewma12 | 0.019063 | long_term | volatility |
| 4 | historical_bv_quantile_99 | 0.001489 | long_term | volatility |
| 5 | zero__returns_frac_5 | 0.001318 | short_term | volatility |
| 6 | mom_2 | 0.000646 | short_term | price |
| 7 | historical_bv_quantile_999 | 0.000598 | long_term | volatility |
| 8 | minute | 0.000581 | short_term | volatility |
| 9 | close_minus_low_lag1 | 0.000536 | short_term | price |
| 10 | gap | 0.000369 | short_term | price |

### Dataset 3

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.007162 | long_term | volatility |
| 2 | bv_ewma12 | 0.006666 | long_term | volatility |
| 3 | acc_2_5 | 0.001779 | short_term | price |
| 4 | tailcount3 | 0.001547 | short_term | volatility |
| 5 | gap | 0.001378 | short_term | price |
| 6 | mom_10 | 0.001373 | long_term | price |
| 7 | zero__returns_frac_5 | 0.001360 | short_term | volatility |
| 8 | minute | 0.000369 | short_term | volatility |
| 9 | close_location_lag2 | 0.000339 | short_term | price |
| 10 | close_location_lag5 | 0.000296 | short_term | price |

### Dataset 4

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | hour | 0.005001 | short_term | volatility |
| 2 | bv_ewma26 | 0.004734 | long_term | volatility |
| 3 | zero__returns_frac_5 | 0.002556 | short_term | volatility |
| 4 | signal_bv | 0.001497 | long_term | volatility |
| 5 | bv_ewma12 | 0.001336 | long_term | volatility |
| 6 | historical_bv_quantile_99 | 0.000917 | long_term | volatility |
| 7 | minute | 0.000440 | short_term | volatility |
| 8 | close_minus_low_lag4 | 0.000227 | short_term | price |
| 9 | mom_2 | 0.000180 | short_term | price |
| 10 | close_minus_low_lag2 | 0.000161 | short_term | price |

### Dataset 5

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.032683 | long_term | volatility |
| 2 | bv_ewma12 | 0.007759 | long_term | volatility |
| 3 | hour | 0.006812 | short_term | volatility |
| 4 | zero__returns_frac_5 | 0.004186 | short_term | volatility |
| 5 | minute | 0.002247 | short_term | volatility |
| 6 | historical_bv_max | 0.001377 | long_term | volatility |
| 7 | historical_bv_quantile_999 | 0.001004 | long_term | volatility |
| 8 | close_location_lag4 | 0.000958 | short_term | price |
| 9 | historical_bv_quantile_99 | 0.000882 | long_term | volatility |
| 10 | close_minus_low_lag4 | 0.000502 | short_term | price |

### Dataset 6

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.053486 | long_term | volatility |
| 2 | hour | 0.011229 | short_term | volatility |
| 3 | bv_ewma12 | 0.010788 | long_term | volatility |
| 4 | minute | 0.000993 | short_term | volatility |
| 5 | acc_5_10 | 0.000960 | long_term | price |
| 6 | mom_5 | 0.000631 | short_term | price |
| 7 | macd_bv | 0.000551 | long_term | volatility |
| 8 | cp_last_10 | 0.000490 | long_term | volatility |
| 9 | gap | 0.000356 | short_term | price |
| 10 | mom_10 | 0.000303 | long_term | price |

### Dataset 7

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.025477 | long_term | volatility |
| 2 | hour | 0.009416 | short_term | volatility |
| 3 | bv_ewma12 | 0.007978 | long_term | volatility |
| 4 | macd_bv | 0.001637 | long_term | volatility |
| 5 | distance_up_lag1 | 0.001022 | short_term | price |
| 6 | gap | 0.000923 | short_term | price |
| 7 | distance_low_lag1 | 0.000651 | short_term | price |
| 8 | quantile_99_breach | 0.000499 | short_term | volatility |
| 9 | historical_abs_log_returns_max | 0.000488 | long_term | volatility |
| 10 | close_minus_low_lag3 | 0.000242 | short_term | price |

### Dataset 8

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.019246 | long_term | volatility |
| 2 | bv_ewma12 | 0.010300 | long_term | volatility |
| 3 | minute | 0.009272 | short_term | volatility |
| 4 | hour | 0.009066 | short_term | volatility |
| 5 | range_lag1 | 0.004853 | short_term | volatility |
| 6 | close_bollinger | 0.004019 | long_term | price |
| 7 | historical_bv_quantile_999 | 0.002823 | long_term | volatility |
| 8 | signal_bv | 0.002649 | long_term | volatility |
| 9 | zero__returns_frac_3 | 0.001558 | short_term | volatility |
| 10 | bollinger_width | 0.001533 | long_term | volatility |

### Dataset 9

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.026863 | long_term | volatility |
| 2 | hour | 0.006118 | short_term | volatility |
| 3 | bv_ewma12 | 0.003885 | long_term | volatility |
| 4 | zero__returns_frac_3 | 0.001164 | short_term | volatility |
| 5 | signal_bv | 0.000925 | long_term | volatility |
| 6 | zero__returns_frac_5 | 0.000814 | short_term | volatility |
| 7 | close_minus_open_lag2 | 0.000316 | short_term | price |
| 8 | cp_last_10 | 0.000257 | long_term | volatility |
| 9 | signal_price | 0.000154 | long_term | price |
| 10 | close_location_lag1 | 0.000139 | short_term | price |

### Dataset 10

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.034260 | long_term | volatility |
| 2 | bv_ewma12 | 0.004669 | long_term | volatility |
| 3 | signal_bv | 0.000578 | long_term | volatility |
| 4 | hour | 0.000349 | short_term | volatility |
| 5 | range_lag3 | 0.000309 | short_term | volatility |
| 6 | zero__returns_frac_5 | 0.000293 | short_term | volatility |
| 7 | minute | 0.000287 | short_term | volatility |
| 8 | bollinger_width | 0.000191 | long_term | volatility |
| 9 | acc_2_5 | 0.000173 | short_term | price |
| 10 | historical_bv_quantile_99 | 0.000167 | long_term | volatility |

### Dataset 11

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.022940 | long_term | volatility |
| 2 | bv_ewma12 | 0.006804 | long_term | volatility |
| 3 | range_lag1 | 0.006308 | short_term | volatility |
| 4 | hour | 0.006068 | short_term | volatility |
| 5 | macd_bv | 0.005045 | long_term | volatility |
| 6 | minute | 0.002623 | short_term | volatility |
| 7 | acc_2_5 | 0.000756 | short_term | price |
| 8 | zero__returns_frac_3 | 0.000416 | short_term | volatility |
| 9 | acc_5_10 | 0.000375 | long_term | price |
| 10 | range_lag3 | 0.000375 | short_term | volatility |

### Dataset 12

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.011395 | long_term | volatility |
| 2 | zero__returns_frac_5 | 0.006658 | short_term | volatility |
| 3 | gap | 0.002768 | short_term | price |
| 4 | bv_ewma12 | 0.002450 | long_term | volatility |
| 5 | acc_5_10 | 0.001145 | long_term | price |
| 6 | bollinger_width | 0.001040 | long_term | volatility |
| 7 | close_minus_low_lag1 | 0.000916 | short_term | price |
| 8 | historical_bv_quantile_999 | 0.000793 | long_term | volatility |
| 9 | historical_bv_quantile_99 | 0.000779 | long_term | volatility |
| 10 | mom_10 | 0.000669 | long_term | price |

### Dataset 13

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.008246 | long_term | volatility |
| 2 | bv_ewma12 | 0.006581 | long_term | volatility |
| 3 | cp_last_10 | 0.001722 | long_term | volatility |
| 4 | acc_2_5 | 0.000602 | short_term | price |
| 5 | macd_bv | 0.000547 | long_term | volatility |
| 6 | minute | 0.000417 | short_term | volatility |
| 7 | hour | 0.000416 | short_term | volatility |
| 8 | close_minus_low_lag1 | 0.000410 | short_term | price |
| 9 | close_minus_low_lag3 | 0.000400 | short_term | price |
| 10 | rsi_10 | 0.000343 | long_term | price |

### Dataset 14

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.052975 | long_term | volatility |
| 2 | signal_bv | 0.014240 | long_term | volatility |
| 3 | bv_ewma12 | 0.008023 | long_term | volatility |
| 4 | close_minus_low_lag2 | 0.005308 | short_term | price |
| 5 | close_minus_low_lag1 | 0.004557 | short_term | price |
| 6 | gap | 0.002763 | short_term | price |
| 7 | zero__returns_frac_3 | 0.001343 | short_term | volatility |
| 8 | tailcount5 | 0.001236 | short_term | volatility |
| 9 | tailcount3 | 0.000908 | short_term | volatility |
| 10 | bollinger_width | 0.000849 | long_term | volatility |

### Dataset 15

| rank | feature | mean_cpi | horizon_category | signal_category |
| --- | --- | --- | --- | --- |
| 1 | bv_ewma26 | 0.017883 | long_term | volatility |
| 2 | bv_ewma12 | 0.015475 | long_term | volatility |
| 3 | macd_bv | 0.006103 | long_term | volatility |
| 4 | hour | 0.005548 | short_term | volatility |
| 5 | close_minus_low_lag4 | 0.004549 | short_term | price |
| 6 | close_location_lag2 | 0.002097 | short_term | price |
| 7 | tailcount5 | 0.001929 | short_term | volatility |
| 8 | zero__returns_frac_3 | 0.001298 | short_term | volatility |
| 9 | gap | 0.001062 | short_term | price |
| 10 | signal_bv | 0.001024 | long_term | volatility |
