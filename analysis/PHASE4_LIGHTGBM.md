# Phase 4 — LightGBM development and validation

Scripts: `lgbm_lib.py`, `16`–`21`. Outputs: `results_lgbm_*.csv/json`, `results_quote_signal.csv`. Earlier phases are unchanged; script 16 asserts that the benchmark still scores 49.91 (clean) / 102.24 (all rows).

## Summary
| Candidate | Clean MAE mean | Worst | All-row MAE | Status |
|---|---|---|---|---|
| Linear benchmark (frozen trend + binary flag) | 49.91 | 53.75 | 102.24 | reference |
| F: nested selection | 62.41 | 173.16 | 114.62 | **failed** (selected `quote_signal`) |
| F2: nested selection without `quote_signal` | 37.40 | 53.84 | 89.90 | meets all criteria, amendment is post hoc |

## Methodology
- Six 2-month windows, Apr–May to Sep–Oct; each trains only on earlier rows. Windows overlap.
- Flagged rows are removed from training only (rule fitted per window). Every model is scored on identical test rows; "clean" rows use the training-fitted rule.
- Deterministic LightGBM (seed 42, no row or column subsampling). No shuffling of time.
- **Nested selection (F, F2):** for each window, the last two months before it form an inner validation set. On it, in order: (1) time handling and calendar feature, (2) greedy extra features kept only if ≥0.5% better, (3) one of eight settings. The window's prices are used once, for scoring.

## Feature engineering
Base: distance, log distance, |weight|, reefer, flatbed, coordinates, market_index.

| Candidate | Definition |
|---|---|
| quarter_end | 1 (binary) or day/days-in-month (ramp) in Mar, Jun, Sep, Dec |
| day_number | raw date; trees hold the last value beyond training |
| pickup/delivery city | categorical; unseen city = missing |
| lane_history | lane's mean linear-model residual, strictly earlier dates for training rows; training data only for test rows |
| daily_market_index | mean over all loads of that date (features only; assumes the day's loads are known together) |
| weekday, day of month | calendar |
| quote_signal | removed, see below |

Time handling: **none**; **raw** (day_number); **detrend** (a linear model's trend slope is removed from the target and the level held at the cutoff); **hybrid** (the linear model predicts with the trend frozen; trees learn its residuals).

## `quote_signal` is unsafe
| Months | Correlation with actual rate per mile |
|---|---|
| Jan, Feb, Mar, Jun, Sep | +0.996 to +0.997 |
| Apr, May, Jul, Oct | −0.993 to −0.994 |
| Aug | −0.02 |
| Nov, Dec (correlation with feature-expected rate, no prices exist) | 0.00, −0.01 |

It tracks the actual price more closely than the price expected from features (distance-adjusted: 0.98–0.99 vs 0.91–0.93), which suggests it is partly derived from the target. Its direction changes by month and it is uninformative in the months to be predicted. A model trained on January–March used it and scored $173 on April–May. It is excluded. The linear benchmark never used it.

**Corrections to earlier work:** Phase 1–2 called `quote_signal` weak; pooled correlations cancel because of the sign flips. The Phase 2 untuned LightGBM diagnostic used this column, so those LightGBM numbers are not reliable.

## Hyperparameters
| Name | Leaves | Depth | Learning rate | Trees | Min child | L2 |
|---|---|---|---|---|---|---|
| base | 15 | 5 | 0.03 | 800 | 50 | 1 |
| tiny_reg | 7 | 3 | 0.03 | 800 | 100 | 5 |
| shallow_long | 7 | 3 | 0.05 | 1500 | 50 | 1 |
| medium | 31 | 6 | 0.03 | 800 | 50 | 1 |
| medium_reg | 31 | 6 | 0.03 | 800 | 100 | 5 |
| large | 63 | none | 0.03 | 800 | 20 | 0 |
| fewer_trees | 15 | 5 | 0.03 | 400 | 50 | 1 |
| more_trees | 15 | 5 | 0.03 | 1600 | 50 | 1 |

## Experiments A–E (fixed `base` settings, clean MAE)
| Model | Apr–May | May–Jun | Jun–Jul | Jul–Aug | Aug–Sep | Sep–Oct | Mean | Worst |
|---|---|---|---|---|---|---|---|---|
| A: linear benchmark | 46.6 | 53.7 | 50.1 | 47.6 | 48.2 | 53.2 | 49.9 | 53.7 |
| B: LightGBM, baseline features | 47.7 | 63.2 | 63.0 | 52.6 | 96.6 | 106.2 | 71.5 | 106.2 |
| C: raw day_number | 63.0 | 60.7 | 52.6 | 109.6 | 50.3 | 57.0 | 65.5 | 109.6 |
| C: detrend | 52.4 | 56.6 | 49.9 | 71.6 | 48.4 | 54.3 | 55.5 | 71.6 |
| C: hybrid | 57.3 | 53.4 | 47.5 | 71.1 | 46.4 | 53.0 | 54.8 | 71.1 |
| D: detrend + binary | 44.3 | 48.4 | 43.7 | 39.9 | 40.9 | 47.3 | 44.1 | 48.4 |
| D: hybrid + binary | 38.1 | 41.4 | 40.1 | 38.1 | 38.4 | 46.3 | 40.4 | 46.3 |
| E: detrend + ramp | 67.8 | 51.1 | 43.0 | 36.0 | 34.8 | 42.5 | 45.9 | 67.8 |
| E: hybrid + ramp | 44.9 | 39.6 | 35.8 | 33.8 | 32.2 | 40.4 | 37.8 | 44.9 |
| F2: nested selection | 37.6 | 53.8 | 33.7 | 30.9 | 29.8 | 38.5 | 37.4 | 53.8 |

A–E are a fixed grid: choosing the best cell from it uses the test windows, so only F2 is a selection estimate.

### Other metrics (six-window means)
| Model | Clean MAE | Clean RMSE | Clean bias % | All MAE | All RMSE | All median bias % |
|---|---|---|---|---|---|---|
| Linear benchmark | 49.91 | 72.18 | −0.17 | 102.24 | 617.27 | −0.21 |
| detrend + binary | 44.07 | 64.21 | −0.36 | 96.46 | 616.65 | −0.38 |
| hybrid + binary | 40.40 | 59.35 | −0.09 | 92.83 | 615.53 | −0.09 |
| hybrid + ramp | 37.78 | 54.44 | −0.50 | 90.24 | 615.68 | −0.51 |
| F2 | 37.40 | 55.02 | −0.31 | 89.90 | 615.74 | −0.30 |

### F2 choices per window
| Window | Time | Calendar | Extras | Settings |
|---|---|---|---|---|
| Apr–May | hybrid | binary | lane | tiny_reg |
| May–Jun | hybrid | none | lane, daily MI | more_trees |
| Jun–Jul | hybrid | binary | lane, day of month, daily MI | fewer_trees |
| Jul–Aug | hybrid | ramp | lane, weekday, daily MI | shallow_long |
| Aug–Sep | hybrid | ramp | lane, day of month | more_trees |
| Sep–Oct | hybrid | ramp | lane | more_trees |

May–Jun chose no calendar feature because its inner training data (Jan–Feb) held no quarter-end.

### F2 minus benchmark (clean MAE, $; 95% interval from resampling days)
Apr–May −8.96 [−10.03, −7.75]; May–Jun +0.10 [−4.39, +4.67]; Jun–Jul −16.36 [−18.35, −14.58]; Jul–Aug −16.73 [−17.66, −15.83]; Aug–Sep −18.41 [−20.36, −16.65]; Sep–Oct −14.70 [−17.44, −11.93].

## Diagnostics
The recipe inspected here (hybrid, ramp, lane, base) was put together after seeing these windows, so its scores are exploratory.

**Quarter-end (recipe):** none 53.4, binary 38.3, ramp 35.4. It genuinely helps.

**Extra features (added one at a time):** lane −2.4, city −1.1, daily MI −0.3, weekday +0.1, day of month +0.5.

**Overfitting:** test/train MAE 1.23 (recipe), 1.29 (F2). The 63-leaf setting reaches 1.59 with no better test score.

**Stability:** across eight settings the recipe's mean is 35.3–36.2 and worst 42.1–43.1. F2's window-to-window spread (std 8.8) is larger than the benchmark's (3.0).

**Feature importance (trees only; permutation on test windows, $ rise in MAE):** lane history 8.4, weight 3.2, delivery longitude 2.3, pickup longitude 2.3, quarter-end 1.9, flatbed 1.8, distance 1.2. market_index is small here because the linear part already carries it. Trees change the linear prediction by 1.4% on average.

**Unseen cities (Sep–Oct):** recipe 41.0 seen → 43.8 unseen; linear 55.3 → 55.6.

**Nov–Dec (features only):** the recipe differs from the benchmark by about 0% on average, ±2% standard deviation, up to ±9% on single loads. Neither can be verified.

## Against the adoption criteria (F2)
| Criterion | Threshold | F2 | Result |
|---|---|---|---|
| Mean clean MAE | ≤ 47.4 | 37.4 | Pass |
| Worst window | ≤ 54.9 | 53.8 | Pass |
| Windows better than benchmark | ≥ 5 of 6 | 5 | Pass |
| Mean bias; worst bias | ≤ 1%; ≤ 2% | 0.31; 1.45 | Pass |
| Test/train | ≤ 1.5 | 1.29 | Pass |

## Recommendation
LightGBM in the hybrid design should replace the linear model **as the working candidate**. It is not yet a final model: no single fixed configuration has been selected.

## Limitations
- Excluding `quote_signal` happened after seeing F fail.
- The windows have been used repeatedly across phases; true error on Nov–Dec is likely higher than shown.
- Quarter-end pattern and ramp shape came from exploratory analysis of all labelled data; December is unobserved.
- Early windows give the nested selection very little data.
- Daily market_index assumes a day's loads are available together.
- The hybrid depends on the linear part's frozen trend; if prices move differently in Nov–Dec, both miss together.
