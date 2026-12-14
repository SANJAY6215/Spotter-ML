# Phase 2 — Validation design and baselines

Setup: chronological split = train 2025-01..08 (38,477 rows), test 2025-09..10 (9,523). Rolling-origin folds test May–Jun, Jul–Aug, Sep–Oct, each trained on all earlier data. "Clean" = test rows not flagged by the outlier rule fitted on that fold's training data. Metrics in $ (MAPE in %). Seed 42. Originals untouched.

## A. Are the suspect labels noise? (04_challenge_claims.py)
Method: two-pass log-linear fit on distance+equipment; flag rate/expected outside 0.7–1.4; 5-fold LightGBM classifier tries to predict the flag from all features.
Result: 677 rows (1.41%); empty ratio bands 0.5–0.8 and 1.4–2.0; classifier AUC 0.507 (high), 0.518 (low).
Interpretation: unpredictable from available features; treat as label noise. This does not prove how the rows were generated.

## B/C. Baselines, random vs chronological (05_baselines_splits.py, results_baselines.csv)
| Model | Split | MAE | RMSE | MAPE | Clean MAE |
|---|---|---|---|---|---|
| Median $/mile | chrono | 256.95 | 684.25 | 11.63 | 203.69 |
| Median $/mile | random | 263.63 | 669.08 | 11.66 | 215.26 |
| Median $/mile by equipment | chrono | 229.10 | 670.66 | 10.49 | 175.10 |
| Median $/mile by equipment | random | 234.92 | 652.65 | 10.53 | 185.95 |
| Linear, raw target | chrono | 160.37 | 645.66 | 9.33 | 105.29 |
| Linear, raw target | random | 143.34 | 610.09 | 8.01 | 92.93 |
| Linear, log target | chrono | 158.05 | 648.40 | 6.80 | 102.86 |
| Linear, log target | random | 110.29 | 604.75 | 4.95 | 59.46 |
| LightGBM default (diagnostic) | chrono | 126.38 | 637.85 | 5.56 | 70.86 |
| LightGBM default (diagnostic) | random | 113.57 | 606.13 | 5.14 | 62.79 |

Interpretation: random split is optimistic for learned models (up to 42% lower clean MAE), not for median baselines. For the linear model the cause is time drift, not day memorisation. Log target improves MAPE strongly. All-row RMSE is dominated by noisy labels and barely separates models.

## D. Label-noise treatment (07, 08)
Linear log target, Sep–Oct clean MAE: all rows 102.86, Huber 103.96, flagged weight 0 102.89 → no material effect.
LightGBM default: all rows 70.86 (RMSE 105.61) → flagged removed from training 54.72 (RMSE 81.56).
Interpretation: effect depends on the model. Filter/robust loss must be applied to training folds only; test rows are never removed from all-row metrics.

## E. market_index and time drift (07, 08; results_market.csv, results_drift_*.csv)
Clean MAE by fold:
| Features added to linear | May–Jun | Jul–Aug | Sep–Oct | Mean |
|---|---|---|---|---|
| neither | 142.3 | 59.8 | 51.8 | 84.6 |
| market_index | 64.5 | 55.2 | 102.9 | 74.2 |
| linear trend | 49.5 | 178.5 | 97.4 | 108.5 |
| market_index + trend | 49.5 | 105.5 | 53.4 | 69.5 |

On all clean data: +0.1 market_index ≈ +1.42% price; +30 days ≈ +0.63%.
Interpretation: the Sep–Oct "no market_index is better" result is two errors cancelling (low index vs upward drift). Both are real; a straight-line trend is unstable (Jul–Aug bias +4.4%). Daily-mean market_index performs about the same as the row value (63.8/55.8/104.0 vs 64.5/55.2/102.9), so the December chart can use it. quote_signal adds almost nothing (107.69 → 107.46 in a linear model).

## F. Unseen cities (09, results_city.csv)
5 random draws of 8 held-out cities; clean MAE on the same Sep–Oct rows:
| Model | seen | unseen |
|---|---|---|
| Median $/mile by equipment | 192.98 | 196.55 |
| Linear, coordinates | 107.33 | 106.20 |
| Linear, city one-hot | 107.95 | 101.06 |
| LightGBM default | 58.36 | 62.14 |
Interpretation: city identity adds little beyond distance/coordinates; flexible models pay a modest penalty (~6%). Limitation: random draws may not mimic the actual 8 (Laredo latitude 25.5 is outside the training range, min 28.4).

## G. Negative weights (09)
|negative| and positive weights: same range (cap 47,500), KS p=0.70 (train), 0.33 (validation). Price slope per 10k lb: positive 2.98% ± 0.03, negative (|w|) 2.61% ± 0.36 — close. Sep–Oct error on negative-weight rows (linear+trend): abs 36.8, missing 55.1, raw 299.1.
Decision: use abs(weight).

## Limitations
- Sep–Oct has been inspected repeatedly; choose models on the three-fold mean, not on it alone.
- No Nov–Dec in training: seasonal behaviour there cannot be validated.
- Outlier thresholds were picked after seeing all data; they sit inside empty bands, so results should not be sensitive to them.
