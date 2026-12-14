# Phase 3.1 — Gradual quarter-end ramp validation

Scripts: `14_gradual_ramp.py`, `15_ramp_coefficients.py`. Full numbers: `results_ramp.csv`. Earlier results and reports are unchanged; script 14 first reproduces the Phase 3 binary-flag figures exactly.

## Objective
Test whether a gradual quarter-end ramp forecasts better than a binary quarter-end flag.

## Feature
| Version | Value in March, June, September, December | Other months |
|---|---|---|
| Binary flag | 1 | 0 |
| Gradual ramp (primary) | day of month ÷ days in month | 0 |
| Sensitivity: 21-day ramp | rises from 0 to 1 over the last 21 days | 0 |
| Sensitivity: squared ramp | (day ÷ days in month)² | 0 |

Each adds one coefficient. The feature uses only the load date.

## Models
Linear regression on log(rate): distance, log distance, weight, equipment, coordinates, market_index.
- **A:** no time terms.
- **Frozen:** adds a linear trend held at the last training day.
- **Continuing:** adds a linear trend extrapolated into the test window.

## Validation
Six 2-month windows (Apr–May to Sep–Oct), identical to Phase 3. Each trains on all earlier rows with flagged rows removed. Outlier rule, imputer, scaler and coefficients are fitted on training rows only. Test rows are never removed from all-row metrics. "Clean" uses the training-fitted outlier rule on test prices, for evaluation only. Windows overlap, so they are not six independent tests.

## Exploratory versus out-of-sample
- **Exploratory (not blind):** the quarter-end pattern and the ramp shape came from inspecting all labelled data.
- **Forward in time:** every coefficient and every reported error.
- Only June and September are forecast quarter-ends; March only appears in training. No December exists.

## Adoption rule (fixed before running)
Replace the flag only if: (1) lower clean MAE in every window containing a quarter-end month; (2) no other window worse by more than $1; (3) six-window average at least 2% better.

## Results
### Clean rows, MAE ($)
| Model | Apr–May | May–Jun | Jun–Jul | Jul–Aug | Aug–Sep | Sep–Oct | Mean | Worst |
|---|---|---|---|---|---|---|---|---|
| A: market_index only | 50.25 | 64.45 | 68.27 | 55.23 | 93.38 | 102.86 | 72.41 | 102.86 |
| Frozen + binary flag | 46.59 | 53.75 | 50.08 | 47.60 | 48.23 | 53.24 | 49.91 | 53.75 |
| Frozen + ramp | 54.81 | 52.39 | 47.66 | 44.19 | 44.83 | 50.47 | 49.06 | 54.81 |
| Continuing + ramp | 48.45 | 47.15 | 46.83 | 52.05 | 46.94 | 46.64 | 48.01 | 52.05 |
| Continuing + binary (reference) | 46.65 | 48.33 | 49.41 | 61.07 | 50.99 | 49.04 | 50.92 | 61.07 |
| Frozen + 21-day ramp (sensitivity) | 47.78 | 53.60 | 48.44 | 46.43 | 45.51 | 51.00 | 48.79 | 53.60 |
| Frozen + squared ramp (sensitivity) | 48.39 | 53.62 | 48.43 | 45.89 | 45.41 | 50.94 | 48.78 | 53.62 |

### Six-window averages, all metrics
| Model | Clean MAE | Clean RMSE | Clean bias % | All MAE | All RMSE | All median bias % |
|---|---|---|---|---|---|---|
| A | 72.41 | 101.47 | −2.01 | 124.50 | 624.87 | −1.99 |
| Frozen + binary | 49.91 | 72.18 | −0.17 | 102.24 | 617.27 | −0.21 |
| Frozen + ramp | 49.06 | 70.29 | −0.53 | 101.37 | 617.34 | −0.59 |
| Continuing + ramp | 48.01 | 68.80 | +0.14 | 100.32 | 616.01 | +0.09 |

Bias is predicted minus actual, as a percentage. All-row RMSE is dominated by noisy labels.

### Frozen ramp minus frozen flag, clean MAE ($; 95% interval from resampling days)
| Window | Quarter-end in test | Difference | Interval |
|---|---|---|---|
| Apr–May | no | +8.22 | +6.30 to +10.02 |
| May–Jun | yes | −1.36 | −3.74 to +0.88 |
| Jun–Jul | yes | −2.42 | −3.84 to −1.15 |
| Jul–Aug | no | −3.42 | −4.04 to −2.80 |
| Aug–Sep | yes | −3.40 | −4.53 to −2.31 |
| Sep–Oct | yes | −2.77 | −4.11 to −1.51 |

### Lag within quarter-end months (out-of-sample, bias % / clean MAE)
| Days | June, flag | June, ramp | Sept, flag | Sept, ramp |
|---|---|---|---|---|
| 1–7 | +0.43 / 45.5 | −1.11 / 53.1 | +1.62 / 51.3 | −0.09 / 41.0 |
| 8–14 | −0.64 / 47.1 | −1.29 / 52.8 | +0.77 / 46.6 | +0.00 / 42.9 |
| 15–21 | −1.63 / 59.8 | −1.37 / 56.4 | −0.23 / 50.3 | −0.04 / 49.7 |
| 22–end | −3.04 / 85.9 | −1.80 / 65.0 | −1.89 / 63.3 | −0.68 / 54.2 |

## Interpretation
- **Accuracy:** the ramp helps modestly: better in 5 of 6 windows, 1.7% better on average with a frozen trend, 5.7% with a continuing trend.
- **Lag:** reduced. The flag drifts from over- to under-prediction through the month; the ramp is flatter, especially in September. It is not eliminated, and June's early days get worse.
- **Apr–May:** with one quarter-end in three months of history, the flag model learned a trend of +1.10% per 30 days (ramp model: +0.53%). Frozen, that higher level offset the drift in April–May. This is a post-hoc explanation.
- **Stability:** the month-end premium is 3.6–4.3% across training windows with the ramp, 1.3–2.1% with the flag.
- **Frozen or continuing:** with the ramp, continuing is better in 4 of 6 windows and on average, worst case and mean bias; frozen is better in Jul–Aug and Aug–Sep. Not decisive.
- **Overfitting:** no extra parameters. The risk is in choosing the shape from the same data. The two alternative shapes give similar results (48.8 vs 49.1), so the exact curve matters little.

## Verdict
| Condition | Result |
|---|---|
| 1. Better in every quarter-end window | Pass |
| 2. No other window worse by > $1 | **Fail** (Apr–May +8.22) |
| 3. Average ≥ 2% better | **Fail** (1.7%) |

**Recommended linear model: frozen trend + binary flag** (retained).

**Challenger: continuing trend + ramp.** It has the lowest average (48.01), worst case (52.05) and mean bias. It changes two things at once and leans on extrapolating the trend into November–December, which cannot be validated.

## Implied price level versus A (validation features only; no labels)
| Model | November | 1–7 December | 25–31 December |
|---|---|---|---|
| Frozen + binary | +2.3% | +4.3% | +4.3% |
| Frozen + ramp | +2.2% | +2.8% | +5.8% |
| Continuing + ramp | +2.5% | +3.5% | +7.0% |

## Limitations
- Not a blind test of the pattern or the shape.
- Two quarter-end months forecast; overlapping windows.
- December and holidays are unseen; a year-end may behave differently from other quarter-ends.
- Linear model only.
