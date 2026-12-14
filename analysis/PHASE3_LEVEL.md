# Phase 3, step 1 — price level for forecasting (scripts 10–13)

Linear log-price model throughout. Training: all rows before the window, flagged rows removed. Flag rule, imputer, scaler, coefficients and level offsets are fitted on training rows only. Windows are 2 months. "mean3/mean6" = May–Jun, Jul–Aug, Sep–Oct / plus Apr–May, Jun–Jul, Aug–Sep (overlapping, so not independent).

## Options
- A: market_index. B: A + straight-line trend. C: A + mean log residual of last k weeks (pre-specified k=4).
- C2: B's coefficients, trend frozen at the last training day.

## Clean MAE
| Option | May–Jun | Jul–Aug | Sep–Oct | mean3 | mean6 | worst6 |
|---|---|---|---|---|---|---|
| A | 64.5 | 55.2 | 102.9 | 74.2 | 72.4 | 102.9 |
| B | 49.5 | 105.5 | 53.4 | 69.5 | 65.1 | 105.5 |
| C (4w) | 68.6 | 47.7 | 71.0 | 62.4 | 66.4 | 79.5 |
| C2 frozen | 59.6 | 74.8 | 58.4 | 64.3 | 58.7 | 74.8 |
| B + quarter-end (post hoc) | 48.3 | 61.1 | 49.0 | 52.8 | 50.9 | 61.1 |
| C2 + quarter-end (post hoc) | 53.7 | 47.6 | 53.2 | 51.5 | 49.9 | 53.7 |

All-row and other metrics: results_abc.csv, results_quarter_end.csv.

C window-length sensitivity (mean3): 2w 63.5, 4w 62.4, 6w 60.4, 8w 62.1, 12w 63.0. C2+offset is sensitive (62.0–76.8).

## Drift shape (descriptive, all labelled data)
Climb of about 0.8–0.9% per month in the 4-month slopes (day-bootstrap), with no evidence of acceleration or reversal, plus a ramp of about +3% through March, June and September that resets afterwards. Lagged (trailing 60-day) market_index does not explain it (daily residual std 2.04 vs 1.19 for a calendar trend).

## Recommendation
Frozen trend + quarter-end flag. The difference between freezing and continuing the trend is small once quarter-end is modelled (mean6 49.9 vs 50.9) and is not decisive.

## Risks
- Quarter-end was found by inspecting all labelled data, then tested out of time; it is not a blind test.
- Only three quarter-ends observed; none is a December. Holidays are unseen.
- Trend behaviour in Nov–Dec cannot be validated.
