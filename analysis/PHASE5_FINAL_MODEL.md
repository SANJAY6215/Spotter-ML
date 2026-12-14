# Phase 5 — Frozen model, diagnostics and pipeline

## Frozen configuration
`predicted rate = exp(linear prediction + LightGBM correction)`

| Part | Setting |
|---|---|
| Linear base | OLS on log(rate): base features, day_number, quarter-end **ramp**. Trend held at the last training day when predicting |
| Correction | LightGBM on the linear model's log-residual: base features, quarter_end, lane_history |
| LightGBM | 15 leaves, depth 5, learning rate 0.03, 800 trees, min child 50, L2 1, seed 42, deterministic |
| Training rows | rows with rate/expected inside 0.7–1.4 (677 of 48,000 excluded) |
| Excluded | `quote_signal`, `load_id` |

The linear base uses the ramp, not the binary flag of the earlier benchmark. That is the configuration the hybrid results were measured with.

## Performance: what may be claimed
| Figure | Clean MAE | Worst | All-row MAE | Bias | What it is |
|---|---|---|---|---|---|
| **Fair test (quote this)** | **$37.4** | $53.8 | $89.9 | −0.3% | Nested selection: settings chosen per window from earlier data |
| This frozen recipe | $35.4 | $42.3 | $87.9 | — | Same windows; recipe assembled after seeing them |
| Linear benchmark | $49.9 | $53.8 | $102.2 | −0.2% | Reference |

**Neither $37.4 nor $35.4 is a promise about November–December.** The same six windows guided many choices (split, outlier handling, trend treatment, quarter-end shape, removal of `quote_signal`, hybrid design). Each look makes the best-looking result more optimistic. The fair test guards only the choices made inside it. No untouched labelled period remains.

## Feature definitions
| Feature | Calculation | Missing / unusual input |
|---|---|---|
| distance, log_distance | given miles; natural log | ≤0 or missing: straight-line distance × 1.18 learned in training, else training median; flagged |
| weight | absolute value | missing or 0: linear uses training median, trees treat as missing |
| reefer, flatbed | 0/1; both 0 = Dry Van | unknown type is treated as Dry Van; flagged |
| pickup/delivery lat, lon | given | filled from the training city table, else training median; flagged |
| market_index | given | linear: training median; trees: missing. Optional same-day reference fills it first |
| day_number | days since 2025-01-01 (linear only) | replaced by the last training day when predicting |
| quarter_end | day ÷ days in month in Mar, Jun, Sep, Dec; else 0 | missing date: 0; flagged |
| lane_history | mean linear residual of the same pickup→delivery over training loads **dated strictly earlier** | no earlier load: missing (the trees saw this in training) |

## Leakage prevention
- The outlier rule, medians, coefficients, city table, lane history and trees are fitted from the frame passed to `fit`.
- Lane history uses one as-of lookup for both training and prediction, excluding the same day.
- A test triples all prices after the cutoff and confirms predictions do not change.
- `quote_signal` and `posted_rate` in input records have no effect (tested).
- **In-sample residuals:** the trees train on linear residuals from the same training rows. Against out-of-fold residuals (5 folds of whole days) the mean difference is 0.03–0.05% per row, on a residual spread of 2.8%, so chronological stacking was not added. Lane history for an early training row uses coefficients fitted on all training rows; this is the same negligible effect and never involves test data.

## Architecture
| Component | File |
|---|---|
| Configuration | `freight/config.py` |
| Data loading and validation | `freight/data.py` |
| Feature engineering | `freight/features.py` |
| Linear base | `freight/linear_base.py` |
| Residual correction | `freight/residual.py` |
| Training and prediction | `freight/pipeline.py`, `train.py`, `predict.py` |
| Evaluation | `freight/evaluate.py` |
| Tests | `tests/test_pipeline.py` |

The package reproduces the Phase 4 experiment predictions exactly on all six windows (`analysis/22_phase5_reproduce.py`).

## Testing
16 tests pass: leakage (4), messy input (6), duplicates (3), stability (3). Areas covered: missing values, unseen lanes and cities, duplicate rows and IDs, invalid distances, missing market_index, history availability, missing columns, determinism, row order and batch size, save/load. One test was first written with exact equality and failed on a 10⁻¹⁵ rounding difference; it now uses a tolerance of 10⁻¹².

Smoke test on the real files (written to a temporary folder, not a submission): 12,000 and 31 predictions produced, `score.py` accepted both.

Sensitivity on validation features (99th percentile / max change): distance +1 mile 0.7% / 1.6%; weight +1% 0.3% / 1.3%; market_index +0.01 0.25% / 0.49%.

## Diagnostics
One forecast per load, April–October (non-overlapping windows); 33,241 clean rows. Difficult routes were not removed.

### Distance
| Miles | Rows | MAE $ | MAPE % | Bias % | Linear MAE $ |
|---|---|---|---|---|---|
| <250 | 1,906 | 7.8 | 1.60 | −0.81 | 13.1 |
| 250–500 | 5,252 | 14.5 | 1.54 | −0.77 | 21.4 |
| 500–1500 | 16,656 | 31.7 | 1.57 | −0.75 | 41.7 |
| 1500–2500 | 7,585 | 60.5 | 1.53 | −0.67 | 81.9 |
| >2500 | 1,842 | 80.7 | 1.49 | −0.58 | 109.5 |

Dollar error grows with distance; percentage error does not. No distance band is a weak spot.

### Route history and volume
| Earlier loads on lane | Rows | MAE $ | Linear MAE $ |
|---|---|---|---|
| none (unseen) | 532 | 40.0 | 51.3 |
| 1–3 | 6,250 | 40.0 | 54.0 |
| 4–7 | 10,954 | 37.1 | 50.7 |
| 8–15 | 11,999 | 35.4 | 48.1 |
| 16+ | 3,506 | 35.0 | 44.9 |

Lanes by volume quartile: MAE $38.1 (lowest) to $35.1 (highest). Unseen lanes are slightly worse but still beat the linear model. On Sep–Oct, blanking history for every row raises MAE only from $38.6 to $40.8 (linear alone: $50.5).

Unseen-city simulation (Sep–Oct, 5 draws of 8 cities): hybrid $41.0 → $43.8; linear $52.1 → $52.5.

### Individual routes (1,396 lanes with ≥10 clean loads)
- 268 lanes have a bias with |t| > 3, against 157 expected by chance. Some real lane effect remains.
- It is small and weakly persistent: first-half vs second-half correlation 0.28.
- Highest percentage error: Charleston→Tulsa 3.1%, Albany→Toledo 3.1%, Atlanta→Amarillo 2.9%.
- Most underpredicted: Albany→Toledo −3.0%, Charleston→Tulsa −2.8%, Atlanta→Philadelphia −2.7%.
- Most overpredicted: Shreveport→Jacksonville +1.6%, Toledo→Kansas City +1.4%, Shreveport→Albuquerque +1.3%.
- Per-lane samples are 10–16 loads, so individual names are indicative only. Full list: `results_phase5_routes.csv`.

### Time: the main weakness
| Month | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|
| Months ahead | 1 | 2 | 1 | 2 | 1 | 2 | 2 |
| Bias % | −0.65 | −1.85 | −0.46 | −0.53 | +0.34 | −0.14 | −1.75 |
| MAE $ | 35 | 49 | 34 | 32 | 29 | 30 | 47 |

April, June and August are the first month after training; May, July, September and October are the second. May and October are underpredicted by about 1.8%. With the trend frozen, **November–December could be underpredicted by roughly 1–2%, more in December**, if the climb continues. This is a risk estimate, not a verified fact, and the configuration was not changed to address it.

## Missing market_index
The default fill (training median) raises Nov–Dec predictions by about 2.2% when the value is blank. Filling with the same day's average from the incoming loads gives no average shift (mean absolute difference 0.26%). 249 of 12,000 validation rows are affected. Recommended: run `predict.py` with `--market-reference`. It uses features only, and assumes a day's loads are known together.

## Known limitations
- No November, December or holiday prices exist.
- Quarter-end behaviour rests on three observed quarter-ends and none in December.
- The frozen trend does not follow further price growth.
- Coordinates in the data are not real geography.
- Lane history is fixed at training time; retrain to refresh it.
- Not production ready: no monitoring, drift alerts, retraining schedule, input service or independent hold-out.

## Reproduction
```
python -m pip install -r requirements-model.txt
python -m unittest discover -s tests -v
python train.py
python predict.py --input validation.csv --output outputs/validation_predictions.csv --market-reference validation.csv
python predict.py --input december-chart-inputs.csv --output outputs/december_chart_inputs.csv --market-reference validation.csv
python analysis/22_phase5_reproduce.py
python analysis/23_phase5_diagnostics.py
```
