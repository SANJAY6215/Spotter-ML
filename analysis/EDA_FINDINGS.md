# Phase 1 — EDA Findings (evidence: analysis/01–03 scripts)

## Data inventory
| File | Rows | Notes |
|---|---|---|
| train-test.csv | 48,000 × 14 | labelled, 2025-01-01 → 2025-10-31, target `posted_rate` |
| validation.csv | 12,000 × 13 | unlabelled, 2025-11-01 → 2025-12-31 |
| validation-predictions-template.csv | 12,000 × 2 | same load_ids as validation, same order |
| december-chart-inputs.csv | 31 × 7 | Lexington→Fort Wayne, 360 mi, Dry Van, 32,000 lb, one row/day; **no market_index, quote_signal or coordinates** |

No exact or feature-level duplicates. load_id unique in both files. No case/whitespace variants in categoricals. Each city has exactly one coordinate pair.

## Key findings that drive modelling
1. **This is a forecasting problem, not a random-sample problem.** Train = Jan–Oct, prediction = Nov–Dec. No month of the target period is in training. → validation must be time-based.
2. **~1.4% of labels are corrupted, and the corruption is detectable.** Rate-per-mile relative to a distance×equipment baseline is extremely tight (47,178 of 48,000 rows in 0.85–1.15×), then there are *empty gaps* (0.5–0.7× and 1.5–2.0×) and two separate clusters at ~0.15–0.5× and ~2–6×. A continuous tail would not have gaps → these look like injected errors, spread evenly across months and equipment. They must not drive the loss.
3. **`market_index` is a real signal that raw correlation hides.** Raw corr with posted_rate 0.03; on clean rows 0.43 with relative rate-per-mile; daily-level corr 0.70, or 0.61 after removing month and weekday. It interacts with an upward time drift (see PHASE2_REPORT.md, E).
4. **Distance is nonlinear in price.** Median rate/mile falls from 2.87 (<150 mi) to 1.91 (>2,000 mi) — fixed costs per load. Distance alone has corr 0.91 with rate.
5. **12.1% of validation rows involve 8 cities never seen in training** (Allentown, Norfolk, Laredo, Chicago, San Diego, Charlotte, Jackson, Knoxville). City-ID encodings cannot generalise to them; coordinates can.
6. **Coordinates are synthetic/perturbed** (e.g. Philadelphia lon −72.97, Laredo lat 25.5), but internally consistent: distance ≈ 1.18 × haversine. Usable as features, not as real geography.
7. **Negative weights (292 train, 145 valid)** have the same magnitude range as positive weights (5,000–47,500) and identical rate-per-mile → sign error; take abs(). Weight missing 0.6% / 1.4%, market_index missing 0.8% / 2.1%; missingness is not associated with rate (MCAR-like) → impute.
8. **Equipment matters:** median rate/mile Dry Van 2.05, Flatbed 2.22, Reefer 2.31.
9. **Calendar:** the raw Wed/Thu premium disappears once market_index is modelled (confounded). `quote_signal` adds almost nothing in a linear model.
10. **December chart risk:** the chart inputs lack market_index. Validation.csv contains market_index for every December date (features, not labels), so daily market levels are available at prediction time.

## Open questions
- Evaluation metric is not disclosed (scorer only validates format). Validation labels likely contain the same ~1.4% corruption, which no model can predict. Plan: report MAE, RMSE, MAPE on all rows and on clean rows.
