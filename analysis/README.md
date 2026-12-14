# Experiment log

Scripts are numbered in the order they were run. These notes are a record, so earlier ones are left as written.

| Stage | Scripts | Notes |
|---|---|---|
| Data analysis | 01–03 | EDA_FINDINGS.md |
| Validation and baselines | 04–09 | PHASE2_REPORT.md |
| Market level | 10–13 | PHASE3_LEVEL.md |
| Quarter-end ramp | 14–15 | PHASE3_GRADUAL_RAMP.md |
| LightGBM | 16–21 | PHASE4_LIGHTGBM.md |
| Frozen pipeline | 22–23 | PHASE5_FINAL_MODEL.md |
| Figures and report | 24–25 | ../Freight_Rate_Report.pdf |

## Superseded statements in earlier notes
- `quote_signal` is called weak in the early notes. It is in fact unstable and unsafe (PHASE4_LIGHTGBM.md).
- The untuned LightGBM figures in PHASE2_REPORT.md used `quote_signal` and should not be relied on. The early linear
  baselines also included it, with negligible effect.
- The linear benchmark's worst window is $53.7 (53.75 to two decimals, written as 53.8 in some notes).
- PHASE5_FINAL_MODEL.md mentions 16 tests; there are now 18. Its figure for the fixed recipe on the six windows is not a
  validated performance claim.

Script 25 needs `reportlab`; script 23 writes a per-load results file that is not included here.
