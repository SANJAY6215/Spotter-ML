# Freight Rate Prediction

A model that predicts the posted price of a truck load from its route, distance, equipment, weight, date and market level.
Built for the Spotter Machine Learning Engineer assessment.

| Deliverable | File |
|---|---|
| Predictions for the 12,000 validation loads | [validation_predictions.csv](validation_predictions.csv) |
| Technical report | [Freight_Rate_Report.pdf](Freight_Rate_Report.pdf) |
| December chart from the provided scorer | [scorer_results/candidate_december.png](scorer_results/candidate_december.png) |

## The problem
Brokers and carriers need a fair price before a load moves. The labelled loads cover January to October 2025; the loads
to price are in November and December. So the task is forecasting: the model must work on dates it has never seen.

## Results
Six two-month validation windows, each trained only on earlier data.

| Model | Mean absolute error | Worst window | Including suspected label errors | Bias |
|---|---|---|---|---|
| **Hybrid, nested selection** | **$37.4** | $53.8 | $89.9 | −0.3% |
| Linear benchmark | $49.9 | $53.7 | $102.2 | −0.2% |

The first three columns: error on clean rows, the worst window on clean rows, and error on all rows.

**These figures are optimistic.** The same six windows guided many modelling decisions (including removing a feature
after it failed), so there is selection bias. They are not a guarantee for November and December, and no untouched
labelled period remains to check them. They estimate the selection procedure; the submitted model is one fixed
configuration that shares its design.

## Dataset
The provided files are not included in this repository. Place them in the repository root with the names as delivered:
`train-test.csv` (48,000 labelled loads), `validation.csv` (12,000), `december-chart-inputs.csv` (31) and
`validation-predictions-template.csv`.

## Approach
`predicted rate = exp(linear prediction of log rate + LightGBM correction)`

- **Linear base** carries the overall price level. Its time trend is held at the last training day.
- **LightGBM** learns what the linear model misses, such as route habits.
- **Why both:** decision trees cannot extrapolate a trend past the dates they trained on; a straight line cannot learn route quirks.

### Features
| Feature | Meaning |
|---|---|
| distance, log distance | longer loads cost less per mile |
| weight | absolute value (negative values are sign errors) |
| equipment | Dry Van, Reefer, Flatbed |
| pickup and delivery coordinates | works for cities never seen in training |
| market_index | daily market price level |
| quarter-end ramp | day of month ÷ days in month in March, June, September, December |
| route history | how far a route usually sits above or below the linear estimate, from earlier loads only |

`quote_signal` is **excluded**: its relationship with price flips direction from month to month and disappears in
November and December. Including it gave a $173 error on one window.

### Data quality
About 1.4% of prices look like errors and are left out of training (not out of the all-row score). Missing values are
handled inside the pipeline. A missing `market_index` is filled with the same day's average of the other loads being
predicted, else an earlier day's; prices and later days are never used.

### Validation
Time-ordered only. A random split made an early model look like it had $59 error when forecasting gave $103.
In nested selection, each window's features and settings were chosen on the two months before it.

## Installation
Developed with Python 3.14.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
python -m pip install -r requirements.txt -r requirements-model.txt
```

## Run
```bash
python -m unittest discover -s tests
python train.py
python predict.py --input validation.csv --output validation_predictions.csv --market-reference validation.csv
python predict.py --input december-chart-inputs.csv --output data/december_chart_inputs.csv --market-reference validation.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
`requirements.txt` and `score.py` are the provided files, unchanged. The scorer checks file format only; it does not
measure accuracy. Run the tests after placing the data files.

## Project structure
```
freight/          model package: data, features, linear_base, residual, pipeline, evaluate, config
tests/            18 tests: leakage, messy input, market fallback, duplicates, stability
train.py          train and save the model
predict.py        predict new loads
analysis/         experiments in the order they were run, with notes (see analysis/README.md)
```

## Limitations
- Selection bias, as described above.
- No November, December or holiday prices; the quarter-end pattern rests on March, June and September.
- The trend is frozen, so predictions may be about 1–2% low if prices kept rising.
- Route history is fixed at training time.
- Not production ready: no monitoring, retraining schedule or independent hold-out.
