# Freight Rate Prediction

Predicts the posted price of a truck load from its route, distance, equipment, weight, date and market level.
Spotter Machine Learning Engineer assessment.

| Deliverable | File |
|---|---|
| Predictions for the 12,000 validation loads | [validation_predictions.csv](validation_predictions.csv) |
| Technical report | [Freight_Rate_Report.pdf](Freight_Rate_Report.pdf) |
| December chart from the provided scorer | [scorer_results/candidate_december.png](scorer_results/candidate_december.png) |

## The problem
The labelled loads cover January to October 2025; the loads to price are in November and December. This is a
forecasting task: the model must work on dates it has never seen.

## Results
Six two-month validation windows, each trained only on earlier data.

| Model | Clean MAE | Worst window | All-row MAE | Bias |
|---|---|---|---|---|
| **Hybrid, nested selection** | **$37.4** | $53.8 | $89.9 | −0.3% |
| Linear benchmark | $49.9 | $53.7 | $102.2 | −0.2% |

"Clean" leaves suspected label errors out of the score; "all-row" keeps them. The worst window is on clean rows.

**These figures are optimistic.** The same six windows guided many modelling decisions (including removing a feature
after it failed), so there is selection bias. They are not a guarantee for November and December, and no untouched
labelled period remains to check them. They estimate the selection procedure; the submitted model is one fixed
configuration that shares its design.

## Model
`predicted rate = exp(linear prediction of log rate + LightGBM correction)`

- **Linear base** carries the overall price level. Its time trend is held at the last training day.
- **LightGBM** learns what the linear model misses, such as lane habits.
- **Why both:** decision trees cannot extrapolate a trend past the dates they trained on; a straight line cannot learn
  lane quirks.

| Feature | Meaning |
|---|---|
| distance, log distance | longer loads cost less per mile |
| weight | absolute value (negative values are sign errors) |
| equipment | Dry Van, Reefer, Flatbed |
| pickup and delivery coordinates | works for cities never seen in training |
| market_index | daily market price level |
| quarter-end ramp | day of month ÷ days in month in March, June, September, December |
| lane history | how far a lane (directed pickup–delivery pair) usually sits above or below the linear estimate, from earlier loads only |

`quote_signal` is **excluded**: its relationship with price flips direction from month to month and disappears in
November and December. Including it gave a $173 error on one window.

## Data
The provided files are not included in this repository. The code reads them from the **repository root**, under the
names below. The assessment instructions refer to a `data/` folder with underscores, so copy and rename if your files
are laid out that way.

| Name in the instructions | Name the code expects (repository root) | Rows |
|---|---|---|
| `data/train_test.csv` | `train-test.csv` | 48,000 labelled loads |
| `data/validation.csv` | `validation.csv` | 12,000 |
| `data/december_chart_inputs.csv` (unfilled) | `december-chart-inputs.csv` | 31 |
| `data/validation_predictions_template.csv` | `validation-predictions-template.csv` (not read by the code) | 12,000 |

`data/december_chart_inputs.csv` in this repository is the **filled** December output, not the input.

About 1.4% of prices look like errors and are left out of training (not out of the all-row score). Missing values are
handled inside the pipeline. A missing `market_index` is filled with the same day's average of the other loads being
predicted, else an earlier day's; prices and later days are never used.

## Setup
Developed with Python 3.14.

```bash
python -m venv .venv
```
Activate it with `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (macOS / Linux), then:

```bash
python -m pip install -r requirements.txt -r requirements-model.txt
```
`requirements.txt` is the provided scorer file, unchanged. `requirements-model.txt` pins the model's dependencies.

## Run
Run from the repository root, after placing the data files.

```bash
# tests
python -m unittest discover -s tests

# train: writes models/freight_model.joblib
python train.py

# predict: validation loads, then the December chart rows
python predict.py --input validation.csv --output validation_predictions.csv --market-reference validation.csv
python predict.py --input december-chart-inputs.csv --output data/december_chart_inputs.csv --market-reference validation.csv

# format check and December chart (provided score.py)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
The two `predict.py` commands overwrite the committed prediction files with identical values. `score.py` checks file
format and draws the chart; it does not measure accuracy.

## Evaluation
Validation is time-ordered only. A random split made an early model look like it had $59 error when forecasting gave
$103. `freight/evaluate.py` provides the walk-forward evaluation and metrics. In nested selection
(`analysis/20_lgbm_select_noquote.py`), each window's features and settings were chosen on the two months before it.
The saved results are in `analysis/results_*`; rerunning an analysis script overwrites its result files.

## Rebuilding the report
Needs `reportlab`, which is not in the requirements files (`python -m pip install reportlab`).

```bash
python analysis/25_build_report.py     # tables from analysis/results_*, figures from analysis/figures
```
`python analysis/24_make_figures.py` redraws the figures and needs the data files and a trained model. The report uses
Calibri on Windows and DejaVu elsewhere, so page breaks can differ between systems.

## Project structure
```
freight/          model package: data, features, linear_base, residual, pipeline, evaluate, config
tests/            18 tests: leakage, messy input, market fallback, duplicates, stability
train.py          train and save the model
predict.py        predict new loads
score.py          provided format check and December chart
data/             filled December chart inputs
scorer_results/   chart produced by score.py
analysis/         experiments in the order they were run, with notes (see analysis/README.md)
```

## Limitations
- Selection bias, as described above.
- No November, December or holiday prices; the quarter-end pattern rests on March, June and September.
- The trend is frozen, so predictions may be about 1–2% low if prices kept rising.
- Lane history is fixed at training time.
- Not production ready: no monitoring, retraining schedule or independent hold-out.
