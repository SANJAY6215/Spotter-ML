"""Why is Sep-Oct harder? Look for a time trend the baselines miss."""
import numpy as np
import pandas as pd
from common import load, chrono_split, features, metrics, OutlierRule
from models import linear, LINEAR_COLS

df = load()
clean = df[~OutlierRule().fit(df).flag(df)]

# 1) Fit on everything (in-sample) and look at leftover monthly error: a pattern = missing feature
pred = linear(clean, clean)
resid = pd.Series(np.log(clean.posted_rate / pred), index=clean.index)
print("in-sample mean residual by month (%):", (resid.groupby(clean.date.dt.month).mean() * 100).round(2).to_dict())
print("in-sample mean residual by weekday (%):", (resid.groupby(clean.date.dt.dayofweek).mean() * 100).round(2).to_dict())

# 2) Out-of-time signed bias and the effect of adding a linear trend / weekday
tr, te = chrono_split(df)
keep = ~OutlierRule().fit(tr).flag(te)
folds = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]
variants = {"base": LINEAR_COLS, "+trend": LINEAR_COLS + ["day_number"],
            "+trend +weekday": LINEAR_COLS + ["day_number", "dow"]}
for name, cols in variants.items():
    out = []
    for a, b in folds:
        f_tr, f_te = df[df.date < a], df[(df.date >= a) & (df.date < b)]
        rule = OutlierRule().fit(f_tr)
        f_tr = f_tr[~rule.flag(f_tr)]; f_te = f_te[~rule.flag(f_te)]
        p = linear(f_tr, f_te, cols=cols)
        out.append((round(metrics(f_te.posted_rate, p)["MAE"], 1), round(float(np.mean(p / f_te.posted_rate - 1)) * 100, 2)))
    print(f"{name:18s} (clean MAE, bias %) for May-Jun, Jul-Aug, Sep-Oct:", out)
