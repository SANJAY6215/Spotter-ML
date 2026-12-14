"""Exp E3: separate market_index from time drift. Exp D2: noise sensitivity of a tree model."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LinearRegression
from common import load, chrono_split, features, metrics, OutlierRule, ROOT, SEED
from models import linear, lgbm_default, LINEAR_COLS

df = load()
base = [c for c in LINEAR_COLS if c not in ("market_index", "quote_signal")]
grid = {"neither": base, "market_index": base + ["market_index"], "trend": base + ["day_number"],
        "market_index + trend": base + ["market_index", "day_number"]}
folds = {"May-Jun": ("2025-05-01", "2025-07-01"), "Jul-Aug": ("2025-07-01", "2025-09-01"),
         "Sep-Oct": ("2025-09-01", "2025-11-01")}
mae, bias = {}, {}
for fold, (a, b) in folds.items():
    tr, te = df[df.date < a], df[(df.date >= a) & (df.date < b)]
    rule = OutlierRule().fit(tr); tr, te = tr[~rule.flag(tr)], te[~rule.flag(te)]
    for name, cols in grid.items():
        p = linear(tr, te, cols=cols)
        mae.setdefault(name, {})[fold] = metrics(te.posted_rate, p)["MAE"]
        bias.setdefault(name, {})[fold] = np.mean(p / te.posted_rate - 1) * 100
for label, d in [("clean MAE", mae), ("signed bias %", bias)]:
    t = pd.DataFrame(d).T; t["mean"] = t.mean(axis=1)
    print(f"\n{label}\n{t.round(2).to_string()}")
    t.round(3).to_csv(ROOT / "analysis" / f"results_drift_{label.split()[0]}.csv")

# Effect sizes on all clean data: how much does price move with each?
clean = df[~OutlierRule().fit(df).flag(df)]
X = features(clean)[base + ["market_index", "day_number"]]; X = X.fillna(X.median())
m = LinearRegression().fit(X, np.log(clean.posted_rate))
c = dict(zip(X.columns, m.coef_))
print("\nprice change per +0.1 market_index: %.2f%% | per 30 days: %.2f%%" % (c["market_index"] * 10, c["day_number"] * 3000))
resid = np.log(clean.posted_rate) - m.predict(X)
print("leftover monthly residual % (MI + trend):", (resid.groupby(clean.date.dt.month).mean() * 100).round(2).to_dict())

tr, te = chrono_split(df); rule = OutlierRule().fit(tr); ok = ~rule.flag(te)
print("\nD2 LightGBM default, Sep-Oct clean MAE/RMSE:")
for name, train in [("all rows", tr), ("flagged removed", tr[~rule.flag(tr)])]:
    r = metrics(te.posted_rate[ok], lgbm_default(train, te)[ok.to_numpy()])
    print(f"  {name}: MAE {r['MAE']:.2f}  RMSE {r['RMSE']:.2f}")
