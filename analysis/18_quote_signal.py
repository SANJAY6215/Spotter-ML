"""Why did Apr-May collapse? Examine quote_signal month by month."""
import numpy as np
import pandas as pd
from lgbm_lib import *

df = load()
c = df[~OutlierRule().fit(df).flag(df)].copy()
c["rpm"] = c.posted_rate / c.distance
line = Line(c, "binary")                      # descriptive fit on all labelled data
c["resid"] = np.log(c.posted_rate) - line.predict(c)
g = c.groupby(c.date.dt.month)
t = pd.DataFrame({
    "corr_quote_resid": g.apply(lambda d: d.quote_signal.corr(d.resid)),
    "slope_%_per_1.0": g.apply(lambda d: np.polyfit(d.quote_signal, d.resid, 1)[0] * 100),
    "corr_quote_rpm": g.apply(lambda d: d.quote_signal.corr(d.rpm)),
    "mean": g.quote_signal.mean(), "std": g.quote_signal.std()})
print(t.round(3).to_string())
va = load("validation.csv")
v = va.groupby(va.date.dt.month).quote_signal.agg(["mean", "std"])
print("\nvalidation (features only):\n", v.round(3).to_string())
for name, d in [("train", c), ("validation", va)]:
    g = d.groupby(d.date.dt.month)
    print(f"{name}: corr(quote_signal, distance) by month:",
          g.apply(lambda x: round(float(x.quote_signal.corr(x.distance)), 3)).to_dict())
    print(f"{name}: corr(quote_signal, weight) by month:",
          g.apply(lambda x: round(float(x.quote_signal.corr(x.weight.abs())), 3)).to_dict())

print("\nIsolate the cause on Apr-May (hybrid / binary):")
tr, te, clean = window(df, "2025-04-01")
for extras, config in [((), "base"), (("quote",), "base"), (("dow",), "base"), ((), "more_trees"),
                       (("quote", "dow"), "more_trees")]:
    p = fit_predict(tr, te, "hybrid", "binary", extras, config)[0]
    err = pd.Series(np.abs(p - te.posted_rate.to_numpy())[clean])
    by = err.groupby(te.date.dt.month.to_numpy()[clean]).mean().round(1).to_dict()
    print(f"  extras={extras} config={config}: MAE {err.mean():.1f} by month {by}")
