"""What is quote_signal? Compare its link to the ACTUAL price vs the price the features predict."""
import numpy as np
import pandas as pd
from lgbm_lib import *

df, va = load(), load("validation.csv")
c = df[~OutlierRule().fit(df).flag(df)].copy()
c["rpm"] = c.posted_rate / c.distance
line = Line(c, "binary")
c["expected_rpm"] = np.exp(line.predict(c)) / c.distance      # built from features only
va["expected_rpm"] = np.exp(line.predict(va)) / va.distance

def partial(d, col):                                          # link left after removing log distance
    X = np.c_[np.ones(len(d)), np.log(d.distance), 1 / d.distance]
    res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
    return np.corrcoef(res(d.quote_signal.to_numpy()), res(d[col].to_numpy()))[0, 1]

rows = {}
for m in range(1, 13):
    d = (c if m <= 10 else va)[lambda x: x.date.dt.month == m]
    r = {"data": "train" if m <= 10 else "validation",
         "corr_with_expected_rpm": d.quote_signal.corr(d.expected_rpm)}
    if m <= 10:
        r["corr_with_actual_rpm"] = d.quote_signal.corr(d.rpm)
        r["partial_with_actual"] = partial(d, "rpm")
        r["partial_with_expected"] = partial(d, "expected_rpm")
    rows[m] = r
t = pd.DataFrame(rows).T
print(t.to_string(float_format=lambda v: f"{v:+.3f}"))
t.to_csv(ROOT / "analysis" / "results_quote_signal.csv")
