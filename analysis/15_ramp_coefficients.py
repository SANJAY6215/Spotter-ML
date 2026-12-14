"""Why does Apr-May differ? Compare the learned trend slope and quarter-end premium per window."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from common import load, features, OutlierRule

QE = [3, 6, 9, 12]
COLS = ["distance", "log_distance", "weight", "reefer", "flatbed", "pickup_lat", "pickup_lon",
        "delivery_lat", "delivery_lon", "market_index", "day_number"]
df = load()
print("window  | binary: trend %/30d, premium % | ramp: trend %/30d, month-end premium %")
for cut in ["2025-04-01", "2025-05-01", "2025-06-01", "2025-07-01", "2025-08-01", "2025-09-01"]:
    tr = df[df.date < cut]
    tr = tr[~OutlierRule().fit(tr).flag(tr)]
    out = []
    for kind in ["binary", "ramp"]:
        value = 1.0 if kind == "binary" else tr.date.dt.day / tr.date.dt.days_in_month
        X = features(tr)[COLS].assign(qe=np.where(tr.date.dt.month.isin(QE), value, 0.0))
        X = X.fillna(X.median())
        c = dict(zip(X.columns, LinearRegression().fit(X, np.log(tr.posted_rate)).coef_))
        out.append(f"{c['day_number'] * 3000:+.2f}, {c['qe'] * 100:+.2f}")
    print(f"{cut[:7]} | {out[0]:>18s} | {out[1]:>18s}")
