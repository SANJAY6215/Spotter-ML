"""Phase 1c: daily-level market signal and label-noise structure."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
tr = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
va = pd.read_csv(ROOT / "validation.csv", parse_dates=["date"])
tr["rpm"] = tr.posted_rate / tr.distance
base = tr.groupby([pd.cut(tr.distance, 20), "equipment"], observed=True).rpm.transform("median")
tr["rpm_rel"] = tr.rpm / base
ok = tr.rpm_rel.between(0.5, 2)   # exclude gross outliers for signal checks

daily = tr[ok].groupby("date").agg(rpm_rel=("rpm_rel", "mean"), mi=("market_index", "mean"), qs=("quote_signal", "mean"))
print("daily corr rpm_rel vs market_index lags (mi shifted by k days):")
print({k: round(daily.rpm_rel.corr(daily.mi.shift(k)), 3) for k in [-14, -7, -3, 0, 3, 7, 14, 21, 28]})
print("daily corr rpm_rel vs quote_signal:", round(daily.rpm_rel.corr(daily.qs), 3))
# row-level: within-day, does quote_signal explain deviation?
tr["dev"] = tr.rpm_rel / tr.groupby("date").rpm_rel.transform("median")
print("row-level corr (within-day dev) vs quote_signal:", round(tr[ok][["dev", "quote_signal"]].corr().iloc[0, 1], 3),
      "| vs market_index:", round(tr[ok][["dev", "market_index"]].corr().iloc[0, 1], 3))
print("row-level corr rpm_rel vs market_index (clean rows):", round(tr[ok][["rpm_rel", "market_index"]].corr().iloc[0, 1], 3))

# rolling smoothness of market_index: weekly means
w = tr.groupby(tr.date.dt.to_period("W")).market_index.mean()
print("\nweekly market_index (train, every 4th week):", w.iloc[::4].round(3).to_dict())
vw = va.groupby(va.date.dt.to_period("W")).market_index.mean()
print("weekly market_index (valid):", vw.round(3).to_dict())
dd = va[va.date.dt.month == 12].groupby("date").market_index.mean()
print("December daily market_index range from validation features:", round(dd.min(), 3), "-", round(dd.max(), 3))

# outlier structure: is ratio bimodal (corruption) or a continuous tail?
r = tr.rpm_rel
print("\nhistogram of rpm_rel (log-spaced bins):")
bins = [0, .15, .25, .35, .5, .7, .85, 1.15, 1.5, 2, 3, 4, 5, 6, 8]
print(pd.cut(r, bins).value_counts().sort_index().to_string())
print("share of gross outliers (<0.5 or >2): %.2f%%" % ((~ok).mean() * 100))
print("outlier share by month:", tr.assign(o=~ok).groupby(tr.date.dt.month).o.mean().mul(100).round(2).to_dict())
print("outlier share by equipment:", tr.assign(o=~ok).groupby("equipment").o.mean().mul(100).round(2).to_dict())
