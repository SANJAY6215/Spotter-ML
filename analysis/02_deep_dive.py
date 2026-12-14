"""Phase 1b: targeted follow-ups on anomalies found in 01_forensics."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
pd.set_option("display.width", 200, "display.max_columns", 30)
tr = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
va = pd.read_csv(ROOT / "validation.csv", parse_dates=["date"])
tr["rpm"] = tr.posted_rate / tr.distance

print("== Negative weights")
neg = tr[tr.weight < 0]
print("count", len(neg), "| abs(weight) range", neg.weight.abs().min(), neg.weight.abs().max())
print("rpm neg vs pos:", neg.rpm.median().round(3), tr[tr.weight > 0].rpm.median().round(3))
print("zero weight:", (tr.weight == 0).sum(), "| weight quantiles:", tr.weight.quantile([.001, .01, .99, .999]).to_dict())
print("valid neg weights:", (va.weight < 0).sum())

print("\n== Missingness pattern (is it systematic?)")
for c in ["weight", "market_index"]:
    m = tr[c].isna()
    print(c, "rpm missing vs present:", tr.rpm[m].median().round(3), tr.rpm[~m].median().round(3),
          "| by equip:", tr[m].equipment.value_counts(normalize=True).round(2).to_dict(),
          "| by month:", tr[m].date.dt.month.value_counts().sort_index().to_dict())

print("\n== Distance vs haversine (are coordinates trustworthy?)")
def hav(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))
tr["hav"] = hav(tr.pickup_lat, tr.pickup_lon, tr.delivery_lat, tr.delivery_lon)
r = tr.distance / tr.hav
print("distance/haversine quantiles:", r.quantile([.01, .25, .5, .75, .99]).round(3).to_dict())
print("same pickup==delivery rows:", (tr.pickup == tr.delivery).sum())
rd = tr.groupby(["pickup", "delivery"]).distance.agg(["nunique", "std", "count"])
print("routes with >1 distinct distance:", (rd["nunique"] > 1).mean().round(3), "| median within-route std:", rd["std"].median())

print("\n== Target outliers by rate-per-mile")
print(tr.rpm.describe().round(3).to_dict())
q1, q3 = tr.rpm.quantile([.25, .75]); iqr = q3 - q1
hi = tr[tr.rpm > q3 + 3 * iqr]; lo = tr[tr.rpm < q1 - 3 * iqr]
print("extreme high rpm:", len(hi), "| extreme low rpm:", len(lo))
print(hi.sort_values("rpm", ascending=False).head(8)[["pickup", "delivery", "distance", "equipment", "weight", "date", "posted_rate", "rpm"]].to_string())
print(lo.sort_values("rpm").head(5)[["pickup", "delivery", "distance", "equipment", "weight", "posted_rate", "rpm"]].to_string())
# are the high outliers ~10x (decimal-shift) errors?
med_route = tr.groupby(["pickup", "delivery", "equipment"]).rpm.transform("median")
ratio = tr.rpm / med_route
print("ratio to route-equip median rpm quantiles:", ratio.quantile([.001, .01, .5, .99, .999]).round(2).to_dict())
print("rows with ratio>3:", (ratio > 3).sum(), "| ratio<0.33:", (ratio < 1 / 3).sum())
print("ratio>3 values:", np.sort(ratio[ratio > 3].round(2).values)[:40])
print("ratio<.33 values:", np.sort(ratio[ratio < 1/3].round(2).values)[:40])

print("\n== Short-haul nonlinearity: rpm by distance bucket")
print(tr.groupby(pd.cut(tr.distance, [0, 150, 300, 500, 800, 1200, 2000, 3500])).rpm.median().round(3).to_dict())

print("\n== Equipment effect (median rpm)")
print(tr.groupby("equipment").rpm.median().round(3).to_dict())

print("\n== What are market_index and quote_signal? correlation with rpm")
print(tr[["rpm", "market_index", "quote_signal", "weight", "distance"]].corr()["rpm"].round(3).to_dict())
# residual rpm after removing distance & equipment shape
base = tr.groupby([pd.cut(tr.distance, 20), "equipment"], observed=True).rpm.transform("median")
tr["rpm_rel"] = tr.rpm / base
print("corr of rpm_rel with market_index/quote_signal/weight:",
      tr[["rpm_rel", "market_index", "quote_signal", "weight"]].corr()["rpm_rel"].round(3).to_dict())
# daily structure of market_index: is it one value per day?
print("market_index unique per date (median):", tr.groupby("date").market_index.nunique().median(),
      "| daily-mean std / total std:", round(tr.groupby("date").market_index.mean().std() / tr.market_index.std(), 3))
print("quote_signal unique per date (median):", tr.groupby("date").quote_signal.nunique().median())

print("\n== Day-of-week & weekly effects on rpm_rel")
print(tr.groupby(tr.date.dt.dayofweek).rpm_rel.agg(["mean", "count"]).round(3).T.to_string())
print("rows per dow valid:", va.date.dt.dayofweek.value_counts().sort_index().to_dict())
print("monthly rpm_rel:", tr.groupby(tr.date.dt.month).rpm_rel.mean().round(3).to_dict())
d = tr.groupby("date").rpm_rel.mean()
print("holiday-ish dates rpm_rel:", {k: round(d.get(pd.Timestamp(k), np.nan), 3) for k in
      ["2025-01-01", "2025-05-26", "2025-07-04", "2025-09-01"]}, "| daily std", round(d.std(), 3))

print("\n== Unseen cities in validation")
new = {'Allentown', 'Norfolk', 'Laredo', 'Chicago', 'San Diego', 'Charlotte', 'Jackson', 'Knoxville'}
m = va.pickup.isin(new) | va.delivery.isin(new)
print("valid rows touching unseen city: %d (%.1f%%)" % (m.sum(), m.mean() * 100))
print(va[va.pickup.isin(new)].groupby("pickup")[["pickup_lat", "pickup_lon"]].first().to_string())
