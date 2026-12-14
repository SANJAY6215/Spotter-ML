"""Route, distance and robustness diagnostics of the FROZEN pipeline. Nothing here changes the model."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from freight import FreightModel
from freight.data import validate_training
from freight.evaluate import walk_forward
from freight.features import lane_key, row_features

pd.set_option("display.width", 220)
df, _ = validate_training(pd.read_csv(ROOT / "train-test.csv"))
# One forecast per load: non-overlapping windows Apr-May, Jun-Jul, Aug-Sep, and October from Sep-Oct
p = walk_forward(df, {"Apr-May": "2025-04-01", "Jun-Jul": "2025-06-01", "Aug-Sep": "2025-08-01",
                      "Oct": "2025-09-01"})
p = p[(p.window != "Oct") | (p.date.dt.month == 10)].copy()
assert p.index.is_unique
p["lane"] = lane_key(p)
p["err"] = p.predicted_rate - p.posted_rate
p["abs"] = p.err.abs()
p["pct"] = p.err / p.posted_rate * 100
p["lin_abs"] = (p.linear_rate - p.posted_rate).abs()
p.drop(columns="warnings").to_csv(ROOT / "analysis" / "results_phase5_predictions.csv", index=False)
c = p[p.clean]
print(f"rows {len(p)} (clean {len(c)}), lanes {c.lane.nunique()}")

def table(groups, data=c):
    g = data.groupby(groups, observed=True)
    return pd.DataFrame({"rows": g.size(), "MAE": g["abs"].mean(), "MAPE%": g.pct.apply(lambda x: x.abs().mean()),
                         "bias%": g.pct.mean(), "linear_MAE": g.lin_abs.mean()}).round(2)

sections = {
    "distance": pd.cut(c.distance, [0, 250, 500, 1500, 2500, 9999],
                       labels=["<250", "250-500", "500-1500", "1500-2500", ">2500"]),
    "history (earlier loads on lane)": pd.cut(c.lane_history_count, [-1, 0, 3, 7, 15, 999],
                                              labels=["unseen", "1-3", "4-7", "8-15", "16+"]),
    "lane volume (all evaluated loads)": pd.qcut(c.groupby("lane").lane.transform("size"), 4, duplicates="drop"),
    "equipment": c.equipment,
    "quarter-end month": c.date.dt.month.isin([3, 6, 9, 12]).map({True: "yes", False: "no"}),
    "month": c.date.dt.month,
}
for name, key in sections.items():
    t = table(key); print(f"\n== {name}\n{t.to_string()}")
    t.to_csv(ROOT / "analysis" / f"results_phase5_{name.split()[0]}.csv")
print("\nall rows incl. noisy labels:", round(p["abs"].mean(), 2), "| noisy rows share %:", round((~p.clean).mean() * 100, 2))

# ---- individual routes, with a chance baseline because thousands of lanes are compared
MIN = 10
def lane_stats(values):
    g = values.groupby(c.lane)
    s = pd.DataFrame({"n": g.size(), "bias": g.mean(), "sd": g.std()})
    s = s[s.n >= MIN]
    return s.assign(t=s.bias / (s.sd / np.sqrt(s.n)))
real = lane_stats(c.pct)
rng = np.random.default_rng(42)
shuffled = [lane_stats(pd.Series(rng.permutation(c.pct.to_numpy()), index=c.index)) for _ in range(50)]
print(f"\n== routes with >= {MIN} clean loads: {len(real)}")
print("lanes with |t|>3:", int((real.t.abs() > 3).sum()), "| expected by chance:",
      round(float(np.mean([(s.t.abs() > 3).sum() for s in shuffled])), 1))
print("spread of lane bias (std, %):", round(real.bias.std(), 3), "| by chance:",
      round(float(np.mean([s.bias.std() for s in shuffled])), 3))
half = c.assign(h=np.where(c.date < "2025-07-15", "first", "second")).groupby(["lane", "h"]).pct.agg(["mean", "size"])
w = half[half["size"] >= 5]["mean"].unstack().dropna()
print(f"does lane bias persist? corr first vs second half: {w['first'].corr(w['second']):.3f} ({len(w)} lanes)")
g = c.groupby("lane")
routes = pd.DataFrame({"n": g.size(), "bias%": g.pct.mean(), "MAE%": g.pct.apply(lambda x: x.abs().mean()),
                       "MAE$": g["abs"].mean(), "miles": g.distance.mean()}).query("n >= @MIN")
routes.to_csv(ROOT / "analysis" / "results_phase5_routes.csv")
for title, col, asc in [("highest % error", "MAE%", False), ("most overpredicted", "bias%", False),
                        ("most underpredicted", "bias%", True)]:
    print(f"\n{title}\n{routes.sort_values(col, ascending=asc).head(6).round(2).to_string()}")

# ---- does relying on route history hurt unfamiliar routes?
model = FreightModel().fit(df[df.date < "2025-09-01"])
te = df[(df.date >= "2025-09-01")]
ok = ~model.outlier_rule.flag(te); te = te[ok]
X = row_features(te); X["lane_history"], n = model.lanes.lookup(te)
base = model.linear.predict(X, True)
mae = lambda corr: float(np.abs(np.exp(base + corr) - te.posted_rate).mean())
print("\n== route history on Sep-Oct clean rows (MAE $)")
print(f"linear only {mae(0):.2f} | hybrid {mae(model.trees.predict(X)):.2f} | hybrid with history blanked "
      f"{mae(model.trees.predict(X.assign(lane_history=np.nan))):.2f}")

cities = np.array(sorted(set(df.pickup) | set(df.delivery)))
out, rng = [], np.random.default_rng(42)
tr = df[df.date < "2025-09-01"]
for _ in range(5):
    held = set(rng.choice(cities, 8, replace=False))
    touch = lambda d: d.pickup.isin(held) | d.delivery.isin(held)
    test = te[touch(te)]
    r = {}
    for label, train in [("cities seen", tr), ("cities unseen", tr[~touch(tr)])]:
        res = FreightModel().fit(train).predict(test, details=True)
        r[f"{label}: linear"] = (res.linear_rate - test.posted_rate).abs().mean()
        r[f"{label}: hybrid"] = (res.predicted_rate - test.posted_rate).abs().mean()
    out.append(r)
print("unseen-city simulation (5 draws of 8 cities):\n" + pd.DataFrame(out).mean().round(2).to_string())

# ---- stability and missing market_index on Nov-Dec features
full = FreightModel().fit(df)
va = pd.read_csv(ROOT / "validation.csv")
p0 = full.predict(va)
print("\n== stability on validation features (% change in prediction: median / 99th pct / max)")
for name, new in [("distance +1 mile", va.assign(distance=va.distance + 1)),
                  ("weight +1%", va.assign(weight=va.weight * 1.01)),
                  ("market_index +0.01", va.assign(market_index=va.market_index + 0.01))]:
    d = np.abs(full.predict(new) / p0 - 1) * 100
    print(f"  {name:20s} {np.median(d):.3f} / {np.percentile(d, 99):.3f} / {d.max():.3f}")
have = va.market_index.notna().to_numpy()
ref = va.groupby(pd.to_datetime(va.date)).market_index.mean()
blank = va.assign(market_index=np.nan)
for name, pred in [("training median (current default)", full.predict(blank)),
                   ("same-day average", full.predict(blank, market_reference=ref))]:
    e = (pred[have] / p0[have] - 1) * 100
    print(f"  market_index blanked, filled by {name}: mean shift {e.mean():+.2f}%, mean abs {np.abs(e).mean():.2f}%")
print("  validation rows actually missing market_index:", int((~have).sum()))
