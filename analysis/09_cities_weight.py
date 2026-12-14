"""Exp F: unseen-city generalisation. Exp G: is abs(weight) justified?"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from common import load, chrono_split, features, metrics, OutlierRule, ROOT, SEED
from models import linear, lgbm_default, median_rpm_equipment, LINEAR_COLS

df = load(); tr, te = chrono_split(df)
rule = OutlierRule().fit(tr); tr, te = tr[~rule.flag(tr)], te[~rule.flag(te)]
cities = np.array(sorted(set(df.pickup) | set(df.delivery)))
rng = np.random.default_rng(SEED)

def city_onehot(train, test):
    cols = {f"c_{c}": (lambda d, c=c: ((d.pickup == c).astype(int) + (d.delivery == c).astype(int))) for c in cities}
    mk = lambda d: pd.DataFrame({k: f(d) for k, f in cols.items()}, index=d.index)
    no_geo = [c for c in LINEAR_COLS if not c.endswith(("_lat", "_lon"))]
    return linear(train, test, cols=no_geo, extra_train=mk(train), extra_test=mk(test))

models = {"median $/mile by equipment": median_rpm_equipment, "linear, coordinates": linear,
          "linear, city one-hot (no coords)": city_onehot, "LightGBM default (diagnostic)": lgbm_default}
res = {m: {"city seen": [], "city unseen": []} for m in models}
for rep in range(5):
    held = set(rng.choice(cities, 8, replace=False))
    touches = lambda d: d.pickup.isin(held) | d.delivery.isin(held)
    test = te[touches(te)]
    for name, fit in models.items():
        for label, train in [("city seen", tr), ("city unseen", tr[~touches(tr)])]:
            res[name][label].append(metrics(test.posted_rate, fit(train, test))["MAE"])
t = pd.DataFrame({m: {k: np.mean(v) for k, v in d.items()} for m, d in res.items()}).T
t["penalty %"] = (t["city unseen"] / t["city seen"] - 1) * 100
print("F: clean MAE on the same Sep-Oct rows, 5 random draws of 8 cities\n" + t.round(2).to_string())
t.round(3).to_csv(ROOT / "analysis" / "results_city.csv")

print("\nG1: |negative| vs positive weight distributions")
va = load("validation.csv")
for name, d in [("train", df), ("validation", va)]:
    neg, pos = -d.weight[d.weight < 0], d.weight[d.weight > 0]
    print(f"  {name}: n_neg={len(neg)} ({len(neg)/len(d):.2%}) median {neg.median():.0f} vs {pos.median():.0f}; "
          f"min/max {neg.min():.0f}/{neg.max():.0f} vs {pos.min():.0f}/{pos.max():.0f}; KS p={ks_2samp(neg, pos).pvalue:.3f}")

print("\nG2: price-vs-weight slope on clean rows (residual from a model WITHOUT weight)")
clean = df[~OutlierRule().fit(df).flag(df)]
cols = [c for c in LINEAR_COLS if c not in ("weight", "quote_signal")] + ["day_number"]
resid = np.log(clean.posted_rate / linear(clean, clean, cols=cols))
for name, m in [("positive rows", clean.weight > 0), ("negative rows (using |w|)", clean.weight < 0)]:
    x, y = clean.weight[m].abs() / 10000, resid[m]
    coef, cov = np.polyfit(x, y, 1, cov=True)
    print(f"  {name}: n={m.sum()}, {coef[0]*100:.2f}% per 10k lb (+/- {1.96*np.sqrt(cov[0,0])*100:.2f})")

print("\nG3: Sep-Oct clean MAE by weight treatment (trained Jan-Aug)")
for mode in ["abs", "missing", "raw"]:
    for label, cols in [("linear", LINEAR_COLS), ("linear+trend", LINEAR_COLS + ["day_number"])]:
        p = linear(tr, te, cols=cols, weight_mode=mode)
        neg = (te.weight < 0).to_numpy()
        print(f"  {mode:8s} {label:13s} all: {metrics(te.posted_rate, p)['MAE']:.2f}   "
              f"negative-weight rows only (n={neg.sum()}): {metrics(te.posted_rate[neg], p[neg])['MAE']:.2f}")
