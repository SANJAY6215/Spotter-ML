"""Phase 3.1: binary quarter-end flag vs gradual quarter-end ramp.
Ramp SHAPE was chosen from exploratory plots of all labelled data (not blind).
Ramp COEFFICIENT, outlier rule, imputer and scaler are fitted on each window's training rows only."""
import numpy as np
import pandas as pd
from common import load, metrics, OutlierRule, ROOT, SEED
from models import linear, LINEAR_COLS

A_COLS = [c for c in LINEAR_COLS if c != "quote_signal"]
B_COLS = A_COLS + ["day_number"]
QE_MONTHS = [3, 6, 9, 12]
FOLDS = {"Apr-May": "2025-04-01", "May-Jun": "2025-05-01", "Jun-Jul": "2025-06-01",
         "Jul-Aug": "2025-07-01", "Aug-Sep": "2025-08-01", "Sep-Oct": "2025-09-01"}


def qe_feature(d, kind):
    """Calendar-only feature: uses the load date, never a price."""
    in_qe = d.date.dt.month.isin(QE_MONTHS)
    day, n = d.date.dt.day, d.date.dt.days_in_month
    value = {"binary": 1.0,
             "ramp": day / n,                                      # primary: whole month
             "ramp_21d": np.clip((day - (n - 21)) / 21, 0, 1),     # sensitivity: last 3 weeks
             "ramp_sq": (day / n) ** 2}[kind]                      # sensitivity: convex
    return pd.DataFrame({"qe": np.where(in_qe, value, 0.0)}, index=d.index)


def fit_predict(tr, te, kind=None, frozen=True):
    if kind is None:                                               # baseline A
        return linear(tr, te, cols=A_COLS)
    # freeze only the trend number; the quarter-end feature still uses the real date
    scored = te.assign(date=tr.date.max()) if frozen else te
    return linear(tr, scored, cols=B_COLS, extra_train=qe_feature(tr, kind), extra_test=qe_feature(te, kind))


MODELS = {"A: market_index only": dict(kind=None),
          "Frozen + binary flag": dict(kind="binary"),
          "Frozen + gradual ramp": dict(kind="ramp"),
          "Continuing + gradual ramp": dict(kind="ramp", frozen=False)}
EXTRA = {"Continuing + binary flag": dict(kind="binary", frozen=False),
         "sens: frozen + 21-day ramp": dict(kind="ramp_21d"),
         "sens: frozen + squared ramp": dict(kind="ramp_sq")}


def signed_bias(y, p):
    return float(np.mean(p / y - 1) * 100)


df = load()
rows, kept = [], []
for fold, cut in FOLDS.items():
    cut = pd.Timestamp(cut)
    tr, te = df[df.date < cut], df[(df.date >= cut) & (df.date < cut + pd.DateOffset(months=2))]
    rule = OutlierRule().fit(tr)
    clean = (~rule.flag(te)).to_numpy()
    tr = tr[~rule.flag(tr)]
    assert tr.date.max() < te.date.min()
    store = te[["date", "posted_rate"]].assign(fold=fold, clean=clean)
    for name, spec in {**MODELS, **EXTRA}.items():
        p = fit_predict(tr, te, **spec)
        store[name] = p
        y = te.posted_rate.to_numpy()
        rows.append({"model": name, "fold": fold,
                     **metrics(y, p), "bias%": float(np.median(p / y - 1) * 100),   # median: bad labels swamp the mean
                     **metrics(y[clean], p[clean], "clean_"), "clean_bias%": signed_bias(y[clean], p[clean])})
    kept.append(store)
res, pred = pd.DataFrame(rows), pd.concat(kept)
res.to_csv(ROOT / "analysis" / "results_ramp.csv", index=False)

# sanity: the binary model must reproduce Phase 3 exactly
old = pd.read_csv(ROOT / "analysis" / "results_quarter_end.csv")
a = old[old.option == "trend frozen + quarter-end"].set_index("fold").clean_MAE
b = res[res.model == "Frozen + binary flag"].set_index("fold").clean_MAE
assert np.allclose(a[list(FOLDS)], b[list(FOLDS)]), "binary model does not reproduce Phase 3"
print("Phase 3 binary results reproduced.")

for m in ["clean_MAE", "clean_RMSE", "clean_bias%", "MAE", "RMSE", "bias%"]:
    t = res.pivot(index="model", columns="fold", values=m).loc[list(MODELS) + list(EXTRA), list(FOLDS)]
    mean, worst = t.mean(axis=1), t.abs().max(axis=1)
    t["mean6"], t["worst6"] = mean, worst
    print(f"\n{m}\n{t.round(2).to_string()}")

print("\nRamp minus binary clean MAE ($, negative = ramp better), 95% interval from resampling whole days")
rng = np.random.default_rng(SEED)
for fold in FOLDS:
    g = pred[(pred.fold == fold) & pred.clean]
    diff = (g["Frozen + gradual ramp"] - g.posted_rate).abs() - (g["Frozen + binary flag"] - g.posted_rate).abs()
    daily = diff.groupby(g.date).agg(["sum", "count"]).to_numpy()
    idx = rng.integers(0, len(daily), (2000, len(daily)))
    boot = daily[idx, 0].sum(1) / daily[idx, 1].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"  {fold}: {diff.mean():+.2f}  [{lo:+.2f}, {hi:+.2f}]  quarter-end month in test: "
          f"{bool(g.date.dt.month.isin(QE_MONTHS).any())}")

# Does the ramp remove the within-month tilt? June from the May-Jun window, September from Aug-Sep:
# one out-of-sample forecast per quarter-end month, so no month is counted twice.
print("\nWithin quarter-end months, out-of-sample (clean bias % | clean MAE)")
q = pred[pred.clean & (((pred.fold == "May-Jun") & (pred.date.dt.month == 6)) |
                       ((pred.fold == "Aug-Sep") & (pred.date.dt.month == 9)))]
part = pd.cut(q.date.dt.day, [0, 7, 14, 21, 31], labels=["days 1-7", "days 8-14", "days 15-21", "days 22-end"])
for (month, label), g in q.groupby([q.date.dt.month, part], observed=True):
    out = "  ".join(f"{n}: {signed_bias(g.posted_rate, g[n]):+.2f} | {(g[n] - g.posted_rate).abs().mean():.1f}"
                    for n in ["Frozen + binary flag", "Frozen + gradual ramp"])
    print(f"  month {month} {label:11s} {out}")

# Nov-Dec implication: validation FEATURES only, no labels exist
va = load("validation.csv")
full = df[~OutlierRule().fit(df).flag(df)]
base = fit_predict(full, va)
print("\nImplied level vs A, median %, by period")
periods = {"Nov": (va.date.dt.month == 11), "Dec 1-7": (va.date.dt.month == 12) & (va.date.dt.day <= 7),
           "Dec 25-31": (va.date.dt.month == 12) & (va.date.dt.day >= 25)}
for name, spec in list(MODELS.items())[1:]:
    p = fit_predict(full, va, **spec)
    print(f"  {name:28s}", {k: round(float(np.median(p[m] / base[m]) - 1) * 100, 2) for k, m in periods.items()})
