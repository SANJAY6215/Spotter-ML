"""Phase 3 step 1: how to set the price level when forecasting ahead (options A/B/C/C2).
Every fit, outlier rule, imputer and level offset uses only rows dated before the test window."""
import numpy as np
import pandas as pd
from common import load, metrics, OutlierRule, ROOT
from models import linear, LINEAR_COLS

df = load()
A_COLS = [c for c in LINEAR_COLS if c != "quote_signal"]
B_COLS = A_COLS + ["day_number"]
WEEKS = [2, 4, 6, 8, 12]
MAIN = {"May-Jun": "2025-05-01", "Jul-Aug": "2025-07-01", "Sep-Oct": "2025-09-01"}
EXTRA = {"Apr-May": "2025-04-01", "Jun-Jul": "2025-06-01", "Aug-Sep": "2025-08-01"}


def predict_all(df, cutoff, horizon_months=2):
    cutoff = pd.Timestamp(cutoff)
    tr = df[df.date < cutoff]
    te = df[(df.date >= cutoff) & (df.date < cutoff + pd.DateOffset(months=horizon_months))]
    rule = OutlierRule().fit(tr)
    clean = ~rule.flag(te)
    tr = tr[~rule.flag(tr)]
    assert tr.date.max() < te.date.min()
    preds, offsets = {}, {}
    for tag, cols in [("A", A_COLS), ("B", B_COLS)]:
        fitted = linear(tr, pd.concat([tr, te]), cols=cols)
        preds[tag] = fitted[len(tr):]
        if tag == "A":
            resid_a, pred_a = np.log(tr.posted_rate / fitted[:len(tr)]), preds["A"]
    # C2: model B's coefficients, with the trend frozen at the last training day
    frozen = lambda d: d.assign(date=tr.date.max())
    both = linear(tr, pd.concat([tr, frozen(tr), frozen(te)]), cols=B_COLS)
    n = len(tr)
    resid_c2 = np.log(tr.posted_rate / both[n:2 * n])     # recent residual vs the frozen level
    resid_b = np.log(tr.posted_rate / both[:n])
    preds["C2 no offset"] = both[2 * n:]
    for k in WEEKS:
        recent = tr.date >= cutoff - pd.Timedelta(weeks=k)
        preds[f"C {k}w"] = pred_a * np.exp(resid_a[recent].mean())
        preds[f"C2 {k}w"] = both[2 * n:] * np.exp(resid_b[recent].mean())
        offsets[k] = resid_a[recent].mean() * 100
    return te, clean, preds, offsets


def score(te, clean, pred):
    out = metrics(te.posted_rate, pred)
    out.update(metrics(te.posted_rate[clean], pred[clean.to_numpy()], "clean_"))
    err = (pred - te.posted_rate) / te.posted_rate * 100
    out["clean_bias%"] = err[clean].mean()
    out["all_median_bias%"] = err.median()   # median: the mean is swamped by bad labels
    return out


rows, level = [], {}
for group, folds in [("main", MAIN), ("extra", EXTRA)]:
    for fold, cutoff in folds.items():
        te, clean, preds, offsets = predict_all(df, cutoff)
        level[fold] = offsets
        rows += [{"group": group, "fold": fold, "option": o, **score(te, clean, p)} for o, p in preds.items()]
res = pd.DataFrame(rows)
res.to_csv(ROOT / "analysis" / "results_abc.csv", index=False)
order = ["A", "B", "C 4w", "C2 4w"]
main = res[res.group == "main"]
for m in ["clean_MAE", "clean_RMSE", "clean_MAPE%", "clean_bias%", "MAE", "RMSE", "MAPE%", "all_median_bias%"]:
    t = main.pivot(index="option", columns="fold", values=m).loc[order, list(MAIN)]
    t["mean"] = t.mean(axis=1); t["worst |.|"] = t[list(MAIN)].abs().max(axis=1)
    print(f"\n{m}\n{t.round(2).to_string()}")

print("\nWindow-length sensitivity (clean MAE)")
t = main.pivot(index="option", columns="fold", values="clean_MAE")[list(MAIN)]
t["mean"] = t.mean(axis=1); t["worst"] = t[list(MAIN)].max(axis=1)
print(t.loc[[f"C {k}w" for k in WEEKS] + ["C2 no offset"] + [f"C2 {k}w" for k in WEEKS]].round(1).to_string())
print("\nA's recent-residual offset (%) by window length:\n", pd.DataFrame(level).loc[WEEKS, list(MAIN)].round(2).to_string())

six = res.pivot(index="option", columns="fold", values="clean_MAE").loc[order, list(MAIN) + list(EXTRA)]
six["mean6"] = six.mean(axis=1); six["worst6"] = six[list(MAIN) + list(EXTRA)].max(axis=1)
print("\nSupplementary: six overlapping 2-month windows (clean MAE)\n" + six.round(1).to_string())

print("\nNested check: pick k using only the 2 months before each cutoff, then score the window")
for fold, cutoff in MAIN.items():
    inner_cut = pd.Timestamp(cutoff) - pd.DateOffset(months=2)
    te, clean, preds, _ = predict_all(df[df.date < cutoff], inner_cut)
    for fam in ["C", "C2"]:
        best = min(WEEKS, key=lambda k: score(te, clean, preds[f"{fam} {k}w"])["clean_MAE"])
        outer = main[(main.fold == fold) & (main.option == f"{fam} {best}w")].clean_MAE.iloc[0]
        print(f"  {fold} {fam}: chose {best}w -> clean MAE {outer:.1f}")

# What would each option do on Nov-Dec? Uses validation FEATURES only; there are no labels.
va = load("validation.csv")
tr = df[~OutlierRule().fit(df).flag(df)]
pa = linear(tr, va, cols=A_COLS)
r = np.log(tr.posted_rate / linear(tr, tr, cols=A_COLS))
pb = linear(tr, va, cols=B_COLS)
frozen = va.assign(date=tr.date.max())
c2 = linear(tr, frozen, cols=B_COLS)
rb = np.log(tr.posted_rate / linear(tr, tr, cols=B_COLS))
last = tr.date >= pd.Timestamp("2025-11-01") - pd.Timedelta(weeks=4)
print("\nNov-Dec price level relative to A (median ratio - 1, %):")
for name, p in [("B", pb), ("C 4w", pa * np.exp(r[last].mean())), ("C2 4w", c2 * np.exp(rb[last].mean()))]:
    for month in (11, 12):
        m = (va.date.dt.month == month).to_numpy()
        print(f"  {name:6s} month {month}: {(np.median(p[m] / pa[m]) - 1) * 100:+.2f}")
