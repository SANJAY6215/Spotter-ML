"""Diagnostics. The fixed recipe (hybrid, ramp, lane, base settings) is chosen for inspection only:
its parts were seen to work on these windows, so its scores are exploratory."""
import json
import numpy as np
import pandas as pd
from lgbm_lib import *

pd.set_option("display.width", 250)
df = load()
RECIPE = dict(trend="hybrid", cal="ramp", extras=("lane",), config="base")
windows = {f: window(df, c) for f, c in FOLDS.items()}

def run(**kw):
    rows = []
    for fold, (tr, te, clean) in windows.items():
        p, ptr, _, _ = fit_predict(tr, te, **kw)
        rows.append({"fold": fold, **score(tr, te, clean, p, ptr)})
    return pd.DataFrame(rows)

def brief(r):
    return {"mean": r.clean_MAE.mean(), "worst": r.clean_MAE.max(), "all_MAE": r.MAE.mean(),
            "test/train": r.clean_MAE.mean() / r.train_MAE.mean()}

print("1) Ablation on hybrid + ramp (exploratory)")
ab = {"no extras": brief(run(trend="hybrid", cal="ramp"))}
for e in [e for e in EXTRAS if e != "quote"]:
    ab[f"+ {e}"] = brief(run(trend="hybrid", cal="ramp", extras=(e,)))
for cal in CALS:
    ab[f"+ lane, quarter-end={cal}"] = brief(run(trend="hybrid", cal=cal, extras=("lane",)))
ab = pd.DataFrame(ab).T; print(ab.round(2).to_string()); ab.to_csv(ROOT / "analysis" / "results_lgbm_ablation.csv")

print("\n2) Hyperparameter sensitivity of the recipe")
hp = pd.DataFrame({c: brief(run(**{**RECIPE, "config": c})) for c in CONFIGS}).T
print(hp.round(2).to_string()); hp.to_csv(ROOT / "analysis" / "results_lgbm_hyper.csv")

print("\n3) Permutation importance on test windows: rise in clean MAE ($) when a feature is shuffled")
rng, imp, gain, corr_size = np.random.default_rng(SEED), [], [], []
for fold, (tr, te, clean) in windows.items():
    p, _, model, Xte = fit_predict(tr, te, **RECIPE)
    y = te.posted_rate.to_numpy()
    raw = model.predict(Xte)
    offset = np.log(p) - raw
    base = np.abs(p - y)[clean].mean()
    d = {}
    for col in Xte.columns:
        shuffled = Xte.copy()
        shuffled[col] = shuffled[col].iloc[rng.permutation(len(shuffled))].to_numpy()
        d[col] = np.abs(np.exp(model.predict(shuffled) + offset) - y)[clean].mean() - base
    imp.append(d)
    gain.append(pd.Series(model.booster_.feature_importance("gain"), index=Xte.columns) / model.booster_.feature_importance("gain").sum())
    corr_size.append(np.abs(np.exp(raw) - 1).mean() * 100)
table = pd.DataFrame({"perm_$": pd.DataFrame(imp).mean(), "gain_share_%": pd.concat(gain, axis=1).mean(axis=1) * 100})
table = table.sort_values("perm_$", ascending=False)
print(table.round(2).to_string()); table.to_csv(ROOT / "analysis" / "results_lgbm_importance.csv")
print("average size of the trees' correction to the linear prediction: %.2f%%" % np.mean(corr_size))

print("\n4) F2 minus benchmark, clean MAE ($), 95% interval from resampling whole days")
choices = json.loads((ROOT / "analysis" / "results_lgbm_choices_noquote.json").read_text())
for fold, (tr, te, clean) in windows.items():
    c = choices[fold]
    p = fit_predict(tr, te, c["trend"], c["cal"], c["extras"], c["config"])[0]
    y = te.posted_rate.to_numpy()
    diff = pd.Series((np.abs(p - y) - np.abs(benchmark(tr, te) - y))[clean])
    daily = diff.groupby(te.date.to_numpy()[clean]).agg(["sum", "count"]).to_numpy()
    idx = rng.integers(0, len(daily), (2000, len(daily)))
    lo, hi = np.percentile(daily[idx, 0].sum(1) / daily[idx, 1].sum(1), [2.5, 97.5])
    print(f"  {fold}: {diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")

print("\n5) Unseen cities, Sep-Oct rows touching 8 held-out cities, 5 draws (clean MAE)")
tr, te, clean = windows["Sep-Oct"]
cities = np.array(sorted(set(df.pickup) | set(df.delivery)))
rng, out = np.random.default_rng(SEED), []
for _ in range(5):
    held = set(rng.choice(cities, 8, replace=False))
    touch = lambda d: d.pickup.isin(held) | d.delivery.isin(held)
    mask = (touch(te) & clean).to_numpy() if hasattr(clean, "to_numpy") else touch(te).to_numpy() & clean
    test, y = te[mask], te.posted_rate.to_numpy()[mask]
    r = {}
    for label, train in [("seen", tr), ("unseen", tr[~touch(tr)])]:
        r[f"linear {label}"] = np.abs(benchmark(train, test) - y).mean()
        r[f"lgbm recipe {label}"] = np.abs(fit_predict(train, test, **RECIPE)[0] - y).mean()
    out.append(r)
print(pd.DataFrame(out).mean().round(2).to_string())

print("\n6) Nov-Dec: recipe vs linear benchmark (validation FEATURES only; neither is verifiable)")
va, full = load("validation.csv"), df[~OutlierRule().fit(df).flag(df)]
ratio = pd.Series((fit_predict(full, va, **RECIPE)[0] / benchmark(full, va) - 1) * 100)
print(ratio.groupby(va.date.dt.month).describe()[["mean", "std", "min", "max"]].round(2).to_string())
seen = set(full.pickup) | set(full.delivery)
new = (~va.pickup.isin(seen) | ~va.delivery.isin(seen))
print("mean absolute gap, rows with unseen city: %.2f%% | other rows: %.2f%%" % (ratio[new].abs().mean(), ratio[~new].abs().mean()))
