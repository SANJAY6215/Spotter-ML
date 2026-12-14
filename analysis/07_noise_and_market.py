"""Exp D: handling suspect labels. Exp E: value of market_index (and quote_signal)."""
import pandas as pd
from common import load, chrono_split, metrics, OutlierRule, ROOT
from models import linear, LINEAR_COLS

df = load()
tr, te = chrono_split(df)
rule = OutlierRule().fit(tr)
bad_tr, clean_te = rule.flag(tr), ~rule.flag(te)
w = (~bad_tr).astype(float)
print(f"flagged: train {bad_tr.sum()} ({bad_tr.mean():.2%}), test {(~clean_te).sum()} ({(~clean_te).mean():.2%})")

def score(pred):
    return {**metrics(te.posted_rate, pred), **metrics(te.posted_rate[clean_te], pred[clean_te], "clean_")}

def show(title, rows, file):
    t = pd.DataFrame(rows).T.round(2)
    print(f"\n{title}\n{t.to_string()}")
    t.to_csv(ROOT / "analysis" / file)

show("D: label-noise treatment (log target; test Sep-Oct)", {
    "OLS, all training rows": score(linear(tr, te)),
    "OLS, raw target, all rows": score(linear(tr, te, log_target=False)),
    "Huber loss, all rows": score(linear(tr, te, loss="huber")),
    "OLS, flagged rows weight 0": score(linear(tr, te, sample_weight=w)),
}, "results_noise.csv")

base = [c for c in LINEAR_COLS if c not in ("market_index", "quote_signal")]
daily = lambda d: pd.DataFrame({"mi_daily": d.groupby("date").market_index.transform("mean")}, index=d.index)
show("E: market signals (OLS, flagged training rows weight 0)", {
    "no market_index, no quote_signal": score(linear(tr, te, cols=base, sample_weight=w)),
    "+ quote_signal only": score(linear(tr, te, cols=base + ["quote_signal"], sample_weight=w)),
    "+ market_index (row value)": score(linear(tr, te, cols=base + ["market_index"], sample_weight=w)),
    "+ market_index (daily mean)": score(linear(tr, te, cols=base, sample_weight=w,
                                               extra_train=daily(tr), extra_test=daily(te))),
    "+ row MI + quote_signal": score(linear(tr, te, sample_weight=w)),
    "+ daily MI + quote_signal": score(linear(tr, te, cols=base + ["quote_signal"], sample_weight=w,
                                             extra_train=daily(tr), extra_test=daily(te))),
}, "results_market.csv")

print("\nE2: same comparison on the earlier rolling folds (clean MAE)")
for a, b in [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]:
    f_tr, f_te = df[df.date < a], df[(df.date >= a) & (df.date < b)]
    r = OutlierRule().fit(f_tr); f_tr, f_te = f_tr[~r.flag(f_tr)], f_te[~r.flag(f_te)]
    res = {"none": linear(f_tr, f_te, cols=base), "row": linear(f_tr, f_te, cols=base + ["market_index"]),
           "daily": linear(f_tr, f_te, cols=base, extra_train=daily(f_tr), extra_test=daily(f_te))}
    print(f"test from {a[:7]}:", {k: round(metrics(f_te.posted_rate, p)["MAE"], 1) for k, p in res.items()})
