"""Baselines under chronological, random and rolling-origin validation."""
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from common import load, chrono_split, metrics, OutlierRule, ROOT, SEED
from models import BASELINES

df = load()
tr, te = chrono_split(df)
print(f"chronological: train {len(tr)}  test {len(te)}")

def evaluate(tr, te, fit):
    t = time.time()
    pred = fit(tr, te)
    clean = ~OutlierRule().fit(tr).flag(te)          # rule learned on train only
    return {**metrics(te.posted_rate, pred), **metrics(te.posted_rate[clean], pred[clean], "clean_"),
            "secs": time.time() - t}

rows = []
for name, fit in BASELINES.items():
    rows.append({"model": name, "split": "chronological", **evaluate(tr, te, fit)})
    rnd = [evaluate(*train_test_split(df, test_size=len(te), random_state=SEED + i), fit) for i in range(5)]
    rows.append({"model": name, "split": "random (5 seeds)", **pd.DataFrame(rnd).mean().to_dict()})
res = pd.DataFrame(rows)
print(res.round(2).to_string(index=False))
res.to_csv(ROOT / "analysis" / "results_baselines.csv", index=False)

print("\nRolling-origin folds (clean MAE): train on everything before the test window")
folds = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]
out = {}
for a, b in folds:
    f_tr, f_te = df[df.date < a], df[(df.date >= a) & (df.date < b)]
    out[f"test {a[5:7]}-{int(b[5:7]) - 1:02d}"] = {n: evaluate(f_tr, f_te, fn)["clean_MAE"] for n, fn in BASELINES.items()}
print(pd.DataFrame(out).round(1).to_string())
