"""Check the packaged pipeline equals the Phase 4 experimental code, and size the in-sample residual effect."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from freight import FreightModel
from freight.config import LINEAR_FEATURES
from freight.features import row_features
from lgbm_lib import FOLDS, window, fit_predict, load, ROOT

df = load()
rows = []
for name, cut in FOLDS.items():
    tr, te, clean = window(df, cut)
    old = fit_predict(tr, te, "hybrid", "ramp", ("lane",), "base")[0]
    cutoff = pd.Timestamp(cut)
    model = FreightModel().fit(df[df.date < cutoff])
    new = model.predict(te.drop(columns="posted_rate"))
    y = te.posted_rate.to_numpy()[clean]
    rows.append({"window": name, "experiment_MAE": np.abs(old[clean] - y).mean(),
                 "pipeline_MAE": np.abs(new[clean] - y).mean(),
                 "max_abs_diff_%": np.abs(new / old - 1).max() * 100,
                 "rows_same": model.report["training_rows"] == len(tr)})
t = pd.DataFrame(rows)
print(t.round(4).to_string(index=False))
print("pipeline mean / worst clean MAE:", round(t.pipeline_MAE.mean(), 2), round(t.pipeline_MAE.max(), 2))

print("\nIn-sample vs out-of-fold linear residuals (training data only, 5 folds of whole days)")
for name, cut in [("first window (Jan-Mar)", "2025-04-01"), ("all training", "2025-11-01")]:
    tr = df[df.date < cut]
    model = FreightModel().fit(tr)
    d = tr[~model.outlier_rule.flag(tr)]
    X = row_features(d)[LINEAR_FEATURES].fillna(model.linear.fill).to_numpy(float)
    ly = np.log(d.posted_rate).to_numpy()
    fold = pd.Series(d.date.factorize()[0] % 5).to_numpy()
    ins = ly - LinearRegression().fit(X, ly).predict(X)
    oof = np.empty_like(ins)
    for k in range(5):
        oof[fold == k] = ly[fold == k] - LinearRegression().fit(X[fold != k], ly[fold != k]).predict(X[fold == k])
    print(f"  {name}: residual std in-sample {ins.std()*100:.4f}% | out-of-fold {oof.std()*100:.4f}% "
          f"| mean abs difference per row {np.abs(ins-oof).mean()*100:.4f}%")
