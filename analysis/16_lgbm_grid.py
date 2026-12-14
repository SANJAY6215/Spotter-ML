"""Fixed grid: 4 time-handling approaches x 3 calendar features, one conservative config."""
import time
import numpy as np
import pandas as pd
from lgbm_lib import *

df = load()
rows, start = [], time.time()
for fold, cut in FOLDS.items():
    tr, te, clean = window(df, cut)
    p = benchmark(tr, te)
    fitted = benchmark(tr, tr)   # training-error reference (frozen trend, as deployed)
    rows.append({"model": "linear benchmark", "fold": fold, **score(tr, te, clean, p, fitted)})
    for trend in TRENDS:
        for cal in CALS:
            p, ptr, _, _ = fit_predict(tr, te, trend, cal)
            rows.append({"model": f"lgbm {trend} / {cal}", "fold": fold, **score(tr, te, clean, p, ptr)})
res = pd.DataFrame(rows)
bench = res[res.model == "linear benchmark"]
assert abs(bench.clean_MAE.mean() - 49.91) < 0.01 and abs(bench.MAE.mean() - 102.24) < 0.01, "benchmark changed"
res.to_csv(ROOT / "analysis" / "results_lgbm_grid.csv", index=False)
pd.set_option("display.width", 250)
print(summarise(res).to_string())
print(f"seconds: {time.time() - start:.0f}")
