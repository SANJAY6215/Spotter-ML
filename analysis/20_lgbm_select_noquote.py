"""Model F2: same nested selection as 17, with quote_signal removed (post-hoc amendment, see 19)."""
import json
import time
import numpy as np
import pandas as pd
from lgbm_lib import *
EXTRAS = [e for e in EXTRAS if e != "quote"]

df = load()
rows, choices, start = [], {}, time.time()
for fold, cut in FOLDS.items():
    past = df[df.date < cut]                                    # the window itself is not visible here
    in_tr, in_te, in_clean = window(past, pd.Timestamp(cut) - pd.DateOffset(months=2))
    y = in_te.posted_rate.to_numpy()[in_clean]

    def inner(trend, cal, extras=(), config="base"):
        p = fit_predict(in_tr, in_te, trend, cal, extras, config)[0]
        return np.abs(p[in_clean] - y).mean()

    # 1) time handling + calendar feature
    trend, cal = min([(t, c) for t in TRENDS for c in CALS], key=lambda k: inner(*k))
    best, chosen = inner(trend, cal), []
    # 2) greedy forward selection of extras; keep one only if it helps by at least 0.5%
    while True:
        left = [e for e in EXTRAS if e not in chosen]
        if not left:
            break
        trial = {e: inner(trend, cal, chosen + [e]) for e in left}
        e = min(trial, key=trial.get)
        if trial[e] > best * 0.995:
            break
        chosen.append(e); best = trial[e]
    # 3) hyperparameters
    config = min(CONFIGS, key=lambda c: inner(trend, cal, chosen, c))
    choices[fold] = {"trend": trend, "cal": cal, "extras": chosen, "config": config,
                     "inner_train_rows": len(in_tr), "inner_MAE": round(float(inner(trend, cal, chosen, config)), 2)}
    print(fold, choices[fold], flush=True)

    tr, te, clean = window(df, cut)
    p, ptr, _, _ = fit_predict(tr, te, trend, cal, chosen, config)
    rows.append({"model": "F2: nested, no quote_signal", "fold": fold, **score(tr, te, clean, p, ptr)})

res = pd.DataFrame(rows)
res.to_csv(ROOT / "analysis" / "results_lgbm_selected_noquote.csv", index=False)
(ROOT / "analysis" / "results_lgbm_choices_noquote.json").write_text(json.dumps(choices, indent=2))
pd.set_option("display.width", 250)
print(summarise(res).T.to_string())
print(f"seconds: {time.time() - start:.0f}")
