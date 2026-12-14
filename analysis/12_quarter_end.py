"""Post-hoc hypothesis from 11: a quarter-end premium on top of the climb. Test it out of time."""
import numpy as np
import pandas as pd
from common import load, metrics, OutlierRule, ROOT
from models import linear, LINEAR_COLS

df = load()
A_COLS = [c for c in LINEAR_COLS if c != "quote_signal"]
B_COLS = A_COLS + ["day_number"]
qe = lambda d: pd.DataFrame({"quarter_end": d.date.dt.month.isin([3, 6, 9, 12]).astype(int)}, index=d.index)

# Weekly shape (descriptive): residual after market_index + straight-line trend
c = df[~OutlierRule().fit(df).flag(df)]
r = pd.Series(np.log(c.posted_rate / linear(c, c, cols=B_COLS)), index=c.index)
wk = (r.groupby(c.date.dt.to_period("W")).mean() * 100).round(1)
print("weekly residual %:", {str(k)[5:10]: float(v) for k, v in wk.items()})

folds = {"Apr-May": "2025-04-01", "May-Jun": "2025-05-01", "Jun-Jul": "2025-06-01",
         "Jul-Aug": "2025-07-01", "Aug-Sep": "2025-08-01", "Sep-Oct": "2025-09-01"}
rows = []
for fold, cut in folds.items():
    cut = pd.Timestamp(cut)
    tr, te = df[df.date < cut], df[(df.date >= cut) & (df.date < cut + pd.DateOffset(months=2))]
    rule = OutlierRule().fit(tr); clean = (~rule.flag(te)).to_numpy(); tr = tr[~rule.flag(tr)]
    last = tr.date.max()
    for name, frozen, use_qe in [("trend continues", False, False), ("trend frozen (C2)", True, False),
                                 ("trend continues + quarter-end", False, True),
                                 ("trend frozen + quarter-end", True, True)]:
        # freeze only the trend number; the quarter-end flag still comes from the real date
        score_on = te.assign(date=last) if frozen else te
        extra = dict(extra_train=qe(tr), extra_test=qe(te)) if use_qe else {}
        p = linear(tr, score_on, cols=B_COLS, **extra)
        rows.append({"option": name, "fold": fold, **metrics(te.posted_rate, p),
                     **metrics(te.posted_rate[clean], p[clean], "clean_"),
                     "clean_bias%": np.mean(p[clean] / te.posted_rate[clean] - 1) * 100})
res = pd.DataFrame(rows)
res.to_csv(ROOT / "analysis" / "results_quarter_end.csv", index=False)
abc = pd.read_csv(ROOT / "analysis" / "results_abc.csv")
allr = pd.concat([res, abc[abc.option.isin(["A", "C 4w"])]])
main = ["May-Jun", "Jul-Aug", "Sep-Oct"]
for m in ["clean_MAE", "clean_bias%", "MAE", "RMSE", "MAPE%"]:
    t = allr.pivot(index="option", columns="fold", values=m)[list(folds)]
    t["mean3"], t["mean6"] = t[main].mean(axis=1), t[list(folds)].mean(axis=1)
    t["worst6"] = t[list(folds)].abs().max(axis=1)
    print(f"\n{m}\n{t.round(1).to_string()}")
