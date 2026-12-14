"""What each candidate implies for Nov-Dec. Validation FEATURES only; there are no labels."""
import numpy as np
from common import load, OutlierRule
from models import linear, LINEAR_COLS
import pandas as pd

df, va = load(), load("validation.csv")
tr = df[~OutlierRule().fit(df).flag(df)]
A = [c for c in LINEAR_COLS if c != "quote_signal"]; B = A + ["day_number"]
qe = lambda d: pd.DataFrame({"quarter_end": d.date.dt.month.isin([3, 6, 9, 12]).astype(int)}, index=d.index)
base = linear(tr, va, cols=A)
frozen = va.assign(date=tr.date.max())
cands = {"trend frozen (C2)": linear(tr, frozen, cols=B),
         "trend frozen + quarter-end": linear(tr, va.assign(date=tr.date.max()), cols=B,
                                              extra_train=qe(tr), extra_test=qe(va)),
         "trend continues + quarter-end": linear(tr, va, cols=B, extra_train=qe(tr), extra_test=qe(va))}
for name, p in cands.items():
    print(f"{name:32s}", {m: round(float(np.median(p[va.date.dt.month == m] / base[va.date.dt.month == m]) - 1) * 100, 2)
                          for m in (11, 12)}, "% vs A")
