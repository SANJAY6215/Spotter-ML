"""Is the drift stable, accelerating, slowing or reversing? Descriptive, all labelled data."""
import numpy as np
import pandas as pd
from common import load, features, OutlierRule, ROOT, SEED

df = load()
c = df[~OutlierRule().fit(df).flag(df)].reset_index(drop=True)
F = features(c)
base = F[["distance", "log_distance", "weight", "reefer", "flatbed",
          "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].fillna(F.median())
mi = F.market_index.fillna(c.groupby("date").market_index.transform("median"))
y = np.log(c.posted_rate).to_numpy()
month = pd.get_dummies(c.date.dt.month, prefix="m").astype(float)

def fit(*blocks):
    X = np.column_stack([np.ones(len(y))] + [np.asarray(b, float).reshape(len(y), -1) for b in blocks])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    return X, coef

forms = {"MI linear": [mi], "log MI": [np.log(mi)], "MI + MI^2": [mi, mi ** 2]}
levels = {}
for name, f in forms.items():
    X, coef = fit(base, *f, month.drop(columns="m_1"))
    lv = np.r_[0, coef[-9:]]
    levels[name] = (lv - lv.mean()) * 100
t = pd.DataFrame(levels, index=range(1, 11))

# uncertainty: resample whole DAYS, because loads on the same day are not independent
X, _ = fit(base, mi, month.drop(columns="m_1"))
groups = list(c.groupby("date").indices.values())
rng, boot = np.random.default_rng(SEED), []
for _ in range(200):
    idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
    lv = np.r_[0, np.linalg.lstsq(X[idx], y[idx], rcond=None)[0][-9:]]
    boot.append((lv - lv.mean()) * 100)
boot = np.array(boot)
t["95% low"], t["95% high"] = np.percentile(boot, [2.5, 97.5], axis=0)
t["change from prior month"] = t["MI linear"].diff()
print("Price level by month after market_index (%, relative to year average)\n" + t.round(2).to_string())
t.round(3).to_csv(ROOT / "analysis" / "results_monthly_level.csv")
for name, months in [("Jan-Apr", range(1, 5)), ("Apr-Jul", range(4, 8)), ("Jul-Oct", range(7, 11))]:
    m = np.array(list(months)) - 1
    slopes = [np.polyfit(m, b[m], 1)[0] for b in boot]
    print(f"slope {name}: {np.polyfit(m, t['MI linear'].to_numpy()[m], 1)[0]:+.2f}%/month "
          f"(95% {np.percentile(slopes, 2.5):+.2f} to {np.percentile(slopes, 97.5):+.2f})")

# Alternative explanation: prices follow the recent PAST of market_index rather than a calendar trend
daily_mi = df.groupby("date").market_index.mean()
trail = c.date.map(daily_mi.rolling(60, min_periods=1).mean()).to_numpy()
days = (c.date - c.date.min()).dt.days.to_numpy()
print("\nHow well does each explain day-level prices? (std of daily mean residual, %; lower is better)")
for name, blocks in [("MI only", [mi]), ("MI + calendar trend", [mi, days]),
                     ("MI + trailing 60-day MI", [mi, trail]), ("MI + month levels", [mi, month.drop(columns="m_1")])]:
    X2, coef = fit(base, *blocks)
    r = pd.Series(y - X2 @ coef).groupby(c.date).mean()
    print(f"  {name:26s} {r.std() * 100:.3f}")

res = pd.read_csv(ROOT / "analysis" / "results_abc.csv")
print("\nC2 no offset across all six windows (clean MAE):",
      res[res.option == "C2 no offset"].set_index("fold").clean_MAE.round(1).to_dict())
print("its mean6 / worst6:", round(res[res.option == "C2 no offset"].clean_MAE.mean(), 1),
      round(res[res.option == "C2 no offset"].clean_MAE.max(), 1))
