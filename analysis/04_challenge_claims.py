"""Exp A: is the label noise predictable? Exp A2: is the market_index signal confounded?"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import load, features, OutlierRule, SEED

df = load()
rule = OutlierRule().fit(df)          # diagnostic on all labelled data; not used for scoring
r, flag = rule.ratio(df), rule.flag(df)
print("A1 flagged rows: %d (%.2f%%)  high=%d low=%d" % (flag.sum(), flag.mean() * 100, (r > 1.4).sum(), (r < 0.7).sum()))
bins = [0, .15, .25, .35, .5, .6, .7, .8, .9, 1.1, 1.25, 1.4, 1.7, 2, 3, 4, 5, 6, 9]
print("ratio histogram:", {str(k): int(v) for k, v in pd.cut(r, bins).value_counts().sort_index().items()})

X = features(df)
for c in ["pickup", "delivery"]:
    X[c] = df[c].astype("category")
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
for name, target in [("high outliers", r > 1.4), ("low outliers", r < 0.7)]:
    clf = lgb.LGBMClassifier(n_estimators=100, num_leaves=7, learning_rate=0.03, random_state=SEED, verbose=-1)
    p = cross_val_predict(clf, X, target, cv=cv, method="predict_proba")[:, 1]
    print(f"A2 AUC predicting {name}: {roc_auc_score(target, p):.3f}")

print("\nA3 flagged vs normal feature means:")
print(features(df).groupby(flag).mean().T.round(3).to_string())

# market_index: remove distance/equipment, then check it under progressively stricter controls
c = df[~flag].copy()
c["rel"] = np.log(r[~flag])
daily = c.groupby("date")[["rel", "market_index"]].mean()
daily["dow"], daily["month"] = daily.index.dayofweek, daily.index.month
print("\nB1 daily corr raw: %.3f" % daily.rel.corr(daily.market_index))
for label, keys in [("day-of-week removed", ["dow"]), ("month removed", ["month"]), ("month + dow removed", ["month", "dow"])]:
    D = pd.get_dummies(daily[keys].astype(str)).astype(float)
    res = lambda col: daily[col] - LinearRegression().fit(D, daily[col]).predict(D)
    print("B1 daily corr, %s: %.3f" % (label, res("rel").corr(res("market_index"))))
dm = c.groupby("date").market_index.transform("mean")
print("B2 row corr with daily-mean MI: %.3f | with within-day deviation: %.3f"
      % (c.rel.corr(dm), c.rel.corr(c.market_index - dm)))
