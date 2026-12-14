"""Phase 4 shared code. Everything learned (outlier rule, imputer, slope, categories,
lane history, trees) comes from the training frame passed in."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LinearRegression
from common import load, features, metrics, OutlierRule, ROOT, SEED
from models import linear, LINEAR_COLS

A_COLS = [c for c in LINEAR_COLS if c != "quote_signal"]
FOLDS = {"Apr-May": "2025-04-01", "May-Jun": "2025-05-01", "Jun-Jul": "2025-06-01",
         "Jul-Aug": "2025-07-01", "Aug-Sep": "2025-08-01", "Sep-Oct": "2025-09-01"}
TRENDS, CALS = ["none", "raw", "detrend", "hybrid"], ["none", "binary", "ramp"]
EXTRAS = ["city", "quote", "daily_mi", "dow", "dom", "lane"]


def P(leaves, depth, lr, n, child, l2):
    return dict(num_leaves=leaves, max_depth=depth, learning_rate=lr, n_estimators=n,
                min_child_samples=child, reg_lambda=l2)


CONFIGS = {"base": P(15, 5, .03, 800, 50, 1), "tiny_reg": P(7, 3, .03, 800, 100, 5),
           "shallow_long": P(7, 3, .05, 1500, 50, 1), "medium": P(31, 6, .03, 800, 50, 1),
           "medium_reg": P(31, 6, .03, 800, 100, 5), "large": P(63, -1, .03, 800, 20, 0),
           "fewer_trees": P(15, 5, .03, 400, 50, 1), "more_trees": P(15, 5, .03, 1600, 50, 1)}


def window(df, cutoff, months=2):
    """Same rows as Phase 3: clean training rows before the cutoff, all rows in the window."""
    cutoff = pd.Timestamp(cutoff)
    tr = df[df.date < cutoff]
    te = df[(df.date >= cutoff) & (df.date < cutoff + pd.DateOffset(months=months))]
    rule = OutlierRule().fit(tr)
    clean = (~rule.flag(te)).to_numpy()
    tr = tr[~rule.flag(tr)]
    assert tr.date.max() < te.date.min()
    return tr, te, clean


def qe_values(d, cal):
    in_qe = d.date.dt.month.isin([3, 6, 9, 12])
    value = 1.0 if cal == "binary" else d.date.dt.day / d.date.dt.days_in_month
    return np.where(in_qe, value, 0.0)


def benchmark(tr, te):
    qe = lambda d: pd.DataFrame({"qe": qe_values(d, "binary")}, index=d.index)
    cols = A_COLS + ["day_number"]
    frozen = lambda d: d.assign(date=tr.date.max())
    return linear(tr, frozen(te), cols=cols, extra_train=qe(tr), extra_test=qe(te))


class Line:
    """Log-linear model: baseline features + day_number + optional quarter-end term."""
    def __init__(self, tr, cal):
        self.cal = cal
        X = self.raw(tr)
        self.fill = X.median()
        self.cols = list(X.columns)
        self.model = LinearRegression().fit(X.fillna(self.fill), np.log(tr.posted_rate))
        self.slope = self.model.coef_[self.cols.index("day_number")]

    def raw(self, d):
        X = features(d)[A_COLS + ["day_number"]]
        return X if self.cal == "none" else X.assign(qe=qe_values(d, self.cal))

    def predict(self, d, freeze_day=None):
        X = self.raw(d)
        if freeze_day is not None:
            X = X.assign(day_number=freeze_day)
        return self.model.predict(X[self.cols].fillna(self.fill))


def lane_history(tr, te, resid):
    """Past-only mean linear-model residual of each lane (strictly earlier dates for training rows)."""
    key = tr.pickup + ">" + tr.delivery
    daily = pd.DataFrame({"lane": key, "date": tr.date, "r": resid}).groupby(["lane", "date"]).r.agg(["sum", "count"])
    past = daily.groupby(level="lane").cumsum() - daily
    past = past["sum"] / past["count"].where(past["count"] > 0)
    train = past.reindex(pd.MultiIndex.from_arrays([key, tr.date])).to_numpy()
    total = daily.groupby(level="lane").sum()
    test = (te.pickup + ">" + te.delivery).map(total["sum"] / total["count"]).to_numpy()
    return train, test


def fit_predict(tr, te, trend="hybrid", cal="binary", extras=(), config="base", seed=SEED):
    """Returns (test prediction, train prediction, fitted model, test feature frame)."""
    day = lambda d: features(d).day_number.to_numpy()
    last = day(tr).max()
    line = Line(tr, cal)
    cities = pd.CategoricalDtype(sorted(set(tr.pickup) | set(tr.delivery)))   # unseen city -> missing

    def X(d):
        f = features(d)[A_COLS].copy()
        if cal != "none":
            f["quarter_end"] = qe_values(d, cal)
        if trend == "raw":
            f["day_number"] = day(d)
        if "city" in extras:
            f["pickup_city"], f["delivery_city"] = d.pickup.astype(cities), d.delivery.astype(cities)
        if "quote" in extras:
            f["quote_signal"] = d.quote_signal
        if "daily_mi" in extras:   # uses that day's load FEATURES, never prices
            f["daily_market_index"] = d.groupby("date").market_index.transform("mean")
        if "dow" in extras:
            f["weekday"] = d.date.dt.dayofweek
        if "dom" in extras:
            f["day_of_month"] = d.date.dt.day
        return f

    Xtr, Xte = X(tr), X(te)
    if "lane" in extras:
        Xtr["lane_history"], Xte["lane_history"] = lane_history(tr, te, np.log(tr.posted_rate) - line.predict(tr))

    # offset = the part of log(price) that the trees do NOT learn
    if trend == "hybrid":
        off_tr, off_te = line.predict(tr), line.predict(te, freeze_day=last)
    elif trend == "detrend":
        off_tr, off_te = line.slope * (day(tr) - last), np.zeros(len(te))
    else:
        off_tr, off_te = np.zeros(len(tr)), np.zeros(len(te))
    model = lgb.LGBMRegressor(**CONFIGS[config], random_state=seed, deterministic=True,
                              force_row_wise=True, n_jobs=4, verbose=-1)
    model.fit(Xtr, np.log(tr.posted_rate) - off_tr)
    return np.exp(model.predict(Xte) + off_te), np.exp(model.predict(Xtr) + off_tr), model, Xte


def score(tr, te, clean, pred, pred_train):
    y = te.posted_rate.to_numpy()
    out = metrics(y, pred)
    out["bias%"] = float(np.median(pred / y - 1) * 100)
    out.update(metrics(y[clean], pred[clean], "clean_"))
    out["clean_bias%"] = float(np.mean(pred[clean] / y[clean] - 1) * 100)
    out["train_MAE"] = float(np.abs(tr.posted_rate.to_numpy() - pred_train).mean())
    return out


def summarise(res, by="model", order=None):
    out = []
    for name, g in res.groupby(by, sort=False):
        g = g.set_index("fold").loc[list(FOLDS)]
        out.append({by: name, **g.clean_MAE.round(1).to_dict(), "mean": g.clean_MAE.mean(),
                    "worst": g.clean_MAE.max(), "std": g.clean_MAE.std(), "all_MAE": g.MAE.mean(),
                    "clean_RMSE": g.clean_RMSE.mean(), "bias%": g["clean_bias%"].mean(),
                    "max|bias|": g["clean_bias%"].abs().max(), "train_MAE": g.train_MAE.mean(),
                    "test/train": g.clean_MAE.mean() / g.train_MAE.mean()})
    t = pd.DataFrame(out).set_index(by)
    return (t.loc[order] if order else t).round(2)
