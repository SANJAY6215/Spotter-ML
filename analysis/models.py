"""Baseline models. Each takes (train_df, test_df) and returns test predictions."""
import numpy as np
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import features, SEED

LINEAR_COLS = ["distance", "log_distance", "weight", "reefer", "flatbed", "pickup_lat", "pickup_lon",
               "delivery_lat", "delivery_lon", "market_index", "quote_signal"]


def median_rpm(tr, te):
    return np.median(tr.posted_rate / tr.distance) * te.distance.to_numpy()


def median_rpm_equipment(tr, te):
    rpm = (tr.posted_rate / tr.distance).groupby(tr.equipment).median()
    return te.equipment.map(rpm).to_numpy() * te.distance.to_numpy()


def linear(tr, te, cols=LINEAR_COLS, log_target=True, loss="squared", sample_weight=None,
           weight_mode="abs", extra_train=None, extra_test=None):
    Xtr, Xte = features(tr, weight_mode)[cols], features(te, weight_mode)[cols]
    for name in (extra_train.columns if extra_train is not None else []):
        Xtr, Xte = Xtr.assign(**{name: extra_train[name]}), Xte.assign(**{name: extra_test[name]})
    y = np.log(tr.posted_rate) if log_target else tr.posted_rate
    if loss == "huber":   # quadratic for small errors, linear for large ones
        reg = HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=2000)
    else:
        reg = LinearRegression()
    # imputer and scaler are fitted on training rows only (no leakage)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), reg)
    kw = {} if sample_weight is None else {f"{model.steps[-1][0]}__sample_weight": sample_weight}
    model.fit(Xtr, y, **kw)
    pred = model.predict(Xte)
    return np.exp(pred) if log_target else np.clip(pred, 1, None)


def lgbm_default(tr, te):
    """Untuned LightGBM, used only to detect split optimism."""
    cities = sorted(set(tr.pickup) | set(tr.delivery) | set(te.pickup) | set(te.delivery))
    def X(d):
        f = features(d)
        for c in ["pickup", "delivery"]:
            f[c] = d[c].astype(__import__("pandas").CategoricalDtype(cities))
        return f
    m = lgb.LGBMRegressor(random_state=SEED, verbose=-1)
    m.fit(X(tr), np.log(tr.posted_rate))
    return np.exp(m.predict(X(te)))


BASELINES = {
    "median $/mile": median_rpm,
    "median $/mile by equipment": median_rpm_equipment,
    "linear, raw target": lambda tr, te: linear(tr, te, log_target=False),
    "linear, log target": linear,
    "LightGBM default (diagnostic)": lgbm_default,
}
