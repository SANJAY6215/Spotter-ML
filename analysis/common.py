"""Shared loading, features, metrics and splits for the Phase 2 experiments."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
SPLIT_DATE = pd.Timestamp("2025-09-01")   # train Jan-Aug, test Sep-Oct


def load(name="train-test.csv"):
    return pd.read_csv(ROOT / name, parse_dates=["date"])


def chrono_split(df):
    return df[df.date < SPLIT_DATE], df[df.date >= SPLIT_DATE]


def features(df, weight_mode="abs"):
    """Row-wise features only: nothing here learns from other rows or from the target."""
    w = df.weight
    if weight_mode == "abs":
        w = w.abs()
    elif weight_mode == "missing":
        w = w.where(w > 0)
    return pd.DataFrame({
        "distance": df.distance, "log_distance": np.log(df.distance), "weight": w,
        "reefer": (df.equipment == "Reefer").astype(int),
        "flatbed": (df.equipment == "Flatbed").astype(int),
        "pickup_lat": df.pickup_lat, "pickup_lon": df.pickup_lon,
        "delivery_lat": df.delivery_lat, "delivery_lon": df.delivery_lon,
        "market_index": df.market_index, "quote_signal": df.quote_signal,
        "dow": df.date.dt.dayofweek, "day_number": (df.date - pd.Timestamp("2025-01-01")).dt.days,
    }, index=df.index)


class OutlierRule:
    """Flags rows whose rate is far from a log-linear distance+equipment fit.
    Fitted on TRAINING rows only; the two-pass fit stops outliers distorting the baseline."""
    COLS = ["log_distance", "reefer", "flatbed"]

    def __init__(self, low=0.7, high=1.4):
        self.low, self.high = low, high

    def fit(self, df):
        X, y = features(df)[self.COLS], np.log(df.posted_rate)
        first = LinearRegression().fit(X, y)
        keep = np.abs(y - first.predict(X)) < np.log(self.high)
        self.model = LinearRegression().fit(X[keep], y[keep])
        return self

    def ratio(self, df):
        return df.posted_rate / np.exp(self.model.predict(features(df)[self.COLS]))

    def flag(self, df):
        r = self.ratio(df)
        return (r < self.low) | (r > self.high)


def metrics(y, pred, prefix=""):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = y - pred
    return {prefix + "MAE": np.abs(err).mean(), prefix + "RMSE": np.sqrt((err ** 2).mean()),
            prefix + "MAPE%": np.mean(np.abs(err) / y) * 100}
