"""Component 6: label-noise rule, metrics and walk-forward evaluation."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


class OutlierRule:
    """Flags rates far from a distance+equipment expectation. Fit on training rows only."""

    @staticmethod
    def _x(df):
        return np.column_stack([np.log(df["distance"]), df["equipment"] == "Reefer",
                                df["equipment"] == "Flatbed"]).astype(float)

    def fit(self, df):
        from freight.config import OUTLIER_HIGH, OUTLIER_LOW
        self.low, self.high = OUTLIER_LOW, OUTLIER_HIGH
        X, y = self._x(df), np.log(df["posted_rate"]).to_numpy()
        first = LinearRegression().fit(X, y)
        keep = np.abs(y - first.predict(X)) < np.log(self.high)   # second pass without gross errors
        self.model = LinearRegression().fit(X[keep], y[keep])
        return self

    def flag(self, df):
        ratio = df["posted_rate"].to_numpy() / np.exp(self.model.predict(self._x(df)))
        return (ratio < self.low) | (ratio > self.high)


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    error = predicted - actual
    return {"MAE": np.abs(error).mean(), "RMSE": np.sqrt((error ** 2).mean()),
            "MAPE%": np.mean(np.abs(error) / actual) * 100,
            "median_bias%": np.median(error / actual) * 100, "rows": len(actual)}


def walk_forward(df, cutoffs, months=2):
    """For each cutoff: train on everything before it, predict the next `months`.
    Returns one row per test load with the prediction and a training-fitted `clean` flag."""
    from freight.pipeline import FreightModel
    out = []
    for name, cutoff in cutoffs.items():
        cutoff = pd.Timestamp(cutoff)
        train = df[df["date"] < cutoff]
        test = df[(df["date"] >= cutoff) & (df["date"] < cutoff + pd.DateOffset(months=months))]
        assert train["date"].max() < test["date"].min()
        model = FreightModel().fit(train)
        result = test.join(model.predict(test, details=True))
        result["clean"] = ~model.outlier_rule.flag(test)
        result["window"] = name
        result["lane_train_count"] = result["lane_history_count"]
        out.append(result)
    return pd.concat(out)
