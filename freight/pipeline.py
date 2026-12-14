"""Component 5: training and prediction. One object holds everything learned."""
import joblib
import numpy as np
import pandas as pd

from freight import data
from freight.evaluate import OutlierRule
from freight.features import LaneHistory, row_features
from freight.linear_base import LinearBase
from freight.residual import ResidualCorrector


class FreightModel:
    def fit(self, raw):
        df, report = data.validate_training(raw)
        self.outlier_rule = OutlierRule().fit(df)
        noisy = self.outlier_rule.flag(df)
        df = df[~noisy].reset_index(drop=True)
        report["noisy_labels_excluded"] = int(noisy.sum())
        report["training_rows"] = len(df)

        coords = pd.concat([df[[f"{s}", f"{s}_lat", f"{s}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
                            for s in ["pickup", "delivery"]])
        road = df["distance"] / data.haversine_miles(df)
        self.reference = {
            "cities": coords.groupby("city")[["lat", "lon"]].median(),
            "road_factor": float(road.replace(np.inf, np.nan).median()),
            "median_coords": df[data.COORDS].median(),
            "median_distance": float(df["distance"].median()),
            "min_distance": float(df["distance"].min()), "max_distance": float(df["distance"].max()),
            "train_end": df["date"].max(),
        }

        X = row_features(df)
        log_rate = np.log(df["posted_rate"])
        self.linear = LinearBase().fit(X, log_rate)
        residual = log_rate - self.linear.predict(X, freeze_trend=False)
        self.lanes = LaneHistory().fit(df, residual.to_numpy())
        X["lane_history"], _ = self.lanes.lookup(df)        # strictly earlier loads only
        self.trees = ResidualCorrector().fit(X, residual)
        self.report = report
        return self

    def predict(self, raw, market_reference=None, details=False):
        if len(raw) == 0:
            raise ValueError("no rows to predict")
        df, warnings = data.prepare_inference(raw, self.reference, market_reference)
        X = row_features(df)
        X["lane_history"], seen = self.lanes.lookup(df)
        base = self.linear.predict(X, freeze_trend=True)
        correction = self.trees.predict(X)
        rate = np.exp(base + correction)
        if not (np.isfinite(rate).all() and (rate > 0).all()):
            raise RuntimeError("model produced a non-finite or non-positive rate")
        if not details:
            return rate
        return pd.DataFrame({"predicted_rate": rate, "linear_rate": np.exp(base),
                             "correction_pct": (np.exp(correction) - 1) * 100,
                             "lane_history_count": seen, "warnings": warnings.to_numpy()}, index=raw.index)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)      # only load model files you created yourself
