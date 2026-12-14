"""Component 3: log-linear base prediction with the time trend held at the last training day."""
import numpy as np
from sklearn.linear_model import LinearRegression

from freight.config import LINEAR_FEATURES


class LinearBase:
    def fit(self, X, log_rate):
        self.fill = X[LINEAR_FEATURES].median()          # training rows only
        self.last_day = float(X["day_number"].max())
        self.model = LinearRegression().fit(X[LINEAR_FEATURES].fillna(self.fill), log_rate)
        return self

    def predict(self, X, freeze_trend):
        Z = X[LINEAR_FEATURES]
        if freeze_trend:                                 # forecasting: no extrapolation of the trend
            Z = Z.assign(day_number=self.last_day)
        return self.model.predict(Z.fillna(self.fill))
