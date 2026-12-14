"""Component 4: LightGBM correction of the linear model's log-residual."""
import lightgbm as lgb

from freight.config import FORBIDDEN_FEATURES, LIGHTGBM_PARAMS, TREE_FEATURES


class ResidualCorrector:
    def fit(self, X, residual):
        assert not FORBIDDEN_FEATURES & set(TREE_FEATURES)
        self.model = lgb.LGBMRegressor(**LIGHTGBM_PARAMS).fit(X[TREE_FEATURES], residual)
        return self

    def predict(self, X):
        return self.model.predict(X[TREE_FEATURES])
