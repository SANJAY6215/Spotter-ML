"""Every frozen choice lives here. quote_signal is deliberately absent (see PHASE4_LIGHTGBM.md)."""
import pandas as pd

SEED = 42
ORIGIN_DATE = pd.Timestamp("2025-01-01")        # day_number is counted from here
QUARTER_END_MONTHS = (3, 6, 9, 12)
EQUIPMENT = ("Dry Van", "Reefer", "Flatbed")

BASE_FEATURES = ["distance", "log_distance", "weight", "reefer", "flatbed",
                 "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index"]
LINEAR_FEATURES = BASE_FEATURES + ["day_number", "quarter_end"]
TREE_FEATURES = BASE_FEATURES + ["quarter_end", "lane_history"]
FORBIDDEN_FEATURES = {"quote_signal", "posted_rate", "load_id"}

LIGHTGBM_PARAMS = dict(num_leaves=15, max_depth=5, learning_rate=0.03, n_estimators=800,
                       min_child_samples=50, reg_lambda=1, random_state=SEED,
                       deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1)

# Label-noise rule: rate / (distance+equipment expectation) outside this band is not used for training
OUTLIER_LOW, OUTLIER_HIGH = 0.7, 1.4
