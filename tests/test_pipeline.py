"""Run:  python -m unittest discover -s tests -v"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from freight import FreightModel, data
from freight.config import TREE_FEATURES, LINEAR_FEATURES
from freight.features import quarter_end_ramp

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = pd.Timestamp("2025-09-01")


def setUpModule():
    global RAW, TRAIN, NEW, MODEL, BASE
    RAW = pd.read_csv(ROOT / "train-test.csv")
    dates = pd.to_datetime(RAW["date"])
    TRAIN = RAW[dates < CUTOFF]
    NEW = RAW[dates >= CUTOFF].head(500).drop(columns="posted_rate").reset_index(drop=True)
    MODEL = FreightModel().fit(TRAIN)
    BASE = MODEL.predict(NEW)


def changed(**values):
    row = NEW.head(20).copy()
    for k, v in values.items():
        row[k] = v
    return MODEL.predict(row, details=True)


class Leakage(unittest.TestCase):
    def test_forbidden_columns_not_used(self):
        self.assertNotIn("quote_signal", TREE_FEATURES + LINEAR_FEATURES)
        poisoned = NEW.assign(quote_signal=999.0, posted_rate=1.0)
        np.testing.assert_array_equal(MODEL.predict(poisoned), BASE)

    def test_future_prices_cannot_change_the_model(self):
        future = RAW.copy()
        later = pd.to_datetime(future["date"]) >= CUTOFF
        future.loc[later, "posted_rate"] *= 3
        again = FreightModel().fit(future[pd.to_datetime(future["date"]) < CUTOFF])
        np.testing.assert_array_equal(again.predict(NEW), BASE)

    def test_lane_history_uses_strictly_earlier_loads(self):
        table = MODEL.lanes.table
        lane, group = max(table.groupby("lane"), key=lambda g: len(g[1]))
        pickup, delivery = lane.split(">")
        query = pd.DataFrame({"pickup": pickup, "delivery": delivery, "date": group["date"].to_numpy()})
        mean, count = MODEL.lanes.lookup(query)
        self.assertEqual(count[0], 0)                        # first day has no past
        self.assertTrue(np.isnan(mean[0]))
        np.testing.assert_array_equal(count[1:], group["count"].to_numpy()[:-1])

    def test_ramp_values(self):
        d = pd.Series(pd.to_datetime(["2025-09-01", "2025-09-30", "2025-10-15", "2025-12-31", None]))
        np.testing.assert_allclose(quarter_end_ramp(d), [1 / 30, 1, 0, 1, 0])


class MessyInput(unittest.TestCase):
    def check(self, result, flag):
        self.assertTrue((result["predicted_rate"] > 0).all() and np.isfinite(result["predicted_rate"]).all())
        if flag:
            self.assertTrue(result["warnings"].str.contains(flag).all(), result["warnings"].iloc[0])

    def test_missing_values(self):
        self.check(changed(weight=np.nan), "weight_missing")
        self.check(changed(weight=0), "weight_missing")
        self.check(changed(pickup_lat=np.nan, pickup_lon=np.nan), None)       # filled from city table

    def test_missing_market_index(self):
        self.check(changed(market_index=np.nan), "market_index_missing")
        self.check(MODEL.predict(NEW.head(20).drop(columns="market_index"), details=True), "market_index_missing")
        ref = pd.Series(0.9, index=pd.to_datetime(NEW["date"].unique()))
        out = MODEL.predict(NEW.head(20).assign(market_index=np.nan), market_reference=ref, details=True)
        self.check(out, "market_index_same_day")

    def test_market_fallback_order_and_no_future(self):
        loads = pd.DataFrame({"date": ["2025-11-02", "2025-11-02", "2025-11-02", "2025-11-05"],
                              "market_index": [0.8, 1.0, np.nan, 2.0], "posted_rate": [1, 2, 3, 4]})
        ref = data.build_market_reference(loads)
        self.assertAlmostEqual(ref[pd.Timestamp("2025-11-02")], 0.9)       # ignores the missing value
        dates = pd.to_datetime(pd.Series(["2025-11-02", "2025-11-04", "2025-11-01", None]))
        filled, same, earlier = data.fill_market_index(pd.Series([np.nan] * 4), dates, ref)
        np.testing.assert_allclose(filled, [0.9, 0.9, np.nan, np.nan])     # never the later 2.0
        self.assertEqual(list(same), [True, False, False, False])
        self.assertEqual(list(earlier), [False, True, False, False])

    def test_market_fallback_keeps_present_values_and_handles_empty_reference(self):
        rows = NEW.head(20)
        ref = data.build_market_reference(rows.assign(market_index=np.nan))   # no values at all
        self.assertEqual(len(ref), 0)
        np.testing.assert_array_equal(MODEL.predict(rows, market_reference=ref), BASE[:20])
        other = pd.Series(5.0, index=pd.to_datetime(rows["date"].unique()))
        present = rows["market_index"].notna().to_numpy()
        np.testing.assert_array_equal(MODEL.predict(rows, market_reference=other)[present], BASE[:20][present])

    def test_invalid_distance(self):
        for bad in [0, -5, np.nan, "abc", np.inf]:
            self.check(changed(distance=bad), "distance_estimated")
        self.check(changed(distance=50000), "distance_outside_training")

    def test_unseen_lane_and_city(self):
        out = changed(pickup="Atlantis", delivery="Nowhere", pickup_lat=np.nan, pickup_lon=np.nan,
                      delivery_lat=np.nan, delivery_lon=np.nan)
        self.check(out, "new_pickup_city")
        self.check(out, "coords_imputed")
        self.assertTrue((out["lane_history_count"] == 0).all())

    def test_other_bad_values(self):
        self.check(changed(equipment="Tanker"), "unknown_equipment")
        self.check(changed(date="not a date"), "missing_date")
        self.check(changed(date="2025-03-01"), "not_after_training")
        np.testing.assert_array_equal(changed(equipment="  dry van ")["predicted_rate"],
                                      changed(equipment="Dry Van")["predicted_rate"])

    def test_missing_column_and_empty_input_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "distance"):
            MODEL.predict(NEW.drop(columns="distance"))
        with self.assertRaisesRegex(ValueError, "no rows"):
            MODEL.predict(NEW.head(0))


class Duplicates(unittest.TestCase):
    def test_duplicate_training_rows_are_dropped(self):
        _, report = data.validate_training(pd.concat([TRAIN, TRAIN.head(100)]))
        self.assertEqual(report["exact_duplicates_dropped"], 100)

    def test_conflicting_ids_are_rejected(self):
        clash = TRAIN.head(100).assign(posted_rate=lambda d: d["posted_rate"] + 1)
        with self.assertRaisesRegex(ValueError, "load_id"):
            data.validate_training(pd.concat([TRAIN, clash]))

    def test_duplicate_prediction_rows_get_identical_output(self):
        twice = MODEL.predict(pd.concat([NEW.head(5), NEW.head(5)]))
        np.testing.assert_allclose(twice[:5], twice[5:], rtol=1e-12)      # float rounding only


class Stability(unittest.TestCase):
    def test_retraining_is_deterministic(self):
        np.testing.assert_array_equal(FreightModel().fit(TRAIN).predict(NEW), BASE)

    def test_order_and_batch_independent(self):
        shuffled = NEW.sample(frac=1, random_state=1)
        np.testing.assert_allclose(MODEL.predict(shuffled), BASE[shuffled.index])
        single = np.array([MODEL.predict(NEW.iloc[[i]])[0] for i in range(20)])
        np.testing.assert_allclose(single, BASE[:20])

    def test_saved_model_predicts_the_same(self):
        with tempfile.TemporaryDirectory() as folder:
            MODEL.save(Path(folder) / "m.joblib")
            np.testing.assert_array_equal(FreightModel.load(Path(folder) / "m.joblib").predict(NEW), BASE)


if __name__ == "__main__":
    unittest.main()
