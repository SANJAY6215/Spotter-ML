"""Component 2: feature engineering. Row features use one row only; lane history uses earlier rows only."""
import numpy as np
import pandas as pd

from freight.config import ORIGIN_DATE, QUARTER_END_MONTHS


def quarter_end_ramp(date):
    """0 outside Mar/Jun/Sep/Dec, otherwise day_of_month / days_in_month."""
    value = date.dt.day / date.dt.days_in_month
    return value.where(date.dt.month.isin(QUARTER_END_MONTHS), 0.0).fillna(0.0)


def row_features(df):
    return pd.DataFrame({
        "distance": df["distance"], "log_distance": np.log(df["distance"]), "weight": df["weight"],
        "reefer": (df["equipment"] == "Reefer").astype(int),
        "flatbed": (df["equipment"] == "Flatbed").astype(int),
        "pickup_lat": df["pickup_lat"], "pickup_lon": df["pickup_lon"],
        "delivery_lat": df["delivery_lat"], "delivery_lon": df["delivery_lon"],
        "market_index": df["market_index"],
        "day_number": (df["date"] - ORIGIN_DATE).dt.days,
        "quarter_end": quarter_end_ramp(df["date"]),
    }, index=df.index)


def lane_key(df):
    return df["pickup"] + ">" + df["delivery"]


class LaneHistory:
    """Mean linear-model residual of a directed lane, using ONLY loads dated strictly before the query."""

    def fit(self, df, residuals):
        daily = (pd.DataFrame({"lane": lane_key(df), "date": df["date"], "r": residuals})
                 .groupby(["lane", "date"], as_index=False)["r"].agg(["sum", "count"]))
        daily[["sum", "count"]] = daily.groupby("lane")[["sum", "count"]].cumsum()
        self.table = daily.sort_values("date", kind="stable").reset_index(drop=True)
        return self

    def lookup(self, df):
        """Returns (mean residual, number of earlier loads), aligned to df. No history -> (NaN, 0)."""
        query = pd.DataFrame({"lane": lane_key(df).to_numpy(), "date": df["date"].to_numpy(),
                              "pos": np.arange(len(df))})
        query["date"] = query["date"].astype(self.table["date"].dtype)
        dated = query.dropna(subset=["date"]).sort_values("date", kind="stable")
        hit = pd.merge_asof(dated, self.table, on="date", by="lane", allow_exact_matches=False)
        mean, count = np.full(len(df), np.nan), np.zeros(len(df), dtype=int)
        mean[hit["pos"]] = hit["sum"] / hit["count"]
        count[hit["pos"]] = hit["count"].fillna(0).astype(int)
        return mean, count
