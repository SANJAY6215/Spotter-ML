"""Component 1: loading, validating and cleaning input data."""
import numpy as np
import pandas as pd

from freight.config import EQUIPMENT

COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
REQUIRED = ["pickup", "delivery", "distance", "equipment", "date"]


def load_csv(path):
    return pd.read_csv(path)


def require_columns(df, columns):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")


def _standardise(df):
    """Type coercion shared by training and prediction, so both see identical values."""
    out = df.copy()
    for c in ["pickup", "delivery", "equipment"]:
        out[c] = out[c].astype("string").str.strip().fillna("").astype(object)
    lookup = {e.lower(): e for e in EQUIPMENT}
    out["equipment"] = out["equipment"].map(lambda v: lookup.get(v.lower(), v))
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    for c in ["distance", "weight", "market_index", *COORDS]:
        out[c] = pd.to_numeric(out[c], errors="coerce") if c in out else np.nan
        out[c] = out[c].where(np.isfinite(out[c]))
    out["weight"] = out["weight"].abs().where(out["weight"] != 0)   # negative weight = sign error
    out["market_index"] = out["market_index"].where(out["market_index"] > 0)
    return out


def haversine_miles(df):
    a, b, c, d = (np.radians(df[k].to_numpy(float)) for k in COORDS)
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


def validate_training(df):
    """Strict: training rows must be complete where it matters. Returns (clean frame, report)."""
    require_columns(df, REQUIRED + ["posted_rate"])
    out = _standardise(df)
    out["posted_rate"] = pd.to_numeric(out["posted_rate"], errors="coerce")
    report = {"input_rows": len(out)}

    value_cols = [c for c in out.columns if c != "load_id"]
    out = out[~out.duplicated(value_cols)]
    report["exact_duplicates_dropped"] = report["input_rows"] - len(out)
    if "load_id" in out and out["load_id"].duplicated().any():
        raise ValueError("training data has the same load_id with different values")

    valid = ((out["distance"] > 0) & (out["posted_rate"] > 0) & out["date"].notna()
             & out["equipment"].isin(EQUIPMENT) & (out["pickup"] != "") & (out["delivery"] != ""))
    report["invalid_rows_dropped"] = int((~valid).sum())
    if valid.sum() < 1000:
        raise ValueError(f"only {int(valid.sum())} usable training rows")
    return out[valid].reset_index(drop=True), report


def prepare_inference(df, reference, market_reference=None):
    """Lenient: never drops a row. Fills what it can and records a warning for every substitution.
    `reference` holds facts learned in training; `market_reference` is an optional date -> market_index Series."""
    require_columns(df, REQUIRED)
    out = _standardise(df)
    out.index = df.index
    flags = {}
    cities = reference["cities"]
    for side in ["pickup", "delivery"]:
        flags[f"new_{side}_city"] = ~out[side].isin(cities.index)
        for axis in ["lat", "lon"]:
            col = f"{side}_{axis}"
            out[col] = out[col].fillna(out[side].map(cities[axis]))
    flags["coords_imputed"] = out[COORDS].isna().any(axis=1)
    bad_distance = ~(out["distance"] > 0)
    estimate = pd.Series(haversine_miles(out) * reference["road_factor"], index=out.index)
    flags["distance_estimated"] = bad_distance
    out.loc[bad_distance, "distance"] = estimate[bad_distance].where(estimate[bad_distance] > 0)
    out["distance"] = out["distance"].fillna(reference["median_distance"])
    for c in COORDS:
        out[c] = out[c].fillna(reference["median_coords"][c])

    flags["distance_outside_training"] = ((out["distance"] < reference["min_distance"]) |
                                          (out["distance"] > reference["max_distance"]))
    flags["unknown_equipment"] = ~out["equipment"].isin(EQUIPMENT)
    flags["missing_date"] = out["date"].isna()
    flags["not_after_training"] = out["date"] <= reference["train_end"]
    flags["weight_missing"] = out["weight"].isna()
    flags["market_index_missing"] = out["market_index"].isna()
    if market_reference is not None:
        out["market_index"], flags["market_index_same_day"], flags["market_index_earlier_day"] = (
            fill_market_index(out["market_index"], out["date"], market_reference))

    table = pd.DataFrame(flags)
    warnings = table.apply(lambda row: ";".join(table.columns[row.to_numpy()]), axis=1)
    return out, warnings


def build_market_reference(df):
    """Daily mean of the AVAILABLE market_index values of a batch of loads. Reads only date and market_index."""
    require_columns(df, ["date", "market_index"])
    value = pd.to_numeric(df["market_index"], errors="coerce")
    value = value.where(np.isfinite(value) & (value > 0))
    daily = value.groupby(pd.to_datetime(df["date"], errors="coerce")).mean().dropna()
    return daily.sort_index()


def fill_market_index(values, dates, reference):
    """Fill missing values with (1) that day's mean, else (2) the latest EARLIER day's mean.
    Later days are never used. Rows with no date or no earlier day stay missing (training-median default)."""
    reference = reference.dropna().sort_index()
    same = dates.map(reference)
    position = np.searchsorted(reference.index.to_numpy(), dates.to_numpy(), side="right") - 1
    usable = dates.notna().to_numpy() & (position >= 0)
    earlier = pd.Series(np.nan, index=values.index)
    earlier[usable] = reference.to_numpy()[position[usable]]
    missing = values.isna()
    use_same = missing & same.notna()
    use_earlier = missing & ~use_same & earlier.notna()
    filled = values.where(~use_same, same).where(~use_earlier, earlier)
    return filled, use_same, use_earlier
