"""Phase 1: dataset forensic analysis. Read-only on the original CSVs."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
pd.set_option("display.width", 200, "display.max_columns", 30)

tr = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
va = pd.read_csv(ROOT / "validation.csv", parse_dates=["date"])
tpl = pd.read_csv(ROOT / "validation-predictions-template.csv")
dec = pd.read_csv(ROOT / "december-chart-inputs.csv")

for name, df in [("train", tr), ("valid", va)]:
    print(f"\n===== {name}: {df.shape}")
    print(df.dtypes.to_string())
    print("missing %:\n", (df.isna().mean() * 100).round(2)[lambda s: s > 0].to_string())
    print("date range:", df.date.min().date(), "->", df.date.max().date())
    print("load_id unique:", df.load_id.is_unique)
    print(df.describe().T.round(3).to_string())
    for c in ["pickup", "delivery", "equipment"]:
        print(f"{c}: {df[c].nunique()} unique; top:", df[c].value_counts().head(5).to_dict())

print("\ntemplate ids == validation ids (as set):", set(tpl.load_id) == set(va.load_id),
      "| same order:", (tpl.load_id.values == va.load_id.values).all())

# Categorical hygiene: whitespace / case variants
for c in ["pickup", "delivery", "equipment"]:
    vals = pd.Series(pd.concat([tr[c], va[c]]).dropna().unique())
    norm = vals.str.strip().str.lower()
    print(f"{c}: raw={len(vals)} normalised={norm.nunique()}")
    if len(vals) != norm.nunique():
        print("   variants:", sorted(vals[norm.duplicated(keep=False)].tolist())[:30])

print("\nequipment values:", sorted(pd.concat([tr.equipment, va.equipment]).dropna().unique()))

# Duplicates
feat = [c for c in tr.columns if c not in ("load_id", "posted_rate")]
print("\nexact dup rows (excluding id):", tr.duplicated(feat + ["posted_rate"]).sum(),
      "| dup features:", tr.duplicated(feat).sum())

# Coordinates consistency per city
for side in ["pickup", "delivery"]:
    g = tr.groupby(side)[[f"{side}_lat", f"{side}_lon"]].nunique()
    print(f"{side}: cities with >1 lat values:", (g.iloc[:, 0] > 1).sum())

# Target
y = tr.posted_rate
print("\nposted_rate quantiles:", y.quantile([0, .001, .01, .25, .5, .75, .99, .999, 1]).round(2).to_dict())
print("skew raw:", round(y.skew(), 3), "skew log:", round(np.log(y[y > 0]).skew(), 3))
print("non-positive targets:", (y <= 0).sum())
rpm = tr.posted_rate / tr.distance
print("rate per mile quantiles:", rpm.quantile([0, .01, .5, .99, 1]).round(3).to_dict())
print("distance <=0:", (tr.distance <= 0).sum(), "| weight <=0:", (tr.weight <= 0).sum())

# Correlations
num = tr.select_dtypes("number")
print("\ncorr with posted_rate:\n", num.corr()["posted_rate"].round(3).to_string())

# Rows per month & monthly rate-per-mile
tr["month"] = tr.date.dt.to_period("M"); va["month"] = va.date.dt.to_period("M")
print("\nrows per month train:", tr.month.value_counts().sort_index().to_dict())
print("rows per month valid:", va.month.value_counts().sort_index().to_dict())
print("monthly mean rpm / market_index / quote_signal:\n",
      tr.assign(rpm=rpm).groupby("month")[["rpm", "market_index", "quote_signal"]].mean().round(3).to_string())
print("valid monthly market/quote:\n", va.groupby("month")[["market_index", "quote_signal"]].mean().round(3).to_string())

# Route overlap
tr["route"] = tr.pickup + "->" + tr.delivery; va["route"] = va.pickup + "->" + va.delivery
print("\nroutes train:", tr.route.nunique(), "valid:", va.route.nunique(),
      "valid rows whose route seen in train: %.1f%%" % (va.route.isin(tr.route).mean() * 100))
print("Lexington->Fort Wayne rows in train:", (tr.route == "Lexington->Fort Wayne").sum())
print("cities unseen in train (valid):", set(va.pickup) - set(tr.pickup), set(va.delivery) - set(tr.delivery))
print("\nDecember file:\n", dec.head(2).to_string(), dec.shape)
