"""Predict new loads:  python predict.py --input validation.csv --output outputs/preds.csv
Rows with a load_id produce load_id,predicted_rate; otherwise predicted_rate is filled into the input columns."""
import argparse
from pathlib import Path

import pandas as pd

from freight import FreightModel
from freight.data import build_market_reference, load_csv

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="models/freight_model.joblib")
    ap.add_argument("--market-reference", help="CSV of loads; its date and market_index columns fill missing market_index (same day, else earlier day)")
    args = ap.parse_args()

    source, target = Path(args.input).resolve(), Path(args.output).resolve()
    if source == target:
        raise SystemExit("ERROR: refusing to overwrite the input file")
    reference = None
    if args.market_reference:
        reference = build_market_reference(load_csv(args.market_reference))

    rows = load_csv(source)
    result = FreightModel.load(args.model).predict(rows, market_reference=reference, details=True)
    if "load_id" in rows:
        if rows["load_id"].isna().any() or rows["load_id"].duplicated().any():
            raise SystemExit("ERROR: load_id has missing or duplicate values")
        output = pd.DataFrame({"load_id": rows["load_id"], "predicted_rate": result["predicted_rate"].round(2)})
    else:
        output = rows.assign(predicted_rate=result["predicted_rate"].round(2))
    target.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(target, index=False)
    print(f"wrote {len(output)} rows to {args.output}")
    print("warning counts:", result["warnings"].str.split(";").explode().loc[lambda s: s != ""].value_counts().to_dict())
