"""Train the frozen model:  python train.py [--data train-test.csv] [--model models/freight_model.joblib]"""
import argparse
from pathlib import Path

from freight import FreightModel
from freight.data import load_csv

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="train-test.csv")
    ap.add_argument("--model", default="models/freight_model.joblib")
    args = ap.parse_args()
    model = FreightModel().fit(load_csv(args.data))
    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    print("training report:", model.report)
    print("saved:", args.model)
