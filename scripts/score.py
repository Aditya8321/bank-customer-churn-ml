from __future__ import annotations
import os
import yaml
import joblib
import pandas as pd

from src.data.load import load_bank_churn_csv

def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_yaml("configs/run.yaml")
    out_base = cfg["paths"]["output_dir"]

    # expects you to provide a scoring file
    score_path = "data/raw/score.csv"
    if not os.path.exists(score_path):
        raise FileNotFoundError("Expected scoring file at data/raw/score.csv")

    # load model
    # we read model_comparison to find best model name
    comp_path = os.path.join(out_base, "reports", "model_comparison.csv")
    comp = pd.read_csv(comp_path, index_col=0)
    best_name = comp.sort_values(cfg["selection"]["primary_metric"], ascending=False).index[0]
    model_path = os.path.join(out_base, "models", f"best_model_{best_name}.joblib")
    model = joblib.load(model_path)

    df = pd.read_csv(score_path)
    drop_cols = [c for c in ["RowNumber", "CustomerId", "Surname", "Exited"] if c in df.columns]
    X = df.drop(columns=drop_cols)

    prob = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["churn_probability"] = prob

    os.makedirs(os.path.join(out_base, "reports"), exist_ok=True)
    out.to_csv(os.path.join(out_base, "reports", "scored_customers.csv"), index=False)
    print("Saved scored file to outputs/reports/scored_customers.csv")

if __name__ == "__main__":
    main()
