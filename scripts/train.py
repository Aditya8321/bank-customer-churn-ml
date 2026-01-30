from __future__ import annotations
import os
import yaml
import joblib
import pandas as pd
import numpy as np

from src.data.load import load_bank_churn_csv
from src.features.schema import FeatureSpec
from src.modeling.pipeline import build_full_pipeline
from src.modeling.train import make_train_test_split
from src.modeling.evaluate import classification_report_metrics, lift_table
from src.modeling.uplift import retention_roi_curve
from src.reporting.plots import plot_roc, plot_pr, plot_roi_curve

def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_yaml("configs/run.yaml")

    data_csv = cfg["paths"]["data_csv"]
    out_base = cfg["paths"]["output_dir"]
    os.makedirs(out_base, exist_ok=True)
    os.makedirs(os.path.join(out_base, "models"), exist_ok=True)
    os.makedirs(os.path.join(out_base, "reports"), exist_ok=True)
    os.makedirs(os.path.join(out_base, "figures"), exist_ok=True)

    df = load_bank_churn_csv(data_csv)

    # drop identifiers/non-predictive IDs
    drop_cols = ["RowNumber", "CustomerId", "Surname"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    spec = FeatureSpec(
        numeric=cfg["preprocess"]["numeric_features"],
        categorical=cfg["preprocess"]["categorical_features"],
        target="Exited",
    )

    X_train, X_test, y_train, y_test = make_train_test_split(
        df=df,
        target=spec.target,
        test_size=float(cfg["split"]["test_size"]),
        random_state=int(cfg["split"]["random_state"]),
        stratify=bool(cfg["split"]["stratify"]),
    )

    # Model comparison
    results = []
    fitted_models = {}

    for m in cfg["models"]:
        name = m["name"]
        params = m.get("params", {})

        built = build_full_pipeline(
            model_name=name,
            model_params=params,
            numeric_features=spec.numeric,
            categorical_features=spec.categorical,
        )

        built.pipeline.fit(X_train, y_train)
        prob = built.pipeline.predict_proba(X_test)[:, 1]

        metrics = classification_report_metrics(y_test.values, prob)
        metrics["model"] = name

        results.append(metrics)
        fitted_models[name] = (built.pipeline, prob)

        # Save diagnostic plots per model
        plot_roc(y_test.values, prob, os.path.join(out_base, "figures", f"roc_{name}.png"))
        plot_pr(y_test.values, prob, os.path.join(out_base, "figures", f"pr_{name}.png"))

    summary = pd.DataFrame(results).set_index("model").sort_values(cfg["selection"]["primary_metric"], ascending=False)
    summary.to_csv(os.path.join(out_base, "reports", "model_comparison.csv"))

    best_name = summary.index[0]
    best_model, best_prob = fitted_models[best_name]

    # Lift table
    ks = cfg["business"]["top_k_grid"]
    lift = lift_table(y_test.values, best_prob, ks=ks)
    lift.to_csv(os.path.join(out_base, "reports", f"lift_{best_name}.csv"), index=False)

    # ROI simulation
    roi = retention_roi_curve(
        y_true=y_test.values,
        prob=best_prob,
        top_k_grid=cfg["business"]["top_k_grid"],
        retention_uplift=float(cfg["business"]["retention_uplift"]),
        contact_cost=float(cfg["business"]["contact_cost"]),
        profit_if_retained=float(cfg["business"]["profit_if_retained"]),
    )
    roi.to_csv(os.path.join(out_base, "reports", f"roi_{best_name}.csv"), index=False)
    plot_roi_curve(roi, os.path.join(out_base, "figures", f"roi_{best_name}.png"))

    # Save best model
    joblib.dump(best_model, os.path.join(out_base, "models", f"best_model_{best_name}.joblib"))

    # Print key outputs
    print("\n=== Model Comparison (Test Set) ===")
    print(summary.round(6))

    print(f"\nBest model by {cfg['selection']['primary_metric']}: {best_name}")
    print("\n=== Lift Table (Best Model) ===")
    print(lift.round(6))

    print("\n=== Retention ROI Simulation (Best Model) ===")
    print(roi.round(6))

    print(f"\nSaved to: {out_base}/ (models, reports, figures)")

if __name__ == "__main__":
    main()
