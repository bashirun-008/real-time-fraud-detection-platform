"""
Milestone 6: Evidently AI Data Drift Report & Automatic Retraining Trigger
"""
import os
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

from notebooks.01_eda_and_baseline import generate_synthetic_sample


def check_data_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame) -> bool:
    os.makedirs("reports", exist_ok=True)
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference_df[["amount"]], current_data=current_df[["amount"]])
    report.save_html("reports/data_drift_report.html")

    result_dict = report.as_dict()
    dataset_drift = result_dict["metrics"][0]["result"]["dataset_drift"]
    print(f"Data Drift Detected: {dataset_drift}")

    if dataset_drift:
        print("TRIGGERING AUTOMATIC RETRAINING PIPELINE...")
    return dataset_drift


if __name__ == "__main__":
    ref = generate_synthetic_sample(2000)
    curr = generate_synthetic_sample(2000)
    curr["amount"] = curr["amount"] * 3.5  # Simulate covariate shift
    check_data_drift(ref, curr)
