"""
Milestone 1: Exploratory Data Analysis & Class Imbalance Inspection
Run: python notebooks/01_eda_and_baseline.py --data data/raw/transactions.csv
"""
import argparse
import pandas as pd
import numpy as np


def generate_synthetic_sample(n_rows: int = 10000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    is_fraud = rng.choice([0, 1], size=n_rows, p=[0.993, 0.007])
    df = pd.DataFrame({
        "transaction_id": [f"TXN_{i:06d}" for i in range(n_rows)],
        "user_id": [f"USER_{rng.integers(1, 500):04d}" for _ in range(n_rows)],
        "device_id": [f"DEV_{rng.integers(1, 800):04d}" for _ in range(n_rows)],
        "card_id": [f"CARD_{rng.integers(1, 600):04d}" for _ in range(n_rows)],
        "amount": np.where(is_fraud == 1, rng.lognormal(6.5, 1.0, n_rows), rng.lognormal(4.0, 0.9, n_rows)),
        "location": rng.choice(["US-NY", "US-CA", "UK-LON", "IN-HYD", "SG-SIN"], size=n_rows),
        "timestamp": pd.date_range("2026-10-01", periods=n_rows, freq="30s"),
        "is_fraud": is_fraud,
    })
    return df


def run_eda(df: pd.DataFrame) -> None:
    total = len(df)
    fraud_count = int(df["is_fraud"].sum())
    fraud_rate = (fraud_count / total) * 100

    print("=== DATASET OVERVIEW ===")
    print(f"Total Transactions : {total:,}")
    print(f"Fraudulent Cases   : {fraud_count:,} ({fraud_rate:.3f}%)")
    print(f"Imbalance Ratio    : 1 : {int((total - fraud_count) / max(fraud_count, 1))}")
    print("\n=== AMOUNT SUMMARY BY CLASS ===")
    print(df.groupby("is_fraud")["amount"].describe())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None, help="Path to CSV dataset")
    args = parser.parse_args()

    if args.data:
        data = pd.read_csv(args.data)
    else:
        print("No dataset path supplied; generating synthetic imbalanced sample...")
        data = generate_synthetic_sample()

    run_eda(data)
