"""
Milestone 2: Feature Engineering & Feast Feature Store Definitions
"""
from datetime import timedelta
import pandas as pd
import numpy as np
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64


def compute_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Computes velocity, relative spend, and device/location change flags."""
    df = df.sort_values(["user_id", "timestamp"]).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Rolling user average amount
    user_avg = df.groupby("user_id")["amount"].transform(lambda s: s.expanding().mean().shift(1))
    df["user_avg_amount"] = user_avg.fillna(df["amount"])
    df["amount_vs_user_avg"] = df["amount"] / (df["user_avg_amount"] + 1e-5)

    # Device and location change indicators
    df["device_changed"] = (df["device_id"] != df.groupby("user_id")["device_id"].shift(1)).astype(int)
    df["location_changed"] = (df["location"] != df.groupby("user_id")["location"].shift(1)).astype(int)

    # Transaction velocity (transactions in past 1 hour per user)
    df = df.set_index("timestamp")
    df["tx_velocity_1h"] = (
        df.groupby("user_id")["amount"]
        .rolling("1h")
        .count()
        .reset_index(level=0, drop=True)
    )
    df = df.reset_index()
    return df


# Feast Entity & FeatureView schema for online/offline parity
user_entity = Entity(name="user", join_keys=["user_id"])

user_tx_source = FileSource(
    name="user_tx_features_source",
    path="data/processed/user_features.parquet",
    timestamp_field="timestamp",
)

user_fraud_features = FeatureView(
    name="user_fraud_features",
    entities=[user_entity],
    ttl=timedelta(days=1),
    schema=[
        Field(name="user_avg_amount", dtype=Float32),
        Field(name="amount_vs_user_avg", dtype=Float32),
        Field(name="device_changed", dtype=Int64),
        Field(name="location_changed", dtype=Int64),
        Field(name="tx_velocity_1h", dtype=Float32),
    ],
    online=True,
    source=user_tx_source,
)
