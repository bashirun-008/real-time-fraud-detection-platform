"""
Milestone 3: Train XGBoost Fraud Classifier with PR-AUC & MLflow Tracking
"""
import os
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

from notebooks.01_eda_and_baseline import generate_synthetic_sample
from src.features.feature_repo import compute_transaction_features

FEATURE_COLS = [
    "amount",
    "user_avg_amount",
    "amount_vs_user_avg",
    "device_changed",
    "location_changed",
    "tx_velocity_1h",
]


def train_xgboost(df: pd.DataFrame) -> xgb.XGBClassifier:
    df = compute_transaction_features(df)
    X = df[FEATURE_COLS]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    neg, pos = np.bincount(y_train)
    scale_pos_weight = neg / max(pos, 1)

    mlflow.set_experiment("fraud-detection-xgboost")
    with mlflow.start_run():
        params = {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.05,
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "aucpr",
            "random_state": 42,
        }
        mlflow.log_params(params)

        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        y_probs = model.predict_proba(X_test)[:, 1]
        pr_auc = average_precision_score(y_test, y_probs)
        roc_auc = roc_auc_score(y_test, y_probs)

        mlflow.log_metric("pr_auc", pr_auc)
        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.xgboost.log_model(model, artifact_path="model")

        os.makedirs("models", exist_ok=True)
        model.save_model("models/xgb_fraud.json")
        print(f"Training complete | PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f}")
        return model


if __name__ == "__main__":
    sample_df = generate_synthetic_sample(20000)
    train_xgboost(sample_df)
