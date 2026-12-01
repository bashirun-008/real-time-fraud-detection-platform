"""
Milestone 5c: FastAPI Real-Time Fraud Scoring Service
Blends XGBoost tabular risk + GNN graph ring risk in milliseconds.
"""
import os
import time
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import xgboost as xgb

app = FastAPI(title="Real-Time Financial Fraud Detection API", version="1.0.0")

# In-memory store for recent scored transactions & analyst feedback
SCORED_EVENTS: List[dict] = []
FEEDBACK_LOG: List[dict] = []

MODEL_PATH = "models/xgb_fraud.json"
xgb_model = None
if os.path.exists(MODEL_PATH):
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(MODEL_PATH)


class TransactionRequest(BaseModel):
    transaction_id: str
    user_id: str
    device_id: str
    card_id: str
    amount: float
    location: str
    timestamp: str


class FeedbackRequest(BaseModel):
    transaction_id: str
    analyst_label: int  # 1 = Confirmed Fraud, 0 = Legitimate
    status: str = "RESOLVED"


@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": xgb_model is not None}


@app.post("/score")
def score_transaction(txn: TransactionRequest):
    start = time.perf_counter()

    # Simulated Feast online feature lookup
    user_avg = 95.0
    amount_ratio = txn.amount / user_avg
    device_changed = 1 if int(txn.device_id.split("_")[-1]) % 7 == 0 else 0
    location_changed = 1 if txn.location not in ["US-NY", "IN-HYD"] else 0
    velocity_1h = 3.0 if txn.amount > 1000 else 1.0

    features = np.array([[
        txn.amount, user_avg, amount_ratio, device_changed, location_changed, velocity_1h
    ]])

    if xgb_model is not None:
        xgb_score = float(xgb_model.predict_proba(features)[0][1])
    else:
        xgb_score = float(min(0.99, (txn.amount / 3000.0) * 0.7 + 0.15 * device_changed))

    # GNN fraud-ring score stub (blended 70% XGBoost / 30% GNN)
    gnn_score = float(min(0.99, 0.25 + 0.5 * device_changed + 0.2 * location_changed))
    blended_score = round(0.7 * xgb_score + 0.3 * gnn_score, 4)

    risk_level = "HIGH" if blended_score >= 0.7 else ("MEDIUM" if blended_score >= 0.4 else "LOW")
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    result = {
        **txn.model_dump(),
        "xgb_score": round(xgb_score, 4),
        "gnn_score": round(gnn_score, 4),
        "blended_score": blended_score,
        "risk_level": risk_level,
        "status": "OPEN" if risk_level != "LOW" else "AUTO_CLEARED",
        "latency_ms": latency_ms,
    }
    SCORED_EVENTS.append(result)
    return result


@app.get("/alerts")
def get_alerts():
    return {"alerts": SCORED_EVENTS[-100:]}


@app.post("/feedback")
def submit_feedback(feedback: FeedbackRequest):
    FEEDBACK_LOG.append(feedback.model_dump())
    for event in SCORED_EVENTS:
        if event["transaction_id"] == feedback.transaction_id:
            event["status"] = feedback.status
            event["analyst_label"] = feedback.analyst_label
    return {"message": "Feedback recorded", "total_feedback": len(FEEDBACK_LOG)}
