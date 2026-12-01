# Real-Time Financial Fraud Detection Platform

An end-to-end, low-latency financial fraud detection system that ingests live transaction streams, enriches them with real-time and historical features, scores risk using a hybrid **XGBoost + Graph Neural Network (GNN)** ensemble, monitors data drift, and surfaces alerts to analysts.

---

## Architecture Overview

```text
[Transactions] ──▶ [Kafka Producer] ──▶ [Kafka Topic: transactions]
                                                  │
                                                  ▼
[Analyst Dashboard (Streamlit)] ◀── [FastAPI Inference Service] ◀── [Feast Feature Store]
          │                                       │
          ▼                                       ▼
   [Feedback Labels]                     [MLflow + Evidently AI]
                                            (Tracking & Drift)
```

---

## Tech Stack

- **Streaming & Ingestion:** Apache Kafka
- **Feature Store:** Feast (Online + Offline parity)
- **Tabular Modeling:** XGBoost (Class weights / SMOTE, PR-AUC evaluation)
- **Graph Modeling:** PyTorch Geometric (GraphSAGE for fraud rings)
- **Experiment Tracking:** MLflow
- **Inference API:** FastAPI + Uvicorn
- **Monitoring & Drift:** Evidently AI
- **Analyst UI:** Streamlit
- **Orchestration & Deployment:** Docker & Kubernetes (Minikube)

---

## Files & Milestones

| File | Milestone | Description |
| :--- | :--- | :--- |
| `01_eda_and_baseline.py` | Milestone 1 | Exploratory Data Analysis & class imbalance (<1% fraud) inspection |
| `feature_repo.py` | Milestone 2 | Velocity, spend ratio, device/location shift features & Feast definitions |
| `train_xgb.py` | Milestone 3 | XGBoost training with `scale_pos_weight`, PR-AUC evaluation & MLflow logging |
| `train_gnn.py` | Milestone 4 | PyTorch Geometric GNN modeling `user ↔ device ↔ card` fraud rings |
| `producer.py` / `consumer.py` | Milestone 5 | Kafka live transaction replay producer & consumer |
| `main.py` | Milestone 5 | FastAPI real-time scoring service (`/score`, `/alerts`, `/feedback`) |
| `drift_check.py` | Milestone 6 | Evidently AI data drift report & automatic retraining trigger |
| `app.py` | Milestone 7 | Streamlit analyst dashboard for alert triage & ground-truth feedback |
| `docker-compose.yml` / `deployment.yaml` | Milestone 7 | Local Docker stack & Kubernetes (Minikube) deployment manifests |

---

## API Documentation (`POST /score`)

**Request Payload:**
```json
{
  "transaction_id": "TXN_982341",
  "user_id": "USER_1042",
  "device_id": "DEV_882",
  "card_id": "CARD_551",
  "amount": 1450.00,
  "location": "HYD-IN",
  "timestamp": "2026-10-25T14:22:10Z"
}
```

**Response Payload:**
```json
{
  "transaction_id": "TXN_982341",
  "xgb_score": 0.81,
  "gnn_score": 0.74,
  "blended_score": 0.789,
  "risk_level": "HIGH",
  "status": "OPEN",
  "latency_ms": 14.2
}
```

---

## Quickstart Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Locally via Docker Compose
```bash
docker-compose up --build
```
- **FastAPI Docs:** `http://localhost:8000/docs`
- **Analyst Dashboard:** `http://localhost:8501`
- **MLflow UI:** `http://localhost:5000`

### 3. Deploy to Kubernetes (Minikube)
```bash
minikube start
kubectl apply -f deployment.yaml
minikube service fraud-api-service
```
