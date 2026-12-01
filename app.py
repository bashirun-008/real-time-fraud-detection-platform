"""
Milestone 7: Streamlit Analyst Dashboard for Fraud Alerts, Case Status & Feedback Labels
"""
import os
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Fraud Detection Analyst Console", layout="wide")
st.title("Real-Time Financial Fraud Detection Console")

col1, col2, col3 = st.columns(3)

try:
    resp = requests.get(f"{API_URL}/alerts", timeout=2.0)
    alerts = resp.json().get("alerts", [])
except Exception:
    alerts = []

df = pd.DataFrame(alerts)

with col1:
    st.metric("Total Scored Stream", len(df))
with col2:
    high_risk = len(df[df["risk_level"] == "HIGH"]) if not df.empty else 0
    st.metric("High-Risk Alerts", high_risk)
with col3:
    avg_lat = f"{df['latency_ms'].mean():.1f} ms" if not df.empty else "0.0 ms"
    st.metric("Avg Scoring Latency", avg_lat)

st.subheader("Live Flagged Transactions")
if not df.empty:
    st.dataframe(df.sort_values("blended_score", ascending=False), use_container_width=True)

    st.subheader("Analyst Case Review & Feedback Label")
    selected_txn = st.selectbox("Select Transaction ID", df["transaction_id"].tolist())
    label = st.radio("Ground Truth Label", options=[1, 0], format_func=lambda x: "Confirmed Fraud (1)" if x == 1 else "Legitimate (0)")
    if st.button("Submit Feedback Label"):
        fb_resp = requests.post(
            f"{API_URL}/feedback",
            json={"transaction_id": selected_txn, "analyst_label": label, "status": "RESOLVED"},
        )
        if fb_resp.ok:
            st.success(f"Feedback saved for {selected_txn}!")
else:
    st.info("No transactions scored yet. Start the Kafka producer or send a test request to `/score`.")
