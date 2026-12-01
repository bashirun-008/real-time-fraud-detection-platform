"""
Milestone 5b: Kafka Consumer reading transactions & calling FastAPI scoring endpoint
"""
import json
import os
import requests
from kafka import KafkaConsumer

BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
API_URL = os.getenv("API_URL", "http://localhost:8000/score")
TOPIC = "transactions"


def run_consumer():
    consumer = KafkaConsumer(
        TOPIC,
        bootstrap_servers=BOOTSTRAP_SERVERS,
        auto_offset_reset="latest",
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )
    print(f"Listening to '{TOPIC}' and forwarding to {API_URL}...")
    for message in consumer:
        txn = message.value
        try:
            resp = requests.post(API_URL, json=txn, timeout=2.0)
            print("Scored:", resp.json())
        except Exception as exc:
            print(f"Scoring request failed for {txn.get('transaction_id')}: {exc}")


if __name__ == "__main__":
    run_consumer()
