"""
Milestone 5a: Kafka Producer replaying live financial transactions
"""
import json
import os
import time
import random
from datetime import datetime, timezone
from kafka import KafkaProducer

BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC = "transactions"


def create_transaction() -> dict:
    is_suspicious = random.random() < 0.05
    return {
        "transaction_id": f"TXN_{random.randint(100000, 999999)}",
        "user_id": f"USER_{random.randint(1, 200):04d}",
        "device_id": f"DEV_{random.randint(1, 300):04d}",
        "card_id": f"CARD_{random.randint(1, 250):04d}",
        "amount": round(random.uniform(800, 4500) if is_suspicious else random.uniform(5, 250), 2),
        "location": random.choice(["US-NY", "IN-HYD", "UK-LON", "SG-SIN"]),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def run_producer():
    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    print(f"Streaming transactions to Kafka topic '{TOPIC}' at {BOOTSTRAP_SERVERS}...")
    while True:
        txn = create_transaction()
        producer.send(TOPIC, value=txn)
        print(f"Sent: {txn['transaction_id']} | Amount: ${txn['amount']}")
        time.sleep(0.5)


if __name__ == "__main__":
    run_producer()
