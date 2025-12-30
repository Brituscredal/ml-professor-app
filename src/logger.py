from pathlib import Path
from datetime import datetime
import csv
import json
from pathlib import Path

LOG_PATH = Path("logs/events.csv")

def log_event(event_type: str, payload: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = LOG_PATH.exists()

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "event_type": event_type,
        "payload": json.dumps(payload, ensure_ascii=False),
    }

    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "event_type", "payload"])
        if not exists:
            writer.writeheader()
        writer.writerow(row)
PRED_LOG_PATH = Path("logs/predictions.csv")

def log_prediction_batch(rows: int, payload: dict) -> None:
    PRED_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = PRED_LOG_PATH.exists()

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "rows_predicted": rows,
        **payload
    }

    with open(PRED_LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)