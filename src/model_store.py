from pathlib import Path
import json
import joblib

MODEL_PATH = Path("models/model.joblib")
META_PATH = Path("models/metadata.json")

def model_exists(model_path: str = str(MODEL_PATH)) -> bool:
    return Path(model_path).exists()

def load_metadata() -> dict:
    if not META_PATH.exists():
        return {}
    return json.loads(META_PATH.read_text(encoding="utf-8"))

def save_metadata(meta: dict) -> None:
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

def get_last_signature() -> str | None:
    return load_metadata().get("dataset_signature")

def set_last_signature(sig: str) -> None:
    meta = load_metadata()
    meta["dataset_signature"] = sig
    save_metadata(meta)

MODEL_PATH = Path("models/model.joblib")

def save_model(model, path: str = str(MODEL_PATH)) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)

def load_model(path: str = str(MODEL_PATH)):
    return joblib.load(path)
