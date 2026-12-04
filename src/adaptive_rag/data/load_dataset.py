import json
from pathlib import Path
from typing import Any

import pandas as pd


def load_dataset(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(file_path, lines=True)
    if suffix == ".json":
        text = file_path.read_text(encoding="utf-8-sig").strip()
        if not text:
            return pd.DataFrame()
        try:
            data: Any = json.loads(text)
        except json.JSONDecodeError:
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
        if isinstance(data, dict):
            data = data.get("data", [data])
        if not isinstance(data, list):
            raise ValueError("JSON dataset must contain a list of records or a data list.")
        return pd.DataFrame(data)

    raise ValueError(f"Unsupported dataset format: {suffix}. Use CSV, JSON, or JSONL.")
