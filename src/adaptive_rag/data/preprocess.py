import re
from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        value = value.replace("\x00", " ")
        return re.sub(r"\s+", " ", value).strip()
    if not isinstance(value, (dict, list, tuple)) and pd.isna(value):
        return ""
    return str(value).strip()


def normalize_records(records: pd.DataFrame | Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    aliases = {
        "question": ("question", "query", "user_query", "prompt"),
        "context": ("context", "knowledge", "document", "passages", "source_info"),
        "answer": ("answer", "response", "right_answer", "chatgpt_response", "right_response", "right_summary"),
        "hallucinated_answer": ("hallucinated_answer", "hallucinated_response", "hallucinated_summary"),
    }

    for target, candidates in aliases.items():
        if target not in frame.columns:
            source = next((name for name in candidates if name in frame.columns), None)
            if source is not None:
                frame[target] = frame[source]

    text_fields = {"question", "context", "answer", "hallucinated_answer"}
    for column in text_fields.intersection(frame.columns):
        frame[column] = frame[column].map(clean_text)

    return frame


def preprocess_dataset(
    records: pd.DataFrame | Iterable[Mapping[str, Any]],
    required_fields: tuple[str, ...] = ("question",),
    deduplicate_by: tuple[str, ...] = (),
) -> pd.DataFrame:
    frame = normalize_records(records)
    missing = [field for field in required_fields if field not in frame.columns]
    if missing:
        raise ValueError(f"Required fields are missing: {missing}")

    for field in required_fields:
        frame = frame[frame[field].ne("")]

    dedupe_fields = [field for field in deduplicate_by if field in frame.columns]
    if dedupe_fields:
        frame = frame.drop_duplicates(subset=dedupe_fields, keep="first")

    return frame.reset_index(drop=True)
