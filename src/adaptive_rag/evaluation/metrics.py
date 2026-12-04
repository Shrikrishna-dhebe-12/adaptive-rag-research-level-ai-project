from dataclasses import asdict
import json
from pathlib import Path
from typing import Any


def exact_match(prediction: str, reference: str) -> float:
    normalize = lambda text: " ".join(text.lower().split()).strip(" .,!?:;")
    return float(normalize(prediction) == normalize(reference))


def token_f1(prediction: str, reference: str) -> float:
    pred = prediction.lower().split()
    ref = reference.lower().split()
    if not pred or not ref:
        return float(pred == ref)
    common = sum((__import__('collections').Counter(pred) & __import__('collections').Counter(ref)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred)
    recall = common / len(ref)
    return 2 * precision * recall / (precision + recall)


def response_metrics(responses: list[Any]) -> dict[str, float]:
    total = len(responses)
    if not total:
        return {"count": 0.0, "retrieval_rate": 0.0, "abstention_rate": 0.0, "mean_retrieval_count": 0.0, "mean_confidence": 0.0}
    return {
        "count": float(total),
        "retrieval_rate": sum(bool(item.retrieval_used) for item in responses) / total,
        "abstention_rate": sum(bool(item.abstained) for item in responses) / total,
        "mean_retrieval_count": sum(item.retrieval_count for item in responses) / total,
        "mean_confidence": sum(item.confidence for item in responses) / total,
    }


def reference_metrics(responses: list[Any], rows: list[dict[str, Any]]) -> dict[str, float]:
    """Compute lightweight lexical reference metrics; these are not semantic correctness scores."""
    pairs = []
    for response, row in zip(responses, rows):
        reference = str(row.get("right_answer", row.get("answer", "")) or "").strip()
        prediction = str(getattr(response, "answer", "") or "").strip()
        if reference and prediction:
            pairs.append((prediction, reference))
    if not pairs:
        return {"reference_count": 0.0, "exact_match": 0.0, "mean_token_f1": 0.0}
    return {
        "reference_count": float(len(pairs)),
        "exact_match": sum(exact_match(pred, ref) for pred, ref in pairs) / len(pairs),
        "mean_token_f1": sum(token_f1(pred, ref) for pred, ref in pairs) / len(pairs),
    }


def save_responses(responses: list[Any], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(response) for response in responses]
    output.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    return output
