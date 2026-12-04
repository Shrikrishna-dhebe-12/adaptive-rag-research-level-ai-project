import time
from typing import Any, Callable


def run_experiment(
    rows: list[dict[str, Any]],
    run_one: Callable[[str], Any],
    on_response: Callable[[Any, int], None] | None = None,
) -> tuple[list[Any], dict[str, float]]:
    responses = []
    durations = []
    for row in rows:
        start = time.perf_counter()
        response = run_one(str(row.get("question", "")))
        durations.append(time.perf_counter() - start)
        responses.append(response)
        if on_response is not None:
            on_response(response, len(responses))
    summary = {
        "count": float(len(responses)),
        "mean_latency_seconds": sum(durations) / len(durations) if durations else 0.0,
        "total_latency_seconds": sum(durations),
    }
    return responses, summary
