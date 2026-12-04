import re
from adaptive_rag.config import AdaptiveRAGConfig
from adaptive_rag.schemas import QueryAnalysis


def analyze_query(question: str, config: AdaptiveRAGConfig | None = None) -> QueryAnalysis:
    config = config or AdaptiveRAGConfig()
    words = re.findall(r"\b\w+\b", question)
    lowered = question.lower()
    comparison_markers = ("compare", "difference", "versus", " vs ", "evaluate", "analyze")
    multi_step_markers = ("why", "how does", "relationship", "impact", "multiple", "evidence")
    score = min(1.0, len(words) / 30)
    if any(marker in lowered for marker in comparison_markers + multi_step_markers) or len(words) > 18:
        complexity = "complex"
        score = max(score, 0.75)
    elif len(words) <= config.simple_query_max_words:
        complexity = "simple"
        score = min(score, 0.3)
    else:
        complexity = "moderate"
        score = max(score, 0.35)
    current_markers = ("latest", "current", "today", "now", "recent", "newest", "this week", "this month", "this year", "as of", "2025", "2026")
    return QueryAnalysis(
        question=question,
        complexity=complexity,
        complexity_score=score,
        requires_current_information=any(marker in lowered for marker in current_markers),
        keywords=words,
    )
