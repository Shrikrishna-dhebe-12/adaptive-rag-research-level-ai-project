from adaptive_rag.config import AdaptiveRAGConfig
from adaptive_rag.schemas import QueryAnalysis, RetrievalDecision


def decide_retrieval(analysis: QueryAnalysis, config: AdaptiveRAGConfig | None = None) -> RetrievalDecision:
    config = config or AdaptiveRAGConfig()
    if analysis.complexity == "simple" and not analysis.requires_current_information and config.allow_direct_answers:
        return RetrievalDecision(False, "direct", 0, "The query is simple and does not appear to need external evidence.")
    if analysis.complexity == "complex" or analysis.requires_current_information:
        return RetrievalDecision(True, "hybrid", min(config.complex_top_k, config.max_top_k), "The query appears to need detailed or current evidence.")
    return RetrievalDecision(True, "hybrid", min(config.moderate_top_k, config.max_top_k), "The query has moderate information needs.")
