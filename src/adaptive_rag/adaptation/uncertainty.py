from adaptive_rag.config import AdaptiveRAGConfig
from adaptive_rag.schemas import ClaimVerification


def should_reretrieve(
    verifications: list[ClaimVerification],
    attempt: int,
    config: AdaptiveRAGConfig | None = None,
) -> bool:
    config = config or AdaptiveRAGConfig()
    if attempt >= config.max_retrieval_attempts:
        return False
    if not verifications:
        return True
    return any(
        item.status != "supported" or item.confidence < config.min_evidence_confidence
        for item in verifications
    )
