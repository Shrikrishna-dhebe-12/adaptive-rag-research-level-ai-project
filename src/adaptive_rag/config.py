from dataclasses import dataclass


@dataclass(slots=True)
class AdaptiveRAGConfig:
    max_retrieval_attempts: int = 2
    simple_query_max_words: int = 5
    moderate_top_k: int = 3
    complex_top_k: int = 5
    max_top_k: int = 10
    min_retrieval_score: float = 0.005
    min_evidence_confidence: float = 0.60
    allow_direct_answers: bool = True
    abstain_when_unsupported: bool = True

    def __post_init__(self):
        if self.max_retrieval_attempts < 0:
            raise ValueError("max_retrieval_attempts must be non-negative")
        if self.simple_query_max_words < 0:
            raise ValueError("simple_query_max_words must be non-negative")
        if not 0 <= self.min_retrieval_score <= 1:
            raise ValueError("min_retrieval_score must be between 0 and 1")
        if not 0 <= self.min_evidence_confidence <= 1:
            raise ValueError("min_evidence_confidence must be between 0 and 1")
        if min(self.moderate_top_k, self.complex_top_k, self.max_top_k) < 1:
            raise ValueError("retrieval depths must be positive")
        if self.moderate_top_k > self.max_top_k or self.complex_top_k > self.max_top_k:
            raise ValueError("moderate_top_k and complex_top_k cannot exceed max_top_k")

