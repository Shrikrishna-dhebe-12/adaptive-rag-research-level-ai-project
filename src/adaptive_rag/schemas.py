from dataclasses import dataclass, field
from typing import Literal


Complexity = Literal["simple", "moderate", "complex"]
EvidenceStatus = Literal["supported", "contradicted", "insufficient"]


@dataclass(slots=True)
class RetrievedDocument:
    document_id: str
    text: str
    source: str = ""
    score: float = 0.0
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class QueryAnalysis:
    question: str
    complexity: Complexity
    complexity_score: float = 0.0
    intent: str = "factual_question"
    requires_current_information: bool = False
    keywords: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RetrievalDecision:
    retrieve: bool
    strategy: str
    top_k: int = 0
    reason: str = ""


@dataclass(slots=True)
class Evidence:
    evidence_id: str
    text: str
    source: str = ""
    score: float = 0.0


@dataclass(slots=True)
class ClaimVerification:
    claim: str
    status: EvidenceStatus
    confidence: float = 0.0
    evidence_ids: list[str] = field(default_factory=list)
    explanation: str = ""


@dataclass(slots=True)
class GeneratedAnswer:
    text: str
    model_name: str = ""
    claims: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SystemResponse:
    question: str
    answer: str
    complexity: Complexity
    retrieval_used: bool
    retrieval_count: int = 0
    evidence: list[Evidence] = field(default_factory=list)
    verifications: list[ClaimVerification] = field(default_factory=list)
    confidence: float = 0.0
    abstained: bool = False
    warnings: list[str] = field(default_factory=list)

