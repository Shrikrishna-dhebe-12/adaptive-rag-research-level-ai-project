from typing import Any
from adaptive_rag.generation.llm import AnswerGenerator
from adaptive_rag.retrieval.hybrid import HybridRetriever
from adaptive_rag.schemas import Evidence, SystemResponse


def run_traditional_rag(question: str, documents: list[str | dict[str, Any]], top_k: int = 5, generator: AnswerGenerator | None = None, retriever: HybridRetriever | None = None, conversation_history=None) -> SystemResponse:
    retriever = retriever or HybridRetriever(documents)
    retrieved = retriever.retrieve(question, top_k)
    generator = generator or AnswerGenerator()
    answer = generator.generate(question, retrieved, conversation_history)
    evidence = [Evidence(item.document_id, item.text, item.source, item.score) for item in retrieved]
    confidence = max((item.score for item in retrieved), default=0.0)
    return SystemResponse(question, answer.text, "moderate", True, 1, evidence, confidence=confidence)
