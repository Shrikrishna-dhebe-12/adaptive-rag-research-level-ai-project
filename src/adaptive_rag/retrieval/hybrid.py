from typing import Any

from adaptive_rag.retrieval.bm25 import BM25Retriever
from adaptive_rag.retrieval.vector import VectorRetriever
from adaptive_rag.schemas import RetrievedDocument


class HybridRetriever:
    def __init__(self, documents: list[str | dict[str, Any]], vector_weight: float = 0.5):
        if not 0 <= vector_weight <= 1:
            raise ValueError("vector_weight must be between 0 and 1")
        self.vector_weight = vector_weight
        self.bm25 = BM25Retriever(documents)
        self.vector = VectorRetriever(documents)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedDocument]:
        keyword_results = self.bm25.retrieve(query, top_k)
        vector_results = self.vector.retrieve(query, top_k)
        combined = {}
        for weight, results in ((1 - self.vector_weight, keyword_results), (self.vector_weight, vector_results)):
            for rank, doc in enumerate(results, start=1):
                if doc.document_id not in combined:
                    combined[doc.document_id] = RetrievedDocument(doc.document_id, doc.text, doc.source, 0.0, doc.metadata)
                combined[doc.document_id].score += weight / (60 + rank)
        ranked = sorted(combined.values(), key=lambda item: item.score, reverse=True)
        return ranked[:max(0, top_k)]
