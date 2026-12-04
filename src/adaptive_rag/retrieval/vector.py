import math
import re
from collections import Counter
from typing import Any

from adaptive_rag.schemas import RetrievedDocument


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


class VectorRetriever:
    def __init__(self, documents: list[str | dict[str, Any]]):
        self.documents = []
        self.tokens = []
        for index, item in enumerate(documents):
            if isinstance(item, str):
                text, source, metadata = item, f"doc_{index}", {}
            else:
                text = str(item.get("text", ""))
                source = str(item.get("source", item.get("document_id", f"doc_{index}")))
                metadata = dict(item.get("metadata", {}))
            self.documents.append(RetrievedDocument(str(index), text, source, 0.0, metadata))
            self.tokens.append(Counter(tokenize(text)))
        self.document_frequency = Counter(token for counts in self.tokens for token in counts)
        self.total_documents = len(self.documents)
        self.document_vectors = [self._vector(counts) for counts in self.tokens]

    def _vector(self, counts: Counter) -> dict[str, float]:
        vector = {}
        for token, count in counts.items():
            df = self.document_frequency.get(token, 0)
            idf = math.log(1 + (self.total_documents + 1) / (df + 1))
            vector[token] = (1 + math.log(count)) * idf
        return vector

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedDocument]:
        query_counts = Counter(tokenize(query))
        if not query_counts or not self.documents:
            return []
        query_vector = self._vector(query_counts)
        query_norm = math.sqrt(sum(value * value for value in query_vector.values())) or 1.0
        scored = []
        for index, counts in enumerate(self.tokens):
            document_vector = self.document_vectors[index]
            doc_norm = math.sqrt(sum(value * value for value in document_vector.values())) or 1.0
            score = sum(value * document_vector.get(term, 0.0) for term, value in query_vector.items()) / (query_norm * doc_norm)
            if score > 0:
                doc = self.documents[index]
                scored.append(RetrievedDocument(doc.document_id, doc.text, doc.source, score, doc.metadata))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:max(0, top_k)]
