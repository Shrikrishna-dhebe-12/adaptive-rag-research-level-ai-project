import math
import re
from collections import Counter
from typing import Any

from adaptive_rag.schemas import RetrievedDocument


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


class BM25Retriever:
    def __init__(self, documents: list[str | dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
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
            self.tokens.append(tokenize(text))
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.avg_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        self.doc_frequency = Counter(token for tokens in self.tokens for token in set(tokens))

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedDocument]:
        query_tokens = tokenize(query)
        if not query_tokens or not self.documents:
            return []
        scored = []
        total = len(self.documents)
        for index, tokens in enumerate(self.tokens):
            frequencies = Counter(tokens)
            score = 0.0
            for term in query_tokens:
                frequency = frequencies[term]
                if not frequency:
                    continue
                df = self.doc_frequency[term]
                idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
                denominator = frequency + self.k1 * (1 - self.b + self.b * self.lengths[index] / max(self.avg_length, 1))
                score += idf * frequency * (self.k1 + 1) / denominator
            if score > 0:
                doc = self.documents[index]
                scored.append(RetrievedDocument(doc.document_id, doc.text, doc.source, score, doc.metadata))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:max(0, top_k)]
