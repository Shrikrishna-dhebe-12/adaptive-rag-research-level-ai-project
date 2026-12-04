import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adaptive_rag.data.chunk_documents import chunk_documents
from adaptive_rag.retrieval.bm25 import BM25Retriever
from adaptive_rag.retrieval.hybrid import HybridRetriever


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.documents = [
            {"text": "Python is a programming language.", "source": "python"},
            {"text": "Transformers use attention mechanisms.", "source": "transformers"},
        ]

    def test_bm25_returns_relevant_document(self):
        results = BM25Retriever(self.documents).retrieve("Python programming", top_k=1)
        self.assertEqual(results[0].source, "python")

    def test_hybrid_returns_ranked_documents(self):
        results = HybridRetriever(self.documents).retrieve("attention transformers", top_k=2)
        self.assertEqual(results[0].source, "transformers")

    def test_chunk_documents_uses_overlap(self):
        chunks = chunk_documents(["one two three four five six"], chunk_size=4, overlap=2)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1]["text"], "three four five six")


if __name__ == "__main__":
    unittest.main()
