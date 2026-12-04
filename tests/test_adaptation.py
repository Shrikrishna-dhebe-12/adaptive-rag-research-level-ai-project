import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adaptive_rag.adaptation.complexity import analyze_query
from adaptive_rag.adaptation.policy import decide_retrieval
from adaptive_rag.config import AdaptiveRAGConfig


class AdaptationTests(unittest.TestCase):
    def setUp(self):
        self.config = AdaptiveRAGConfig()

    def test_simple_question_skips_retrieval(self):
        analysis = analyze_query("What is Python?", self.config)
        decision = decide_retrieval(analysis, self.config)
        self.assertEqual(analysis.complexity, "simple")
        self.assertFalse(decision.retrieve)

    def test_comparison_question_uses_retrieval(self):
        analysis = analyze_query("Compare transformer models using research evidence", self.config)
        decision = decide_retrieval(analysis, self.config)
        self.assertEqual(analysis.complexity, "complex")
        self.assertTrue(decision.retrieve)
        self.assertGreater(decision.top_k, 0)


if __name__ == "__main__":
    unittest.main()
