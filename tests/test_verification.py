import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adaptive_rag.schemas import RetrievedDocument
from adaptive_rag.verification.nli_verifier import NliVerifier


class VerificationTests(unittest.TestCase):
    def test_matching_evidence_is_supported(self):
        verifier = NliVerifier()
        evidence = [RetrievedDocument("d1", "Python is a programming language.")]
        result = verifier.verify("Python is a programming language.", evidence)
        self.assertEqual(result.status, "supported")
        self.assertEqual(result.evidence_ids, ["d1"])

    def test_empty_evidence_is_insufficient(self):
        result = NliVerifier().verify("Python is a language.", [])
        self.assertEqual(result.status, "insufficient")


if __name__ == "__main__":
    unittest.main()
