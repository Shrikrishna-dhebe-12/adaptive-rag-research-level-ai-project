import os
import re

from adaptive_rag.schemas import ClaimVerification, RetrievedDocument


def terms(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower()))


class NliVerifier:
    """Evidence verifier with an explicit lexical baseline and optional local NLI model."""

    DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

    def __init__(
        self,
        entailment_threshold: float = 0.5,
        contradiction_threshold: float = 0.5,
        backend: str | None = None,
        model_name: str | None = None,
    ):
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.backend = (backend or os.getenv("ADAPTIVERAG_VERIFIER", "lexical")).lower()
        self.model_name = model_name or os.getenv("ADAPTIVERAG_NLI_MODEL", self.DEFAULT_MODEL)
        if self.backend not in {"lexical", "transformers"}:
            raise ValueError("Verifier backend must be 'lexical' or 'transformers'.")
        self._tokenizer = None
        self._model = None
        self._torch = None

    def _load_model(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "The Transformers verifier needs the optional dependencies. Run: "
                'python -m pip install -e ".[nli]"'
            ) from error
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.eval()
            self._torch = torch
        except Exception as error:
            raise RuntimeError(f"Could not load NLI model '{self.model_name}': {error}") from error

    def _nli_scores(self, premise: str, hypothesis: str) -> dict[str, float]:
        self._load_model()
        inputs = self._tokenizer(premise, hypothesis, truncation=True, return_tensors="pt")
        with self._torch.no_grad():
            probabilities = self._torch.softmax(self._model(**inputs).logits[0], dim=-1).tolist()
        labels = getattr(self._model.config, "id2label", {}) or {}
        scores = {}
        for index, probability in enumerate(probabilities):
            label = str(labels.get(index, labels.get(str(index), ""))).lower()
            if "entail" in label:
                scores["supported"] = float(probability)
            elif "contrad" in label:
                scores["contradicted"] = float(probability)
            elif "neutral" in label:
                scores["insufficient"] = float(probability)
        if len(scores) != 3:
            raise RuntimeError(f"NLI model has unexpected class labels: {labels}")
        return scores

    def verify(self, claim: str, evidence: list[RetrievedDocument]) -> ClaimVerification:
        claim_terms = terms(claim)
        if not claim_terms or not evidence:
            return ClaimVerification(claim, "insufficient", 0.0, [], "No usable claim or evidence was available.")

        best_score = 0.0
        best_status = "insufficient"
        best_document = None
        if self.backend == "transformers":
            for document in evidence:
                scores = self._nli_scores(document.text, claim)
                status = max(scores, key=scores.get)
                score = scores[status]
                if score > best_score:
                    best_score, best_status, best_document = score, status, document
            confidence = best_score
            if best_status == "supported" and best_score < self.entailment_threshold:
                best_status = "insufficient"
            if best_status == "contradicted" and best_score < self.contradiction_threshold:
                best_status = "insufficient"
            explanation = f"Local NLI model {self.model_name} classified this claim as {best_status}."
            ids = [best_document.document_id] if best_document is not None else []
            return ClaimVerification(claim, best_status, confidence, ids, explanation)

        for document in evidence:
            evidence_terms = terms(document.text)
            score = len(claim_terms & evidence_terms) / len(claim_terms)
            if score > best_score:
                best_score = score
                best_document = document

        if best_score >= self.entailment_threshold:
            status = "supported"
            explanation = "High lexical overlap only; this is a baseline signal, not semantic entailment verification."
        elif best_score <= self.contradiction_threshold:
            status = "insufficient"
            explanation = "The available evidence has little lexical overlap with the claim."
        else:
            status = "insufficient"
            explanation = "The evidence overlap is inconclusive."

        ids = [best_document.document_id] if best_document is not None and best_score > 0 else []
        if status != "supported":
            explanation = f"{explanation} The lexical verifier cannot reliably detect contradictions."
        return ClaimVerification(claim, status, best_score, ids, explanation)

    def verify_answer(self, claims: list[str], evidence: list[RetrievedDocument]) -> list[ClaimVerification]:
        return [self.verify(claim, evidence) for claim in claims]
