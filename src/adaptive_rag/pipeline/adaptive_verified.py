from typing import Any
from adaptive_rag.adaptation.complexity import analyze_query
from adaptive_rag.adaptation.policy import decide_retrieval
from adaptive_rag.config import AdaptiveRAGConfig
from adaptive_rag.generation.llm import AnswerGenerator
from adaptive_rag.retrieval.hybrid import HybridRetriever
from adaptive_rag.schemas import Evidence, SystemResponse
from adaptive_rag.adaptation.uncertainty import should_reretrieve
from adaptive_rag.verification.nli_verifier import NliVerifier


def run_adaptive_verified(
    question: str,
    documents: list[str | dict[str, Any]],
    config: AdaptiveRAGConfig | None = None,
    generator: AnswerGenerator | None = None,
    verifier: NliVerifier | None = None,
    retriever: HybridRetriever | None = None,
    conversation_history=None,
) -> SystemResponse:
    config = config or AdaptiveRAGConfig()
    generator = generator or AnswerGenerator()
    verifier = verifier or NliVerifier()
    analysis = analyze_query(question, config)
    decision = decide_retrieval(analysis, config)

    if not decision.retrieve:
        answer = generator.generate(question, conversation_history=conversation_history)
        return SystemResponse(question, answer.text, analysis.complexity, False, confidence=0.0)

    retriever = retriever or HybridRetriever(documents)
    retrieved = retriever.retrieve(question, decision.top_k)
    answer = generator.generate(question, retrieved, conversation_history)
    verifications = verifier.verify_answer(answer.claims, retrieved)
    retry_count = 0

    while should_reretrieve(verifications, retry_count, config):
        retry_count += 1
        expanded = retriever.retrieve(question, min(config.max_top_k, decision.top_k + retry_count * 2))
        known = {item.document_id for item in retrieved}
        new_documents = [item for item in expanded if item.document_id not in known]
        if not new_documents:
            break
        retrieved.extend(new_documents)
        answer = generator.generate(question, retrieved, conversation_history)
        verifications = verifier.verify_answer(answer.claims, retrieved)

    all_supported = bool(verifications) and all(item.status == "supported" for item in verifications)
    abstained = not all_supported
    if abstained and config.abstain_when_unsupported:
        answer_text = "I cannot confidently answer because the available evidence is insufficient."
    else:
        answer_text = answer.text
    evidence = [Evidence(item.document_id, item.text, item.source, item.score) for item in retrieved]
    confidence = min((item.confidence for item in verifications), default=0.0)
    warnings = [] if all_supported else ["One or more answer claims were not supported by the verifier."]
    return SystemResponse(question, answer_text, analysis.complexity, True, 1 + retry_count, evidence, verifications, confidence, abstained, warnings)
