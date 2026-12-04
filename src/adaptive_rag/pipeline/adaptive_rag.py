from adaptive_rag.adaptation.complexity import analyze_query
from adaptive_rag.adaptation.policy import decide_retrieval
from adaptive_rag.config import AdaptiveRAGConfig
from adaptive_rag.generation.llm import AnswerGenerator
from adaptive_rag.retrieval.hybrid import HybridRetriever
from adaptive_rag.schemas import Evidence, SystemResponse


class AdaptiveRAGPipeline:
    def __init__(self, documents, config=None, generator=None, retriever=None):
        self.config = config or AdaptiveRAGConfig()
        self.generator = generator or AnswerGenerator()
        self.retriever = retriever or HybridRetriever(documents)

    def run(self, question, conversation_history=None):
        analysis = analyze_query(question, self.config)
        decision = decide_retrieval(analysis, self.config)
        if not decision.retrieve:
            answer = self.generator.generate(question, conversation_history=conversation_history)
            return SystemResponse(question, answer.text, analysis.complexity, False)
        retrieved = self.retriever.retrieve(question, decision.top_k)
        answer = self.generator.generate(question, retrieved, conversation_history)
        evidence = [Evidence(doc.document_id, doc.text, doc.source, doc.score) for doc in retrieved]
        confidence = max((doc.score for doc in retrieved), default=0.0)
        abstained = not retrieved or confidence < self.config.min_retrieval_score
        text = "I do not have enough relevant evidence to answer confidently." if abstained and self.config.abstain_when_unsupported else answer.text
        return SystemResponse(question, text, analysis.complexity, True, 1, evidence, confidence=confidence, abstained=abstained)
