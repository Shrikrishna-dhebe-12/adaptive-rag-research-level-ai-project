from adaptive_rag.adaptation.complexity import analyze_query
from adaptive_rag.generation.llm import AnswerGenerator
from adaptive_rag.schemas import SystemResponse


def run_direct(question: str, generator: AnswerGenerator | None = None, conversation_history=None) -> SystemResponse:
    generator = generator or AnswerGenerator()
    analysis = analyze_query(question)
    answer = generator.generate(question, conversation_history=conversation_history)
    return SystemResponse(question, answer.text, analysis.complexity, False, confidence=0.0, warnings=["Direct answer baseline has no retrieved evidence."])
