import re
from adaptive_rag.schemas import RetrievedDocument


def build_prompt(question: str, evidence: list[RetrievedDocument], conversation_history=None) -> str:
    history = list(conversation_history or [])[-8:]
    history_text = "\n".join(
        f"{str(item.get('role', 'user')).title()}: {str(item.get('content', '')).strip()}"
        for item in history
        if str(item.get("content", "")).strip()
    )
    history_section = f"Recent conversation (use only to resolve references in the current question):\n{history_text}\n\n" if history_text else ""
    if not evidence:
        return (
            "Answer the user's current question using your general knowledge and recent conversation context. Be clear and concise. "
            "If you are unsure, state the uncertainty instead of inventing details.\n\n"
            f"{history_section}"
            f"Question: {question}\n\nAnswer:"
        )
    context = "\n\n".join(f"[{doc.document_id}] {doc.text}" for doc in evidence)
    return (
        "Answer the question using the evidence below. Cite sources with their bracketed IDs, such as [web_1]. Do not add facts that the evidence does not support. "
        "If the evidence is insufficient or conflicting, say what is missing.\n\n"
        f"{history_section}"
        f"Question: {question}\n\nEvidence:\n{context}\n\nAnswer:"
    )


def split_claims(answer: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", answer.strip()) if part.strip()]

