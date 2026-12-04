"""A tiny, beginner-friendly Adaptive RAG learning prototype."""

from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_FILE = PROJECT_ROOT / "data" / "knowledge.txt"


def load_notes():
    """Read simple [topic] sections from the local knowledge file."""
    notes = []
    topic = ""
    text = []

    for line in KNOWLEDGE_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            if text:
                notes.append({"topic": topic, "text": " ".join(text)})
            topic = line[1:-1]
            text = []
        else:
            text.append(line)

    if text:
        notes.append({"topic": topic, "text": " ".join(text)})
    return notes


def words(text):
    """Get lowercase words, ignoring very common words."""
    common = {"what", "is", "are", "the", "a", "an", "of", "to", "in", "and", "how", "does", "explain"}
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in common}


def retrieve(question, notes):
    """Return the note with the most question-word matches, if any."""
    question_words = words(question)
    best_note = None
    best_score = 0

    for note in notes:
        note_words = words(note["topic"] + " " + note["text"])
        score = len(question_words & note_words)
        if score > best_score:
            best_note = note
            best_score = score

    return best_note, best_score


def answer(question, notes):
    """Choose direct response or retrieval with a very simple rule."""
    question_words = words(question)

    # A very short prompt is our simple-question example for now.
    if len(question_words) <= 2:
        return (
            "Decision: answer directly (simple-question rule)\n"
            "Answer: This starter version does not have an AI model yet. "
            "Try asking a more specific question so it can search its notes."
        )

    note, score = retrieve(question, notes)
    print("Decision: search local notes (specific question)")
    if note is None or score < 2:
        return "I do not have enough evidence in my local notes to answer that confidently."

    return f"Evidence found in [{note['topic']}]:\n{note['text']}\n\nAnswer (based only on this evidence): {note['text']}"


def main():
    notes = load_notes()
    print("AdaptiveRAG starter — ask a question, or type 'exit'.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            continue
        print("\n" + answer(question, notes))


if __name__ == "__main__":
    main()
