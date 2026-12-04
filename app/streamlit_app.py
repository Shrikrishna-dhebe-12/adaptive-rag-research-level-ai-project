import os
from pathlib import Path
import re
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adaptive_rag.adaptation.complexity import analyze_query
from adaptive_rag.adaptation.policy import decide_retrieval
from adaptive_rag.config import AdaptiveRAGConfig
from adaptive_rag.data.load_dataset import load_dataset
from adaptive_rag.generation.llm import AnswerGenerator, OllamaModel, load_project_env
from adaptive_rag.pipeline.adaptive_rag import AdaptiveRAGPipeline
from adaptive_rag.pipeline.adaptive_verified import run_adaptive_verified
from adaptive_rag.pipeline.direct import run_direct
from adaptive_rag.pipeline.traditional_rag import run_traditional_rag
from adaptive_rag.retrieval.web_search import search_current_web
from adaptive_rag.retrieval.hybrid import HybridRetriever
from adaptive_rag.schemas import Evidence, SystemResponse

st.set_page_config(page_title="AdaptiveRAG Studio", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
    :root {--ink:#102a43;--muted:#627d98;--line:#d9e2ec;--blue:#1668dc;--cyan:#46c2d1;--surface:#ffffff;--soft:#f3f7fb;}
    .stApp {background:linear-gradient(180deg,#f5f9fd 0%,#ffffff 42%);color:var(--ink);}
    .block-container {max-width:1320px;padding-top:1.5rem;padding-bottom:3rem;}
    [data-testid="stSidebar"] {background:#102a43;}
    [data-testid="stSidebar"] * {color:#edf5ff;}
    [data-testid="stSidebar"] [data-testid="stMetricValue"] {color:#fff;}
    .brand {font-size:.82rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:#8ddce5;margin:.2rem 0 .7rem;}
    .hero {padding:2rem 2.2rem;border-radius:22px;background:radial-gradient(circle at 85% 5%,#2980b9 0,#176b87 30%,#102a43 76%);color:white;margin:.2rem 0 1.1rem;box-shadow:0 18px 45px rgba(16,42,67,.15);}
    .hero h1 {color:white;font-size:2.6rem;line-height:1.08;margin:0 0 .65rem;letter-spacing:-.04em;}
    .hero p {color:#d9f0f5;font-size:1.08rem;margin:0;max-width:850px;line-height:1.55;}
    .eyebrow {color:#8ddce5;text-transform:uppercase;font-size:.76rem;letter-spacing:.15em;font-weight:800;margin-bottom:.65rem;}
    .panel {border:1px solid var(--line);border-radius:16px;background:var(--surface);padding:1.15rem 1.25rem;box-shadow:0 5px 18px rgba(16,42,67,.045);margin-bottom:.7rem;}
    .panel h3 {margin:.1rem 0 .55rem;color:var(--ink);font-size:1.07rem;}
    .panel p {color:var(--muted);margin:0;line-height:1.5;}
    .answer-box {padding:1.2rem 1.35rem;border-left:4px solid #21a179;border-radius:8px 15px 15px 8px;background:#effaf6;margin:.5rem 0 1rem;}
    div[data-testid="stButton"] button[kind="primary"] {border-radius:10px;font-weight:700;min-height:2.9rem;}
    div[data-testid="stTextArea"] textarea {border-radius:12px;}
    </style>
    """,
    unsafe_allow_html=True,
)

load_project_env()
index_path = Path(os.getenv("ADAPTIVERAG_INDEX_PATH", ROOT / "indexes" / "chunks.jsonl"))
if not index_path.is_absolute():
    index_path = ROOT / index_path
knowledge_path = Path(os.getenv("ADAPTIVERAG_KNOWLEDGE_PATH", ROOT / "data" / "knowledge.txt"))
if not knowledge_path.is_absolute():
    knowledge_path = ROOT / knowledge_path
@st.cache_resource(show_spinner="Loading the local search index…")
def load_index(path, modified_time):
    loaded_documents = load_dataset(path).to_dict(orient="records")
    return loaded_documents, HybridRetriever(loaded_documents)


if index_path.exists() and index_path.stat().st_size > 0:
    documents, local_retriever = load_index(str(index_path), index_path.stat().st_mtime)
    knowledge_name = index_path.name
else:
    documents = []
    local_retriever = HybridRetriever([])
    knowledge_name = "No search index"


def load_topic_notes(path):
    if not path.exists():
        return []
    notes = []
    topic = ""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            if topic and lines:
                notes.append({"topic": topic, "text": " ".join(lines)})
            topic = line[1:-1].strip()
            lines = []
        elif line:
            lines.append(line)
    if topic and lines:
        notes.append({"topic": topic, "text": " ".join(lines)})
    return notes


def find_direct_note(question, notes):
    query_terms = set(re.findall(r"\b\w+\b", question.lower()))
    stop_words = {"what", "is", "are", "the", "a", "an", "of", "to", "in", "and", "how", "does", "do", "explain", "tell", "me", "about"}
    query_terms -= stop_words
    best = None
    best_score = 0
    for note in notes:
        topic_terms = set(re.findall(r"\b\w+\b", note["topic"].lower()))
        score = len(query_terms & topic_terms)
        if score > best_score:
            best, best_score = note, score
    return best if best_score else None


topic_notes = load_topic_notes(knowledge_path)
with st.sidebar:
    st.markdown('<div class="brand">◈ AdaptiveRAG Studio</div>', unsafe_allow_html=True)
    st.caption("Research prototype · Evidence-aware AI")
    page = st.radio("Navigate", ["Workspace", "Compare", "Project guide"], label_visibility="collapsed")
    st.divider()
    st.markdown("#### Knowledge base")
    st.metric("Searchable text chunks", len(documents))
    st.caption(knowledge_name)
    st.caption(f"Direct answer notes: {len(topic_notes)}")
    ollama_model = OllamaModel()
    installed_models = ollama_model.installed_models()
    if ollama_model.model in installed_models:
        st.success(f"LLM ready · {ollama_model.model}")
    else:
        st.warning(f"LLM not ready · {ollama_model.model}")
        st.code(f"ollama pull {ollama_model.model}\nollama run {ollama_model.model}", language="powershell")
    st.divider()
    st.markdown("#### In one sentence")
    st.write("Search only when useful, ground answers in documents, and admit when evidence is missing.")

st.markdown(
    '<div class="hero"><div class="eyebrow">A research prototype for reliable answers</div><h1>Ask better questions.<br>See the evidence.</h1><p>AdaptiveRAG studies when an AI should answer directly, when it should search documents, and when it should say the evidence is not enough.</p></div>',
    unsafe_allow_html=True,
)

config = AdaptiveRAGConfig()
generator = AnswerGenerator()
examples = {
    "Choose an example…": "",
    "Simple · What is Python?": "What is Python?",
    "Evidence · What does RAG do?": "What does retrieval-augmented generation do?",
    "Technical · How does transformer attention work?": "How does attention work in transformers?",
    "Out of scope · Historical weather in Delhi": "What was the exact temperature in Delhi on January 1, 1900?",
}


def direct_note_response(question):
    note = find_direct_note(question, topic_notes)
    if note is None:
        return None
    evidence = [Evidence(f"note_{note['topic']}", note["text"], f"knowledge.txt · {note['topic']}", 1.0)]
    return SystemResponse(
        question=question,
        answer=note["text"],
        complexity="simple",
        retrieval_used=False,
        retrieval_count=0,
        evidence=evidence,
        confidence=1.0,
        warnings=["Answered directly from a matching local topic note; the retrieval engine was skipped."],
    )


def run_mode(question, mode, force_web_search=False, conversation_history=None):
    current_markers = ("latest", "recent", "current", "today", "now", "newest", "what's new", "whats new", "new information", "latest news", "this week", "this month", "this year", "as of", "2025", "2026")
    needs_web = force_web_search or any(marker in question.lower() for marker in current_markers)
    web_evidence = search_current_web(question, max_results=5) if needs_web else []
    if needs_web and not web_evidence:
        raise RuntimeError("Web search returned no results. Try a more specific query or turn off live search.")

    if mode in {"Direct answer", "Adaptive RAG", "Adaptive RAG + verification"} and not needs_web and ollama_model.model not in installed_models:
        note_response = direct_note_response(question)
        if note_response is not None:
            analysis = analyze_query(question, config)
            if analysis.complexity == "simple":
                note_response.complexity = analysis.complexity
                return note_response

    live_documents = [
        {"text": item.text, "source": item.source, "metadata": item.metadata, "document_id": item.document_id}
        for item in web_evidence
    ]
    combined_documents = live_documents if needs_web else documents

    if needs_web and mode == "Direct answer":
        answer = generator.generate(question, web_evidence, conversation_history)
        analysis = analyze_query(question, config)
        return SystemResponse(question, answer.text, analysis.complexity, True, 1, web_evidence, confidence=0.0)
    if mode == "Direct answer":
        return run_direct(question, generator, conversation_history)
    if mode == "Traditional RAG":
        return run_traditional_rag(question, combined_documents, top_k=5, generator=generator, retriever=local_retriever if not needs_web else None, conversation_history=conversation_history)
    if mode == "Adaptive RAG":
        analysis = analyze_query(question, config)
        decision = decide_retrieval(analysis, config)
        if needs_web and not decision.retrieve:
            answer = generator.generate(question, web_evidence, conversation_history)
            return SystemResponse(question, answer.text, analysis.complexity, True, 1, web_evidence, confidence=0.0)
        return AdaptiveRAGPipeline(combined_documents, config, generator, retriever=local_retriever if not needs_web else None).run(question, conversation_history)
    return run_adaptive_verified(question, combined_documents, config, generator, retriever=local_retriever if not needs_web else None, conversation_history=conversation_history)


def show_response(response, show_verification=False):
    if response.abstained:
        st.warning(response.answer)
    else:
        st.markdown(f'<div class="answer-box"><b>Answer</b><br><br>{response.answer}</div>', unsafe_allow_html=True)
    metric_columns = st.columns(4)
    metric_columns[0].metric("Question type", response.complexity.title())
    metric_columns[1].metric("Searches", response.retrieval_count)
    metric_columns[2].metric("Evidence items", len(response.evidence))
    metric_columns[3].metric("Abstained", "Yes" if response.abstained else "No")
    st.caption(f"Evidence signal: {response.confidence:.3f} · Experimental score, not a probability.")
    for warning in response.warnings:
        st.info(warning)
    if response.evidence:
        with st.expander("Open sources and retrieved evidence", expanded=True):
            for number, item in enumerate(response.evidence, start=1):
                st.markdown(f"**{number}. {item.source or item.evidence_id}**")
                st.write(item.text)
                st.caption(f"Evidence score: {item.score:.4f}")
    if show_verification and response.verifications:
        with st.expander("Open claim checks"):
            for check in response.verifications:
                st.markdown(f"**{check.status.title()}** — {check.claim}")
                st.caption(check.explanation)

if page == "Workspace":
    st.markdown("### Chat")
    st.caption("Ask follow-up questions in the same conversation. Choose how the assistant should answer in the sidebar.")
    with st.sidebar:
        chat_mode = st.selectbox("Answer mode", ["Adaptive RAG + verification", "Adaptive RAG", "Traditional RAG", "Direct answer"])
        force_web_search = st.checkbox("Always search the web", value=False, help="Questions asking for latest, recent, current, or today's information search the web automatically.")
        if st.button("Clear conversation", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    if not st.session_state["chat_history"]:
        st.markdown("<div class='panel'><h3>Welcome to AdaptiveRAG</h3><p>Ask anything. The assistant will answer directly when it can, or search the project documents when evidence may help.</p></div>", unsafe_allow_html=True)
        suggestion_cols = st.columns(3)
        suggestions = ["What is Python?", "What does RAG do?", "How do transformers use attention?"]
        for column, suggestion in zip(suggestion_cols, suggestions):
            with column:
                if st.button(suggestion, use_container_width=True):
                    st.session_state["pending_prompt"] = suggestion
                    st.rerun()

    for item in st.session_state["chat_history"]:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item["role"] == "assistant" and item.get("response") is not None:
                response = item["response"]
                metric_cols = st.columns(4)
                metric_cols[0].caption(f"Question: {response.complexity}")
                metric_cols[1].caption(f"Searches: {response.retrieval_count}")
                metric_cols[2].caption(f"Evidence: {len(response.evidence)}")
                metric_cols[3].caption(f"Abstained: {'Yes' if response.abstained else 'No'}")
                if response.evidence:
                    with st.expander("Sources and evidence"):
                        for evidence in response.evidence:
                            if evidence.source.startswith("http"):
                                st.markdown(f"[Source]({evidence.source})")
                            else:
                                st.markdown(f"**{evidence.source or evidence.evidence_id}**")
                            st.write(evidence.text)
                if response.verifications:
                    with st.expander("Claim checks"):
                        for check in response.verifications:
                            st.markdown(f"**{check.status.title()}** — {check.claim}")
                            st.caption(check.explanation)
                for warning in response.warnings:
                    st.caption(warning)

    prompt = st.chat_input("Message AdaptiveRAG…")
    pending_prompt = st.session_state.pop("pending_prompt", None)
    prompt = prompt or pending_prompt
    if prompt and prompt.strip():
        st.session_state["chat_history"].append({"role": "user", "content": prompt, "response": None})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking · checking the question and gathering evidence…"):
                    if chat_mode == "Traditional RAG" and not documents:
                        raise RuntimeError("No search documents are available. Build the index first.")
                    conversation_history = [
                        {"role": turn["role"], "content": turn["content"]}
                        for turn in st.session_state["chat_history"][:-1]
                    ]
                    response = run_mode(prompt, chat_mode, force_web_search, conversation_history)
                if response.abstained:
                    st.warning(response.answer)
                else:
                    st.markdown(response.answer)
                metric_cols = st.columns(4)
                metric_cols[0].caption(f"Question: {response.complexity}")
                metric_cols[1].caption(f"Searches: {response.retrieval_count}")
                metric_cols[2].caption(f"Evidence: {len(response.evidence)}")
                metric_cols[3].caption(f"Abstained: {'Yes' if response.abstained else 'No'}")
                if response.evidence:
                    with st.expander("Sources and evidence", expanded=True):
                        for evidence in response.evidence:
                            if evidence.source.startswith("http"):
                                st.markdown(f"[Open source]({evidence.source})")
                            else:
                                st.markdown(f"**{evidence.source or evidence.evidence_id}**")
                            st.write(evidence.text)
                if response.verifications:
                    with st.expander("Claim checks"):
                        for check in response.verifications:
                            st.markdown(f"**{check.status.title()}** — {check.claim}")
                            st.caption(check.explanation)
                for warning in response.warnings:
                    st.caption(warning)
                st.session_state["chat_history"].append({"role": "assistant", "content": response.answer, "response": response})
            except RuntimeError as error:
                error_message = str(error)
                st.error(error_message)
                st.session_state["chat_history"].append({"role": "assistant", "content": error_message, "response": None})
    st.markdown("<div class='step'>AdaptiveRAG research prototype · Answers can be wrong; check the evidence shown with each reply.</div>", unsafe_allow_html=True)
elif page == "Compare":
    st.markdown("### Compare the four research baselines")
    st.write("Same question, four approaches. Compare how much evidence each one uses and whether it abstains.")
    with st.form("compare_form"):
        compare_question = st.text_area("Question for all systems", value="What does retrieval-augmented generation do?", height=100)
        compare = st.form_submit_button("Compare approaches  →", type="primary", disabled=not documents and not topic_notes)
    if compare:
        approaches = ["Direct answer", "Traditional RAG", "Adaptive RAG", "Adaptive RAG + verification"]
        results = {}
        try:
            for name in approaches:
                if name == "Traditional RAG" and not documents:
                    results[name] = SystemResponse(compare_question, "No search index is available.", "moderate", False, warnings=["Build an index to run this baseline."])
                else:
                    results[name] = run_mode(compare_question, name)
            st.session_state["comparison"] = results
        except RuntimeError as error:
            st.error(str(error))
    if "comparison" in st.session_state:
        results = st.session_state["comparison"]
        cards = st.columns(2, gap="large")
        for index, (name, response) in enumerate(results.items()):
            with cards[index % 2]:
                st.markdown(f"#### {name}")
                if response.abstained:
                    st.warning(response.answer)
                else:
                    st.write(response.answer)
                st.caption(f"Searches: {response.retrieval_count} · Evidence: {len(response.evidence)} · Abstained: {response.abstained}")
                if response.evidence:
                    with st.expander(f"View {name} evidence"):
                        for item in response.evidence:
                            st.write(item.text)
                            st.caption(item.source or item.evidence_id)

else:
    st.markdown("### The project in plain English")
    st.markdown('<div class="panel"><h3>What are we building?</h3><p>An AI system that decides whether a question needs document search. When it searches, it uses the retrieved text as evidence, checks the answer against that text, and can say “I don’t know” when evidence is insufficient.</p></div>', unsafe_allow_html=True)
    st.markdown("#### Why does this matter?")
    st.write("A normal chatbot may sound confident even when it is wrong. A normal RAG system searches for every question. This project investigates whether smarter search decisions and evidence checks can improve reliability while avoiding unnecessary retrieval.")
    st.markdown("#### What are we comparing?")
    comparison = st.columns(4)
    labels = [
        ("Direct", "Answers from local topic notes for supported simple examples."),
        ("Traditional RAG", "Always searches a fixed number of passages."),
        ("Adaptive RAG", "Chooses whether and how much to search."),
        ("Adaptive + checks", "Searches, checks claims, and may abstain."),
    ]
    for column, (title, description) in zip(comparison, labels):
        with column:
            st.markdown(f'<div class="panel"><h3>{title}</h3><p>{description}</p></div>', unsafe_allow_html=True)
    st.markdown("#### What will the research measure?")
    st.write("Answer quality, unsupported claims, retrieval count, abstention behavior, and response time on public datasets.")
    st.warning("This is a research demo. Generation and verification are simple baselines, not production-grade AI models.")

