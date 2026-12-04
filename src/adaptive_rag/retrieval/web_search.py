from adaptive_rag.schemas import RetrievedDocument


def search_current_web(query: str, max_results: int = 5) -> list[RetrievedDocument]:
    if not query.strip():
        return []
    try:
        from ddgs import DDGS

        results = DDGS().text(query, max_results=max_results)
    except ImportError as error:
        raise RuntimeError("Live search needs ddgs in the same Python environment as Streamlit. Run: python -m pip install ddgs") from error
    except Exception as error:
        raise RuntimeError(f"Live web search failed: {error}") from error

    documents = []
    for index, result in enumerate(results or [], start=1):
        title = str(result.get("title", "")).strip()
        body = str(result.get("body", "")).strip()
        url = str(result.get("href", "")).strip()
        date = str(result.get("date", "")).strip()
        text = " — ".join(part for part in (title, body, f"Published: {date}" if date else "") if part)
        if not text:
            continue
        documents.append(
            RetrievedDocument(
                document_id=f"web_{index}",
                text=text,
                source=url or title or f"Web result {index}",
                score=1.0 / index,
                metadata={"title": title, "date": date, "url": url},
            )
        )
    return documents
