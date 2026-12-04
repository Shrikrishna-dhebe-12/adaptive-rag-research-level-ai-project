from collections.abc import Iterable, Mapping
from typing import Any


def chunk_documents(
    documents: Iterable[str | Mapping[str, Any]],
    chunk_size: int = 500,
    overlap: int = 50,
    text_key: str = "text",
) -> list[dict[str, Any]]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks = []
    step = chunk_size - overlap

    for document_index, document in enumerate(documents):
        if isinstance(document, str):
            text = document
            metadata = {}
        else:
            text = document.get(text_key, "")
            metadata = {key: value for key, value in document.items() if key != text_key}

        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        text = " ".join(text.split())
        if not text:
            continue

        words = text.split(" ")
        for start in range(0, len(words), step):
            part = words[start:start + chunk_size]
            if not part:
                break
            chunk_index = len(chunks)
            chunks.append({
                "chunk_id": f"doc_{document_index}_chunk_{start // step}",
                "document_index": document_index,
                "chunk_index": start // step,
                "text": " ".join(part),
                "metadata": metadata.copy(),
            })
            if start + chunk_size >= len(words):
                break

    return chunks

