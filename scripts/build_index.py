from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adaptive_rag.data.chunk_documents import chunk_documents
from adaptive_rag.data.load_dataset import load_dataset
from adaptive_rag.data.preprocess import normalize_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "indexes" / "chunks.jsonl")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--text-column", default="context")
    args = parser.parse_args()

    frame = normalize_records(load_dataset(args.input))
    text_column = args.text_column if args.text_column in frame.columns else "answer"
    if text_column not in frame.columns:
        raise ValueError(f"Text column '{args.text_column}' and fallback 'answer' are missing.")
    records = frame[[text_column]].dropna().drop_duplicates().to_dict(orient="records")
    documents = [{"text": row[text_column], "source": f"{args.input.name}:{index}"} for index, row in enumerate(records)]
    chunks = chunk_documents(documents, args.chunk_size, args.overlap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in chunks), encoding="utf-8")
    print(f"Saved {len(chunks):,} chunks to {args.output}")


if __name__ == "__main__":
    main()
