from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adaptive_rag.data.load_dataset import load_dataset
from adaptive_rag.data.preprocess import preprocess_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "cleaned.csv")
    parser.add_argument("--required", nargs="+", default=["question"])
    parser.add_argument("--deduplicate-by", nargs="*", default=[])
    args = parser.parse_args()

    frame = load_dataset(args.input)
    clean = preprocess_dataset(frame, tuple(args.required), tuple(args.deduplicate_by))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved {len(clean):,} records to {args.output}")


if __name__ == "__main__":
    main()
