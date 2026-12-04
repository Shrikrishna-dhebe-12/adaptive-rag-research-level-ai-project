from pathlib import Path
import argparse
import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from adaptive_rag.adaptation.complexity import analyze_query
from adaptive_rag.evaluation.metrics import reference_metrics, response_metrics
from adaptive_rag.evaluation.reporting import save_report
from adaptive_rag.evaluation.run_experiment import run_experiment
from adaptive_rag.generation.llm import AnswerGenerator
from adaptive_rag.pipeline.adaptive_rag import AdaptiveRAGPipeline
from adaptive_rag.pipeline.adaptive_verified import run_adaptive_verified
from adaptive_rag.pipeline.direct import run_direct
from adaptive_rag.pipeline.traditional_rag import run_traditional_rag
from adaptive_rag.retrieval.hybrid import HybridRetriever
from adaptive_rag.data.load_dataset import load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", type=Path)
    parser.add_argument("--documents", type=Path, default=ROOT / "indexes" / "chunks.jsonl")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=["direct", "traditional_rag", "adaptive_rag", "adaptive_verified"],
        default=["direct", "traditional_rag", "adaptive_rag", "adaptive_verified"],
        help="Choose systems to run. Use this to resume after a system has completed.",
    )
    args = parser.parse_args()

    questions = load_dataset(args.questions).head(args.limit).to_dict(orient="records")
    documents = load_dataset(args.documents).to_dict(orient="records")
    retriever = HybridRetriever(documents)
    adaptive_pipeline = AdaptiveRAGPipeline(documents, retriever=retriever)
    systems = {
        "direct": lambda question: run_direct(question),
        "traditional_rag": lambda question: run_traditional_rag(question, documents, retriever=retriever),
        "adaptive_rag": lambda question: adaptive_pipeline.run(question),
        "adaptive_verified": lambda question: run_adaptive_verified(question, documents, retriever=retriever),
    }
    summary = {}
    report_path = ROOT / "outputs" / "results" / "comparison.csv"
    for name in ("direct", "traditional_rag"):
        saved_path = ROOT / "outputs" / "results" / f"{name}.jsonl"
        if name not in args.systems and saved_path.exists():
            saved_rows = [json.loads(line) for line in saved_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            saved_responses = [SimpleNamespace(**row) for row in saved_rows]
            if len(saved_responses) == len(questions):
                summary[name] = {
                    **response_metrics(saved_responses),
                    **reference_metrics(saved_responses, questions),
                    "mean_latency_seconds": None,
                    "total_latency_seconds": None,
                }

    for name in args.systems:
        runner = systems[name]
        output_path = ROOT / "outputs" / "results" / f"{name}.jsonl"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("", encoding="utf-8")

        def checkpoint(response, completed):
            with output_path.open("a", encoding="utf-8") as output_file:
                output_file.write(json.dumps(asdict(response), ensure_ascii=False) + "\n")
            print(f"{name}: {completed}/{len(questions)} answers saved", flush=True)

        responses, timing = run_experiment(questions, runner, checkpoint)
        summary[name] = {**response_metrics(responses), **reference_metrics(responses, questions), **timing}
        save_report(summary, report_path)
    print(f"Saved experiment comparison to {report_path}")


if __name__ == "__main__":
    main()
