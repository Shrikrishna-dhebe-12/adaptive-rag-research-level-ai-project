# AdaptiveRAG

AdaptiveRAG is a two-person research prototype for studying whether a language model can answer more reliably while avoiding unnecessary document searches. It classifies a question, chooses direct answering or retrieval, generates an answer, checks claims against retrieved passages, and can abstain when its evidence check fails.

The repository includes a Streamlit chat interface, local Ollama generation, BM25 and TF-IDF retrieval combined with reciprocal-rank fusion, optional live web search, dataset preparation notebooks, an experiment runner, and an optional Transformers-based NLI verifier.

## Current research status

This is a runnable prototype, not a completed research result or production system. The default verifier is a lexical-overlap baseline and cannot reliably identify contradictions. Set `ADAPTIVERAG_VERIFIER=transformers` to use the optional DeBERTa NLI model. The complexity classifier and retrieval thresholds are rule-based starting points, not learned or calibrated models. Report measured results and limitations; do not describe the prototype as proven to reduce hallucinations until experiments support that claim.

The optional model `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` is loaded locally through Transformers and PyTorch. Its first use downloads model files and needs disk space and memory. See the [model card](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) for training data and limitations.

## Requirements

- Windows 10/11, Python 3.10 or newer, and PowerShell.
- Ollama installed and running for generated chat answers. The configured default is `llama3.2:3b`; install it once with `ollama pull llama3.2:3b`.
- Internet access is only needed for package/model downloads, dataset downloads, and live search. The local document pipeline can run offline after setup.

## Run the chat app in VS Code

Open this project folder in VS Code, open **Terminal → New Terminal**, and run these commands from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[app,dev]"
Copy-Item .env.example .env
ollama pull llama3.2:3b
ollama serve
```

Keep `ollama serve` running. Open a second VS Code terminal, activate the same environment, then start the app:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app/streamlit_app.py
```

If PowerShell blocks environment activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again. If `ollama` is not recognized, restart VS Code after installing Ollama so its terminal refreshes PATH; verify with `ollama --version`.

The app can answer directly with the local model, search the local index, and search the web for current-information questions. Live search uses `ddgs`, already included in the project dependencies. Current web results are short search snippets, so check the displayed links and dates for important claims.

## Prepare the included datasets and document index

The notebooks in `notebooks/` download and clean RAGTruth and HaluEval into `data/raw/` and `data/processed/`. Dataset files and generated indexes are excluded from Git so the public repository stays small; run the notebooks to recreate them. Check each dataset's original license, labels, and terms before redistributing its files or publishing results.

Build a searchable local index from the cleaned HaluEval knowledge passages:

```powershell
python scripts/build_index.py data/processed/halueval_qa_clean.csv --text-column context
```

This creates `indexes/chunks.jsonl`. If the processed dataset is missing, open and run `notebooks/02_halueval_cleaning.ipynb` first. For RAGTruth, use its `context` column when preparing the index if that field contains the source evidence you intend to retrieve.

## Run a small experiment

With Ollama running and the index built, run the four system configurations on a small sample first:

```powershell
python scripts/run_experiments.py data/processed/halueval_qa_clean.csv --documents indexes/chunks.jsonl --limit 20
```

The script writes per-answer JSONL files and a comparison CSV under `outputs/results/`. The report includes retrieval and abstention rates, latency, exact match, and token F1 against `right_answer` (or `answer`). Exact match and token F1 are lexical diagnostics, not robust semantic answer-quality measures. Keep model, dataset version, sample size, and configuration fixed when comparing systems. Increase `--limit` after confirming runtime and memory use.

Each answer is printed as it completes and saved immediately. To resume with the adaptive systems after the first two systems have finished, add `--systems adaptive_rag adaptive_verified`. For a quick first check, use `--limit 1`. Use `\.venv\Scripts\python.exe` instead of `python` if you want to force the project's virtual environment.

To use the optional NLI verifier, install its dependencies and set the backend before starting Streamlit or running experiments:

```powershell
python -m pip install -e ".[nli]"
$env:ADAPTIVERAG_VERIFIER = "transformers"
streamlit run app/streamlit_app.py
```

On CPU, NLI verification may add noticeable latency. The first use downloads the selected model. To return to the lexical baseline, use `$env:ADAPTIVERAG_VERIFIER = "lexical"` or remove the variable.

## Project layout

```text
app/                    Streamlit chat and comparison UI
configs/                Default and experiment settings
data/raw/               Downloaded source datasets (ignored by Git)
data/processed/         Cleaned dataset files (ignored by Git)
indexes/                Generated searchable chunks (ignored by Git)
notebooks/              RAGTruth and HaluEval cleaning notebooks
outputs/results/        Experiment answers and comparison reports
scripts/                Dataset, index, and experiment commands
src/adaptive_rag/       Retrieval, generation, adaptation, verification, evaluation
tests/                  Unit tests for core retrieval and decision behavior
```

## Experiment configurations

| System | Retrieval | Verification |
| --- | --- | --- |
| Direct | None | None |
| Traditional RAG | Fixed-depth hybrid retrieval | None |
| Adaptive RAG | Rule-based complexity policy | None |
| Adaptive RAG + verification | Adaptive retrieval with bounded re-retrieval | Lexical baseline or optional local NLI |

Treat each configuration as an experimental condition, not proof of better quality. For a defensible evaluation, use the same held-out questions and local corpus for each system, record the model and settings, inspect a sample of outputs, and report cases where the verifier or retrieval policy fails. The included script reports latency and lightweight reference overlap; it does not calculate a benchmark hallucination rate or calibration score.

## Common commands

```powershell
python scripts/prepare_data.py INPUT.csv --output data/processed/cleaned.csv --required question --deduplicate-by question
python scripts/build_index.py data/processed/cleaned.csv --text-column context
python scripts/run_experiments.py data/processed/halueval_qa_clean.csv --documents indexes/chunks.jsonl --limit 20
python -m unittest discover -s tests -v
```

The unit tests cover core code behavior only. They do not validate LLM answer quality, dataset suitability, live search, or the scientific claims in a report.

## Limitations

- Rule-based complexity and retrieval policies can make poor decisions.
- BM25 and the in-house TF-IDF retriever are lexical methods; the current vector retriever does not use neural sentence embeddings.
- Local LLM output quality depends on the model and machine.
- NLI classification is probabilistic and does not establish factual truth; retrieved evidence itself can be wrong or stale.
- Live search currently supplies short snippets rather than complete, independently validated pages.
- Dataset formats and annotation meanings differ; keep transformations and dataset-specific results traceable.
- This prototype is for research and learning, not high-stakes use.


## dig structure
<img width="3072" height="4080" alt="IMG20261204211412" src="https://github.com/user-attachments/assets/1a1a0954-d485-427f-ad36-11519cf6b19b" />
