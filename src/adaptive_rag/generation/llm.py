import json
import os
from pathlib import Path
from collections.abc import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from adaptive_rag.schemas import GeneratedAnswer, RetrievedDocument
from adaptive_rag.generation.prompts import build_prompt, split_claims


def load_project_env():
    env_file = Path(__file__).resolve().parents[3] / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class OllamaModel:
    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: int | None = None):
        load_project_env()
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout or int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "600"))
        self.num_predict = int(os.getenv("OLLAMA_NUM_PREDICT", "256"))

    def __call__(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": self.num_predict},
        }).encode("utf-8")
        request = Request(f"{self.base_url}/api/generate", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            if error.code == 404:
                raise RuntimeError(f"Ollama model '{self.model}' is not installed. Run: ollama pull {self.model}") from error
            raise RuntimeError(f"Ollama returned HTTP {error.code}: {detail}") from error
        except URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise RuntimeError(
                    f"Ollama took longer than {self.timeout} seconds. Check that Ollama is running; "
                    "for a quicker test, use --limit 1."
                ) from error
            raise RuntimeError("Ollama is not running. Install and start Ollama, then run the model once in a terminal.") from error
        except TimeoutError as error:
            raise RuntimeError(
                f"Ollama took longer than {self.timeout} seconds. Check that Ollama is running; "
                "for a quicker test, use --limit 1."
            ) from error
        text = result.get("response", "").strip()
        if not text:
            raise RuntimeError("Ollama returned an empty answer.")
        return text

    def installed_models(self) -> list[str]:
        request = Request(f"{self.base_url}/api/tags", headers={"Accept": "application/json"})
        try:
            with urlopen(request, timeout=3) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:
            return []
        return [item.get("name", "") for item in payload.get("models", []) if item.get("name")]


class AnswerGenerator:
    def __init__(self, model: Callable[[str], str] | None = None, model_name: str | None = None):
        load_project_env()
        backend = os.getenv("ADAPTIVERAG_LLM_BACKEND", "ollama").lower()
        if model is None and backend == "ollama":
            self.model = OllamaModel()
            self.model_name = model_name or self.model.model
        else:
            self.model = model
            self.model_name = model_name or ("custom-model" if model else "extractive-baseline")

    def generate(self, question: str, evidence: list[RetrievedDocument] | None = None, conversation_history=None) -> GeneratedAnswer:
        evidence = evidence or []
        if self.model is not None:
            text = str(self.model(build_prompt(question, evidence, conversation_history))).strip()
        elif evidence:
            text = " ".join(document.text.strip() for document in evidence[:3] if document.text.strip())
        else:
            text = "No language model is configured, so I cannot generate an open-domain answer yet."
        return GeneratedAnswer(text, self.model_name, split_claims(text))
