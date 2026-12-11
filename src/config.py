"""Application configuration, paths, database URL, and Ollama Qwen 4B settings."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DEFAULT_DB_PATH = DATA_DIR / "campus_placements.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")


def get_database_url() -> str:
    """Return SQLAlchemy DATABASE_URL, resolving relative SQLite paths to BASE_DIR."""
    raw_url = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")
    if raw_url.startswith("sqlite:///") and not raw_url.startswith("sqlite:////"):
        rel_path = raw_url[len("sqlite:///") :]
        # Handle Windows drive-letter paths like sqlite:///C:/...
        if len(rel_path) >= 2 and rel_path[1] == ":":
            return raw_url
        abs_path = (BASE_DIR / rel_path).resolve()
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{abs_path.as_posix()}"
    return raw_url


DATABASE_URL = get_database_url()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "25"))


def get_llm(temperature: float = 0.3, num_predict: int = 512):
    """Instantiate ChatOllama configured for local Qwen 4B."""
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", OLLAMA_MODEL),
        base_url=os.getenv("OLLAMA_BASE_URL", OLLAMA_BASE_URL).rstrip("/"),
        temperature=temperature,
        num_predict=num_predict,
        client_kwargs={"timeout": float(os.getenv("OLLAMA_TIMEOUT", OLLAMA_TIMEOUT))},
    )


def check_ollama_health(timeout: float = 2.0) -> tuple[bool, bool, str]:
    """Check whether Ollama server is reachable and the configured model is available.

    Returns:
        (server_reachable, model_available, status_message)
    """
    model_name = os.getenv("OLLAMA_MODEL", OLLAMA_MODEL)
    base_url = os.getenv("OLLAMA_BASE_URL", OLLAMA_BASE_URL).rstrip("/")
    url = f"{base_url}/api/tags"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in payload.get("models", [])]
        model_base = model_name.split(":")[0]
        model_found = any(m == model_name or m.startswith(f"{model_base}:") for m in models)
        if model_found:
            return True, True, f"Connected ({model_name})"
        return (
            True,
            False,
            f"Ollama running, but '{model_name}' not pulled. Run: ollama pull {model_name}",
        )
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return False, False, f"Ollama offline ({exc.__class__.__name__})"
