import os
import re

ANTHROPIC_MODEL = "claude-opus-4-8"
OPENROUTER_MODEL = "openrouter/free"

#: Models that answer HTTP 400 to thinking={"type": "disabled"}; effort is their only control.
_ALWAYS_THINKING_ANTHROPIC = re.compile(
    r"^claude-(?:(?:opus|sonnet)-5-5|(?:fable|mythos)-5(?:-[0-9])?)"
    r"(?:-(?:latest|preview|\d{8}))?$"
)

#: pedrolucas/smollm3:3b-q4_k_m — best es/en/pt quality that still streams fast
#: enough for voice on a CPU-only host; override via THERAPY_LLM_MODEL.
OLLAMA_MODEL = "pedrolucas/smollm3:3b-q4_k_m"
#: In Docker, Ollama runs on the host: host.docker.internal.
OLLAMA_BASE_URL = "http://localhost:11434/v1"


def ollama_direct_base_url() -> str:
    return (
        os.environ.get("THERAPY_OLLAMA_REMOTE_BASE_URL", "").strip()
        or os.environ.get("OLLAMA_BASE_URL")
        or OLLAMA_BASE_URL
    )


def anthropic_thinking_always_on(model: str) -> bool:
    return _ALWAYS_THINKING_ANTHROPIC.fullmatch(model) is not None
