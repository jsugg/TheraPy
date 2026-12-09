ANTHROPIC_MODEL = "claude-opus-4-8"
OPENROUTER_MODEL = "openrouter/free"

#: pedrolucas/smollm3:3b-q4_k_m — best es/en/pt quality that still streams fast
#: enough for voice on a CPU-only host; override via THERAPY_LLM_MODEL.
OLLAMA_MODEL = "pedrolucas/smollm3:3b-q4_k_m"
#: In Docker, Ollama runs on the host: host.docker.internal.
OLLAMA_BASE_URL = "http://localhost:11434/v1"
