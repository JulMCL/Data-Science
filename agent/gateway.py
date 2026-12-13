import os

# LLM access: these are changed from outside (environment), never in the code
LLM_PROVIDER = os.getenv("AGENT_LLM_PROVIDOER", "ollama")
LLM_MODEL = os.getenv("AGENT_LLM_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
LLM_TEMPERATURE = float(os.getenv("AGENT_TEMPERATURE", "0"))
LLM_SEED = int(os.getenv("AGENT_SEED", "2026"))
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

# Hard limits for one run
MAX_LLM_COUNTS = min(int(os.getenv("AGENT_MAX_LLM_CALLS", "12")), 12)
TIMEOUT_SECONDS = float(os.getenv("AGENT_TIMEOUT_SECONDS", "180"))