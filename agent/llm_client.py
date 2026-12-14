from agent import settings
from agent.errors import ModelAccessError

# Talks to an Ollama server, the model and options come from the environment
class OllamaClient:
    provider = "ollama"

    def __init__(self, model=None, host=None, temperature=None, seed=None):
        self.model = model or settings.LLM_MODEL
        self.host = host or settings.OLLAMA_HOST
        self.options = {
            "temperature": settings.LLM_TEMPERATURE if temperature is None else temperature,
            "seed": settings.LLM_SEED if seed is None else seed,
        }

    # What the client will make use of
    def describe(self):
        return {"provider": self.provider, "model": self.model,
                "host": self.host, "options": self.options}

    # Send one request and return the reply text
    def chat(self, messages, timeout, json_schema=None):
        try:
            import ollama
            client = ollama.Client(host=self.host, timeout=timeout, trust_env=False)
            reply = client.chat(model=self.model, messages=messages,
                                format=json_schema or "json", options=self.options)
            return reply["message"]["content"]
        except Exception as exc:
            raise ModelAccessError(
                f"Could not get a reply from Ollama model {self.model!r} at {self.host}"
                f"Is the server running and the model pulled? ({exc})") from exc