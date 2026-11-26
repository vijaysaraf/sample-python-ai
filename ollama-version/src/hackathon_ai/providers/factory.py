from .base import AIProvider
from .ollama_client import OllamaProvider


def create_ai_provider() -> AIProvider:
    return OllamaProvider()
