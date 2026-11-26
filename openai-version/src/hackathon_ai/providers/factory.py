from .base import AIProvider
from .openai_client import OpenAIProvider


def create_ai_provider() -> AIProvider:
    return OpenAIProvider()
