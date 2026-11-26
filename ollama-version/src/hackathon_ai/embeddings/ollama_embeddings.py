from ollama import Client

from hackathon_ai.config import settings
from hackathon_ai.exceptions import AIProviderError

from .base import EmbeddingProvider


class OllamaEmbeddingProvider(EmbeddingProvider):

    def __init__(self):

        self.client = Client(
            host=settings.OLLAMA_HOST
        )

        self.model = settings.OLLAMA_EMBEDDING_MODEL


    def embed(
        self,
        text: str
    ) -> list[float]:
        if not text or not text.strip():
            raise ValueError(
                "Text cannot be empty"
            )

        try:

            response = self.client.embed(
                model=self.model,
                input=text
            )

        except Exception as e:

            raise AIProviderError(
                "Ollama embedding request failed"
            ) from e


        return response.embeddings[0]

    def embed_many(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        if not texts:
            raise ValueError(
                "Texts cannot be empty"
            )

        try:

            response = self.client.embed(
                model=self.model,
                input=texts
            )

        except Exception as e:

            raise AIProviderError(
                "Ollama embedding request failed"
            ) from e

        return [
            item.embedding
            for item in response.data
        ]