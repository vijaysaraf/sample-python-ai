from openai import OpenAI, OpenAIError

from hackathon_ai.config import settings
from hackathon_ai.exceptions import AIProviderError

from .base import EmbeddingProvider


class OpenAIEmbeddingProvider(EmbeddingProvider):

    def __init__(self):

        self.client = OpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
            timeout=settings.AI_TIMEOUT_SECONDS
        )

        self.model = settings.OPENAI_EMBEDDING_MODEL


    def embed(
        self,
        text: str
    ) -> list[float]:

        if not text or not text.strip():
            raise ValueError(
                "Text cannot be empty"
            )

        try:

            response = self.client.embeddings.create(
                 model=self.model,
                input=text
            )

        except OpenAIError as e:

            raise AIProviderError(
                "Embedding request failed"
            ) from e


        return response.data[0].embedding

    def embed_many(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        if not texts:
            raise ValueError(
                "Texts cannot be empty"
            )

        response = self.client.embeddings.create(
            model=self.model,
            input=texts
        )

        return [
            item.embedding
            for item in response.data
        ]