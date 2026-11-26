from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):

    @abstractmethod
    def embed(
        self,
        text: str
    ) -> list[float]:
        pass

    @abstractmethod
    def embed_many(
        self,
        texts: list[str]
    ) -> list[list[float]]:
        pass