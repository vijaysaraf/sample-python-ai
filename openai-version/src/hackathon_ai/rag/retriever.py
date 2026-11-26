from hackathon_ai.embeddings import EmbeddingProvider
from hackathon_ai.rag.vector_store import (
    InMemoryVectorStore,
    SearchResult,
)


class Retriever:
    def __init__(
        self, embedding_provider: EmbeddingProvider, vector_store: InMemoryVectorStore
    ):
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 3) -> list[SearchResult]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        query_vector = self.embedding_provider.embed(query)

        return self.vector_store.search(query_vector=query_vector, top_k=top_k)
