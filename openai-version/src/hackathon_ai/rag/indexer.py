from hackathon_ai.embeddings import EmbeddingProvider
from hackathon_ai.rag.chunker import Chunk
from hackathon_ai.rag.vector_store import InMemoryVectorStore


class DocumentIndexer:
    def __init__(
        self, embedding_provider: EmbeddingProvider, vector_store: InMemoryVectorStore
    ):
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

    def index(self, chunks: list[Chunk]) -> None:

        if not chunks:
            return

        texts = [chunk.content for chunk in chunks]

        vectors = self.embedding_provider.embed_many(texts)

        if len(vectors) != len(chunks):
            raise ValueError("Embedding count does not match chunk count")

        for chunk, vector in zip(chunks, vectors):
            self.vector_store.add(chunk=chunk, vector=vector)
