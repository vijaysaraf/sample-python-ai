from pathlib import Path

from hackathon_ai.embeddings import (
    OpenAIEmbeddingProvider
)

from hackathon_ai.rag import (
    DocumentIndexer,
    InMemoryVectorStore,
    chunk_documents,
    load_documents,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

KNOWLEDGE_DIRECTORY = str(PROJECT_ROOT / "data" / "knowledge")

INDEX_FILE = str(PROJECT_ROOT / "data" / "index" / "vector_index.json")


documents = load_documents(
    KNOWLEDGE_DIRECTORY
)


chunks = chunk_documents(
    documents,
    max_characters=300
)


embedding_provider = (
    OpenAIEmbeddingProvider()
)


vector_store = (
    InMemoryVectorStore()
)


indexer = DocumentIndexer(
    embedding_provider=embedding_provider,
    vector_store=vector_store
)


print(
    f"Indexing {len(chunks)} chunks..."
)


indexer.index(chunks)


Path(INDEX_FILE).parent.mkdir(
    parents=True,
    exist_ok=True
)


vector_store.save(
    INDEX_FILE
)


print(
    f"Index saved to {INDEX_FILE}"
)