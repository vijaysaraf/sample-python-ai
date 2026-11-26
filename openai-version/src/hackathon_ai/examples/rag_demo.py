from pathlib import Path

from hackathon_ai.embeddings import (
    OpenAIEmbeddingProvider
)

from hackathon_ai.providers import (
    create_ai_provider
)

from hackathon_ai.rag import (
    DocumentIndexer,
    InMemoryVectorStore,
    Retriever,
    chunk_documents,
    load_documents,
)

from hackathon_ai.services import (
    RAGService
)


# ------------------------------------
# Providers
# ------------------------------------

ai_provider = create_ai_provider()

embedding_provider = (
    OpenAIEmbeddingProvider()
)


# ------------------------------------
# Knowledge ingestion
# ------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

documents = load_documents(
    str(PROJECT_ROOT / "data" / "knowledge")
)

chunks = chunk_documents(
    documents,
    max_characters=300
)


vector_store = InMemoryVectorStore()


indexer = DocumentIndexer(
    embedding_provider=embedding_provider,
    vector_store=vector_store
)

indexer.index(chunks)


# ------------------------------------
# Retriever
# ------------------------------------

retriever = Retriever(
    embedding_provider=embedding_provider,
    vector_store=vector_store
)


# ------------------------------------
# RAG service
# ------------------------------------

rag_service = RAGService(
    ai_provider=ai_provider,
    retriever=retriever
)


# ------------------------------------
# Question
# ------------------------------------

question = """
I changed my password this morning
and cannot access the corporate portal,
but Teams still works.

What should I do?
"""


result = rag_service.ask(
    question,
    top_k=3
)


# ------------------------------------
# Output
# ------------------------------------

print("\nANSWER")
print("------")

print(result.answer)


print("\nSOURCES")
print("-------")

for source in result.sources:
    print("-", source)