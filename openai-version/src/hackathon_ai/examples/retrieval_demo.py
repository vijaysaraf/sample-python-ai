from pathlib import Path

from hackathon_ai.embeddings import OpenAIEmbeddingProvider

from hackathon_ai.rag.chunker import chunk_documents

from hackathon_ai.rag.document_loader import load_documents

from hackathon_ai.rag.indexer import DocumentIndexer

from hackathon_ai.rag.retriever import Retriever

from hackathon_ai.rag.vector_store import InMemoryVectorStore


# -------------------------------------
# Load knowledge
# -------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

documents = load_documents(str(PROJECT_ROOT / "data" / "knowledge"))

chunks = chunk_documents(documents, max_characters=300)


# -------------------------------------
# Embedding provider
# -------------------------------------

embedding_provider = OpenAIEmbeddingProvider()


# -------------------------------------
# Vector store
# -------------------------------------

vector_store = InMemoryVectorStore()


# -------------------------------------
# Index documents
# -------------------------------------

indexer = DocumentIndexer(
    embedding_provider=embedding_provider, vector_store=vector_store
)

indexer.index(chunks)


# -------------------------------------
# Retriever
# -------------------------------------

retriever = Retriever(embedding_provider=embedding_provider, vector_store=vector_store)


# -------------------------------------
# Query
# -------------------------------------

question = """
I changed my password and now
I cannot access the company portal.
What should I do?
"""


results = retriever.retrieve(question, top_k=3)


# -------------------------------------
# Results
# -------------------------------------

for position, result in enumerate(results, start=1):
    print(f"\nRESULT {position}")

    print("Score:", round(result.score, 4))

    print("Source:", result.chunk.source)

    print("Chunk:", result.chunk.chunk_id)

    print()

    print(result.chunk.content)

    print("-" * 60)
