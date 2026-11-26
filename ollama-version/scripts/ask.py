from hackathon_ai.embeddings import (
    OllamaEmbeddingProvider
)

from hackathon_ai.providers import (
    create_ai_provider
)

from hackathon_ai.rag import (
    InMemoryVectorStore,
    Retriever,
)

from hackathon_ai.services import (
    RAGService
)


INDEX_FILE = "data/index/vector_index.json"


embedding_provider = (
    OllamaEmbeddingProvider()
)


vector_store = (
    InMemoryVectorStore()
)


vector_store.load(
    INDEX_FILE
)


retriever = Retriever(
    embedding_provider=embedding_provider,
    vector_store=vector_store
)


ai_provider = create_ai_provider()


rag_service = RAGService(
    ai_provider=ai_provider,
    retriever=retriever
)


question = """
I changed my password this morning
and cannot access the corporate portal.

What should I do?
"""


result = rag_service.ask(
    question,
    top_k=3
)


print("\nANSWER")
print("------")

print(result.answer)


print("\nSOURCES")
print("-------")

for source in result.sources:
    print("-", source)