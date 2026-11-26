from hackathon_ai.rag.chunker import (
    chunk_documents
)

from hackathon_ai.rag.document_loader import (
    load_documents
)


documents = load_documents(
    "data/knowledge"
)


chunks = chunk_documents(
    documents,
    max_characters=300
)


for chunk in chunks:

    print("\nCHUNK:", chunk.chunk_id)
    print("SOURCE:", chunk.source)

    print()

    print(chunk.content)

    print("-" * 60)


print(
    "\nTotal documents:",
    len(documents)
)

print(
    "Total chunks:",
    len(chunks)
)