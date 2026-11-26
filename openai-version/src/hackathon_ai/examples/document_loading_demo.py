from pathlib import Path

from hackathon_ai.rag.document_loader import (
    load_documents
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

documents = load_documents(
    str(PROJECT_ROOT / "data" / "knowledge")
)


for document in documents:

    print("\nSOURCE:")
    print(document.source)

    print("\nCONTENT:")
    print(document.content)

    print("-" * 50)