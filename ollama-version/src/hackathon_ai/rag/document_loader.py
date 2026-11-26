from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    content: str
    source: str

def load_documents(
    directory: str
) -> list[Document]:

    path = Path(directory)

    if not path.exists():
        raise ValueError(
            f"Knowledge directory does not exist: {directory}"
        )

    documents: list[Document] = []

    for file_path in path.glob("*.txt"):

        content = file_path.read_text(
            encoding="utf-8"
        ).strip()

        if not content:
            continue

        documents.append(
            Document(
                content=content,
                source=file_path.name
            )
        )

    return documents