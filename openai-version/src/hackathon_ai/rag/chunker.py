from dataclasses import dataclass

from .document_loader import Document


@dataclass
class Chunk:
    content: str
    source: str
    chunk_id: str

def chunk_document(
    document: Document,
    max_characters: int = 500
) -> list[Chunk]:

    paragraphs = [
        paragraph.strip()
        for paragraph in document.content.split("\n\n")
        if paragraph.strip()
    ]

    chunks: list[Chunk] = []

    current_parts: list[str] = []
    current_length = 0


    for paragraph in paragraphs:

        paragraph_length = len(paragraph)

        projected_length = (
            current_length
            + paragraph_length
            + 2
        )

        if (
            current_parts
            and projected_length > max_characters
        ):

            content = "\n\n".join(current_parts)

            chunks.append(
                Chunk(
                    content=content,
                    source=document.source,
                    chunk_id=(
                        f"{document.source}-"
                        f"{len(chunks)}"
                    )
                )
            )

            current_parts = []
            current_length = 0


        current_parts.append(paragraph)

        current_length += (
            paragraph_length + 2
        )


    if current_parts:

        content = "\n\n".join(current_parts)

        chunks.append(
            Chunk(
                content=content,
                source=document.source,
                chunk_id=(
                    f"{document.source}-"
                    f"{len(chunks)}"
                )
            )
        )


    return chunks

def chunk_documents(
    documents: list[Document],
    max_characters: int = 500
) -> list[Chunk]:

    chunks: list[Chunk] = []

    for document in documents:

        chunks.extend(
            chunk_document(
                document,
                max_characters=max_characters
            )
        )

    return chunks