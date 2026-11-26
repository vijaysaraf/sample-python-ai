from pydantic import BaseModel


class RAGAnswer(BaseModel):
    answer: str
    sources: list[str]
    retrieved_chunk_ids: list[str]


