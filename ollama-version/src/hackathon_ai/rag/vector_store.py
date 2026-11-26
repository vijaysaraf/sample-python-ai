import math
import json
from dataclasses import dataclass

from hackathon_ai.rag.chunker import Chunk


@dataclass
class VectorRecord:
    chunk: Chunk
    vector: list[float]


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class InMemoryVectorStore:
    def __init__(self):
        self.records: list[VectorRecord] = []

    def add(self, chunk: Chunk, vector: list[float]) -> None:

        self.records.append(VectorRecord(chunk=chunk, vector=vector))

    @staticmethod
    def _cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:

        if len(vector_a) != len(vector_b):
            raise ValueError("Vectors must have the same dimensions")

        dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

        magnitude_a = math.sqrt(sum(a * a for a in vector_a))

        magnitude_b = math.sqrt(sum(b * b for b in vector_b))

        if magnitude_a == 0 or magnitude_b == 0:
            raise ValueError("Cannot compare zero vectors")

        return dot_product / (magnitude_a * magnitude_b)

    def search(self, query_vector: list[float], top_k: int = 3) -> list[SearchResult]:

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        results: list[SearchResult] = []

        for record in self.records:
            score = self._cosine_similarity(query_vector, record.vector)

            results.append(SearchResult(chunk=record.chunk, score=score))

        results.sort(key=lambda result: result.score, reverse=True)

        return results[:top_k]

    def save(
            self,
            file_path: str
        ) -> None:
    
            data = []
    
            for record in self.records:
    
                data.append({
                    "chunk": {
                        "content": record.chunk.content,
                        "source": record.chunk.source,
                        "chunk_id": record.chunk.chunk_id,
                    },
                    "vector": record.vector,
                })
    
            with open(
                file_path,
                "w",
                encoding="utf-8"
            ) as file:
    
                json.dump(
                    data,
                    file
                )
                
    def load(
            self,
            file_path: str
        ) -> None:
    
            with open(
                file_path,
                "r",
                encoding="utf-8"
            ) as file:
    
                data = json.load(file)
    
    
            self.records = []
    
    
            for item in data:
    
                chunk = Chunk(
                    content=item["chunk"]["content"],
                    source=item["chunk"]["source"],
                    chunk_id=item["chunk"]["chunk_id"],
                )
    
    
                self.records.append(
                    VectorRecord(
                        chunk=chunk,
                        vector=item["vector"]
                    )
                )