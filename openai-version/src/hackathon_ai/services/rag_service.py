from hackathon_ai.models import RAGAnswer
from hackathon_ai.prompts import (
    RAG_SYSTEM_PROMPT,
    build_rag_user_prompt,
)
from hackathon_ai.providers import AIProvider
from hackathon_ai.rag.retriever import Retriever


class RAGService:

    def __init__(
        self,
        ai_provider: AIProvider,
        retriever: Retriever
    ):
        self.ai_provider = ai_provider
        self.retriever = retriever


    def ask(
        self,
        question: str,
        top_k: int = 3
    ) -> RAGAnswer:

        if not question or not question.strip():
            raise ValueError(
                "Question cannot be empty"
            )


        results = self.retriever.retrieve(
            query=question,
            top_k=top_k
        )


        contexts = [
            (
                result.chunk.source,
                result.chunk.content
            )
            for result in results
        ]


        user_prompt = build_rag_user_prompt(
            question=question,
            contexts=contexts
        )


        answer = self.ai_provider.chat(
            system_prompt=RAG_SYSTEM_PROMPT,
            user_prompt=user_prompt
        )


        sources = list(
            dict.fromkeys(
                result.chunk.source
                for result in results
            )
        )


        chunk_ids = [
            result.chunk.chunk_id
            for result in results
        ]

        return RAGAnswer(
            answer=answer,
            sources=sources,
            retrieved_chunk_ids=chunk_ids
        )