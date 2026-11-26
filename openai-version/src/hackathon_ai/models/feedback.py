from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


class UserFeedback(BaseModel):

    question: str
    answer: str

    sources: list[str]
    retrieved_chunk_ids: list[str]

    rating: Literal[
        "positive",
        "negative"
    ]

    comment: str | None = None

    created_at: datetime = Field(
        default_factory=lambda:
            datetime.now(timezone.utc)
    )