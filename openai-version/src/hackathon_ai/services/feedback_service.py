import json
from pathlib import Path

from hackathon_ai.models import UserFeedback


class FeedbackService:

    def __init__(
        self,
        feedback_file: str
        = "data/feedback/feedback.jsonl"
    ):
        self.feedback_file = Path(
            feedback_file
        )


    def save(
        self,
        feedback: UserFeedback
    ) -> None:

        self.feedback_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with self.feedback_file.open(
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                feedback.model_dump_json()
            )

            file.write("\n")