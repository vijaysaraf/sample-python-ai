from ollama import Client
from pydantic import ValidationError

from hackathon_ai.config import settings
from hackathon_ai.exceptions import AIProviderError, AIResponseError
from hackathon_ai.models import TicketAnalysis
from hackathon_ai.prompts import build_ticket_system_prompt

from .base import AIProvider


class OllamaProvider(AIProvider):

    def __init__(self):
        self.client = Client(
            host=settings.OLLAMA_HOST
        )

        self.model = settings.OLLAMA_MODEL

    def analyze_ticket(
        self,
        ticket_text: str
    ) -> TicketAnalysis:

        system_prompt = build_ticket_system_prompt(
            include_schema=False
        )

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": ticket_text
            }
        ]

        try:
            response = self.client.chat(
                model=self.model,
                messages=messages,
                format=TicketAnalysis.model_json_schema(),
                options={
                    "temperature": settings.AI_TEMPERATURE
                }
            )

        except Exception as e:
            raise AIProviderError(
                "Ollama request failed"
            ) from e

        content = response.message.content

        if not content:
            raise AIResponseError(
                "AI provider returned an empty response"
            )

        try:
            return TicketAnalysis.model_validate_json(content)

        except ValidationError as e:
            raise AIResponseError(
                "AI provider returned invalid structured output"
            ) from e

    def chat(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:

        if not user_prompt or not user_prompt.strip():
            raise ValueError(
                "User prompt cannot be empty"
            )


        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]


        try:

            response = self.client.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature":
                        settings.AI_TEMPERATURE
                }
            )

        except Exception as e:

            raise AIProviderError(
                "Ollama request failed"
            ) from e


        content = response.message.content


        if not content:
            raise AIResponseError(
                "AI provider returned an empty response"
            )


        return content