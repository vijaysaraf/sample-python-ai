from openai import OpenAI, OpenAIError
from pydantic import ValidationError

from hackathon_ai.config import settings
from hackathon_ai.exceptions import AIProviderError, AIResponseError
from hackathon_ai.models import TicketAnalysis
from hackathon_ai.prompts import build_ticket_system_prompt

from .base import AIProvider


class OpenAIProvider(AIProvider):

    def __init__(self):
        self.client = OpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
            timeout=settings.AI_TIMEOUT_SECONDS
        )

        self.model = settings.OPENAI_MODEL

    def analyze_ticket(
        self,
        ticket_text: str
    ) -> TicketAnalysis:

        system_prompt = build_ticket_system_prompt(
            include_schema=True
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
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=settings.AI_TEMPERATURE
            )

        except OpenAIError as e:
            raise AIProviderError(
                "Rai/OpenAI request failed"
            ) from e

        content = response.choices[0].message.content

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

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=settings.AI_TEMPERATURE
            )

        except OpenAIError as e:

            raise AIProviderError(
                "Rai/OpenAI request failed"
            ) from e


        content = response.choices[0].message.content


        if not content:
            raise AIResponseError(
                "AI provider returned an empty response"
            )


        return content