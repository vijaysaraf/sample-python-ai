import json
import os
from enum import Enum

from dotenv import load_dotenv
from json_repair import repair_json
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field, ValidationError


# --------------------------------------------------
# Models
# --------------------------------------------------

class Category(str, Enum):
    AUTHENTICATION = "AUTHENTICATION"
    NETWORK = "NETWORK"
    SOFTWARE = "SOFTWARE"
    HARDWARE = "HARDWARE"
    OTHER = "OTHER"


class Priority(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TicketAnalysis(BaseModel):
    category: Category
    priority: Priority
    summary: str
    next_action: str
    confidence: float = Field(ge=0.0, le=1.0)
    requires_human_review: bool


# --------------------------------------------------
# Configuration
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
model = os.getenv("OPENAI_MODEL")


if not api_key:
    raise ValueError("OPENAI_API_KEY is not configured")

if not base_url:
    raise ValueError("OPENAI_BASE_URL is not configured")

if not model:
    raise ValueError("OPENAI_MODEL is not configured")


# --------------------------------------------------
# Client
# --------------------------------------------------

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=60.0
)


# --------------------------------------------------
# Prompt
# --------------------------------------------------

schema = TicketAnalysis.model_json_schema()


SYSTEM_PROMPT = f"""
You are an IT support ticket analysis system.

Analyze the supplied support ticket.

Do not invent information that is not present in the ticket.

If the available information is insufficient or uncertain,
reduce the confidence score and set requires_human_review
to true when appropriate.

Return ONLY valid JSON.
Do not include Markdown or explanatory text.

The JSON must conform to this schema:

{json.dumps(schema)}
"""


user_input = """
I changed my password this morning.

Now I cannot log in to the company portal,
but Microsoft Teams still works.
"""


messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    },
    {
        "role": "user",
        "content": user_input
    }
]


# --------------------------------------------------
# Response Parser
# --------------------------------------------------

def parse_ticket(content: str) -> TicketAnalysis:

    if not content:
        raise ValueError("Model returned an empty response")

    # First: strict validation
    try:
        return TicketAnalysis.model_validate_json(content)

    except ValidationError:
        pass

    # Second: attempt syntax repair
    repaired = repair_json(content)

    if not repaired:
        raise ValueError("Unable to repair model response")

    # Final authority remains Pydantic
    return TicketAnalysis.model_validate_json(repaired)


# --------------------------------------------------
# Model Call
# --------------------------------------------------

try:

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0
    )

    content = response.choices[0].message.content

    ticket = parse_ticket(content)


    print("\nTicket Analysis")
    print("----------------")

    print("Category:", ticket.category.value)
    print("Priority:", ticket.priority.value)
    print("Summary:", ticket.summary)
    print("Next action:", ticket.next_action)
    print("Confidence:", ticket.confidence)
    print("Human review:", ticket.requires_human_review)


except OpenAIError as e:
    print(f"AI request failed: {e}")

except ValidationError as e:
    print(f"Model returned invalid structured output: {e}")

except ValueError as e:
    print(f"Invalid model response: {e}")