import json
import os
from enum import Enum

from dotenv import load_dotenv
from json_repair import repair_json
from ollama import Client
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

ollama_host = os.getenv(
    "OLLAMA_HOST",
    "http://localhost:11434"
)

model = os.getenv("OLLAMA_MODEL")


if not model:
    raise ValueError("OLLAMA_MODEL is not configured")


# --------------------------------------------------
# Client
# --------------------------------------------------

client = Client(
    host=ollama_host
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

Return only the structured ticket analysis.

The output must conform to this JSON schema:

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

    try:
        return TicketAnalysis.model_validate_json(content)

    except ValidationError:
        pass

    repaired = repair_json(content)

    if not repaired:
        raise ValueError("Unable to repair model response")

    return TicketAnalysis.model_validate_json(repaired)


# --------------------------------------------------
# Ollama Call
# --------------------------------------------------

try:

    response = client.chat(
        model=model,
        messages=messages,

        # Ollama gets the actual JSON schema.
        format=TicketAnalysis.model_json_schema(),

        options={
            "temperature": 0
        }
    )


    content = response.message.content

    ticket = parse_ticket(content)


    print("\nTicket Analysis")
    print("----------------")

    print("Category:", ticket.category.value)
    print("Priority:", ticket.priority.value)
    print("Summary:", ticket.summary)
    print("Next action:", ticket.next_action)
    print("Confidence:", ticket.confidence)
    print("Human review:", ticket.requires_human_review)


except ValidationError as e:
    print(f"Model returned invalid structured output: {e}")

except ValueError as e:
    print(f"Invalid model response: {e}")

except Exception as e:
    print(f"Ollama request failed: {e}")