import json

from hackathon_ai.models import TicketAnalysis


BASE_TICKET_SYSTEM_PROMPT = """
You are an IT support ticket analysis system.

Analyze the supplied support ticket.

Do not invent information that is not present in the ticket.

If the available information is insufficient or uncertain,
reduce the confidence score and set requires_human_review
to true when appropriate.
""".strip()


def build_ticket_system_prompt(
    include_schema: bool = False
) -> str:

    if not include_schema:
        return BASE_TICKET_SYSTEM_PROMPT

    schema = TicketAnalysis.model_json_schema()

    return f"""
{BASE_TICKET_SYSTEM_PROMPT}

Return ONLY valid JSON.
Do not include Markdown or explanatory text.

The JSON must conform to this schema:

{json.dumps(schema)}
""".strip()