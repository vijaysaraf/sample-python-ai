from hackathon_ai.models import TicketAnalysis
from hackathon_ai.providers import AIProvider


class TicketService:
    def __init__(self, ai_provider: AIProvider):
        self.ai_provider = ai_provider

    def analyze(self, ticket_text: str) -> TicketAnalysis:

        if not ticket_text or not ticket_text.strip():
            raise ValueError("Ticket text cannot be empty")

        return self.ai_provider.analyze_ticket(ticket_text)
