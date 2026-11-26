from hackathon_ai.models import TicketAnalysis
from hackathon_ai.providers import AIProvider
from hackathon_ai.services import TicketService


class FakeAIProvider(AIProvider):

    def analyze_ticket(
        self,
        ticket_text: str
    ) -> TicketAnalysis:

        return TicketAnalysis(
            category="AUTHENTICATION",
            priority="HIGH",
            summary="Login problem",
            next_action="Check account status",
            confidence=0.95,
            requires_human_review=False
        )


def test_analyze_ticket():

    provider = FakeAIProvider()

    service = TicketService(
        ai_provider=provider
    )

    result = service.analyze(
        "I cannot login"
    )

    assert result.category.value == "AUTHENTICATION"
    assert result.priority.value == "HIGH"
    assert result.confidence == 0.95