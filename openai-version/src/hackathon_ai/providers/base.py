from abc import ABC, abstractmethod

from hackathon_ai.models import TicketAnalysis


class AIProvider(ABC):

    @abstractmethod
    def chat(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:
        pass


    @abstractmethod
    def analyze_ticket(
        self,
        ticket_text: str
    ) -> TicketAnalysis:
        pass