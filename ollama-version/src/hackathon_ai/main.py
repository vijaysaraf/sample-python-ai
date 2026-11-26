from hackathon_ai.exceptions import (
    AIProviderError,
    AIResponseError,
)
from hackathon_ai.providers import create_ai_provider
from hackathon_ai.services import TicketService


def main():

    provider = create_ai_provider()
    service = TicketService(provider)

    ticket_text = """
    I changed my password this morning.
    Now I cannot log in to the company portal,
    but Microsoft Teams still works.
    """

    try:
        result = service.analyze(ticket_text)

        print("\nTicket Analysis")
        print("----------------")
        print("Category:", result.category.value)
        print("Priority:", result.priority.value)
        print("Summary:", result.summary)
        print("Next action:", result.next_action)
        print("Confidence:", result.confidence)
        print("Human review:", result.requires_human_review)

    except AIProviderError as e:
        print(f"AI service unavailable: {e}")

    except AIResponseError as e:
        print(f"Invalid AI response: {e}")

    except ValueError as e:
        print(f"Invalid input: {e}")


if __name__ == "__main__":
    main()