class AIProviderError(Exception):
    """Failure while communicating with the AI provider."""


class AIResponseError(Exception):
    """The AI provider returned an unusable response."""