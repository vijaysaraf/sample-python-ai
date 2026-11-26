import re
from typing import Any


EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

PHONE_PATTERN = re.compile(r"\b(?:\+?\d[\d\s\-]{7,}\d)\b")


def redact_text(text: str) -> str:
    text = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    text = PHONE_PATTERN.sub("[REDACTED_PHONE]", text)

    return text


def redact_value(value: Any) -> Any:

    if isinstance(value, str):
        return redact_text(value)

    if isinstance(value, dict):
        return {key: redact_value(item) for key, item in value.items()}

    if isinstance(value, list):
        return [redact_value(item) for item in value]

    return value


def redact_mlflow_span(span) -> None:

    if span.inputs:
        span.set_inputs(redact_value(span.inputs))

    if span.outputs:
        span.set_outputs(redact_value(span.outputs))
