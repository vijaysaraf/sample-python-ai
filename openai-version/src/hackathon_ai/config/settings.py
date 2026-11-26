import os

from dotenv import load_dotenv


load_dotenv()


# --------------------------------------------------
# Provider
# --------------------------------------------------

AI_PROVIDER = os.getenv("AI_PROVIDER", "openai").lower()


SUPPORTED_PROVIDERS = {
    "openai",
    "ollama",
}


if AI_PROVIDER not in SUPPORTED_PROVIDERS:
    raise ValueError(
        f"Unsupported AI_PROVIDER: {AI_PROVIDER}. "
        f"Expected one of: {SUPPORTED_PROVIDERS}"
    )


# --------------------------------------------------
# OpenAI / Rai
# --------------------------------------------------

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL")

# --------------------------------------------------
# Shared settings
# --------------------------------------------------

AI_TEMPERATURE = float(os.getenv("AI_TEMPERATURE", "0.0"))

AI_TIMEOUT_SECONDS = float(os.getenv("AI_TIMEOUT_SECONDS", "60"))

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "hackathon-rag")

MLFLOW_TRACE_CONTENT = (
    os.getenv(
        "MLFLOW_TRACE_CONTENT",
        "false"
    ).lower()
    == "true"
)

# --------------------------------------------------
# Provider-specific validation
# --------------------------------------------------

if AI_PROVIDER == "openai":
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is required when AI_PROVIDER=openai")

    if not OPENAI_BASE_URL:
        raise ValueError("OPENAI_BASE_URL is required when AI_PROVIDER=openai")

    if not OPENAI_MODEL:
        raise ValueError("OPENAI_MODEL is required when AI_PROVIDER=openai")
    if not OPENAI_EMBEDDING_MODEL:
        raise ValueError("OPENAI_EMBEDDING_MODEL is not configured")
