import os

from dotenv import load_dotenv


load_dotenv()


AI_PROVIDER = os.getenv("AI_PROVIDER", "ollama")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "embeddinggemma")

AI_TEMPERATURE = float(os.getenv("AI_TEMPERATURE", "0.0"))

AI_TIMEOUT_SECONDS = float(os.getenv("AI_TIMEOUT_SECONDS", "60"))

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")


MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "hackathon-rag")


if AI_PROVIDER != "ollama":
    raise ValueError("This project requires AI_PROVIDER=ollama")

if not OLLAMA_HOST:
    raise ValueError("OLLAMA_HOST is not configured")

if not OLLAMA_MODEL:
    raise ValueError("OLLAMA_MODEL is not configured")

if not OLLAMA_EMBEDDING_MODEL:
    raise ValueError("OLLAMA_EMBEDDING_MODEL is not configured")
