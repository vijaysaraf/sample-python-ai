from contextlib import contextmanager
from time import perf_counter

import mlflow

from hackathon_ai.config import settings

from hackathon_ai.observability.privacy import (
    redact_mlflow_span
)


def configure_mlflow() -> None:

    mlflow.set_tracking_uri(
        settings.MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        settings.MLFLOW_EXPERIMENT_NAME
    )

    if settings.MLFLOW_TRACE_CONTENT:
        mlflow.tracing.configure(
            span_processors=[
                redact_mlflow_span
            ]
        )
        mlflow.openai.autolog()


@contextmanager
def track_rag_run(provider: str, chat_model: str, embedding_model: str, top_k: int):

    start_time = perf_counter()

    with mlflow.start_run():
        mlflow.log_params(
            {
                "provider": provider,
                "chat_model": chat_model,
                "embedding_model": embedding_model,
                "top_k": top_k,
                "temperature": settings.AI_TEMPERATURE,
            }
        )

        try:
            yield

        finally:
            latency = perf_counter() - start_time

            mlflow.log_metric("rag_latency_seconds", latency)


def log_rag_result(retrieved_chunk_count: int) -> None:

    mlflow.log_metric("retrieved_chunk_count", retrieved_chunk_count)
