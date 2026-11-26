import mlflow

from hackathon_ai.observability import (
    configure_mlflow,
)


configure_mlflow()


with mlflow.start_run():

    mlflow.log_param(
        "provider",
        "openai"
    )

    mlflow.log_param(
        "embedding_model",
        "amazon.titan-embed-text-v2:0"
    )

    mlflow.log_param(
        "top_k",
        3
    )

    mlflow.log_metric(
        "test_metric",
        0.95
    )


print("MLflow run completed.")