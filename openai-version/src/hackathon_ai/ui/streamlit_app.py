import streamlit as st

from hackathon_ai.embeddings import (
    OpenAIEmbeddingProvider,
)
from hackathon_ai.models import UserFeedback
from hackathon_ai.providers import create_ai_provider
from hackathon_ai.rag import (
    InMemoryVectorStore,
    Retriever,
)
from hackathon_ai.services import (
    FeedbackService,
    RAGService,
)

from hackathon_ai.config import settings
from hackathon_ai.observability import (
    configure_mlflow,
    log_rag_result,
    track_rag_run,
)


configure_mlflow()


@st.cache_resource
def create_rag_service() -> RAGService:

    embedding_provider = OpenAIEmbeddingProvider()

    vector_store = InMemoryVectorStore()

    vector_store.load("data/index/vector_index.json")

    retriever = Retriever(
        embedding_provider=embedding_provider, vector_store=vector_store
    )

    ai_provider = create_ai_provider()

    return RAGService(ai_provider=ai_provider, retriever=retriever)


@st.cache_resource
def create_feedback_service() -> FeedbackService:

    return FeedbackService()


def save_feedback(rating: str, comment: str | None) -> None:

    question = st.session_state.last_question

    result = st.session_state.last_result

    if not question or result is None:
        return

    feedback = UserFeedback(
        question=question,
        answer=result.answer,
        sources=result.sources,
        retrieved_chunk_ids=(result.retrieved_chunk_ids),
        rating=rating,
        comment=(comment.strip() if comment and comment.strip() else None),
    )

    feedback_service = create_feedback_service()

    feedback_service.save(feedback)

    st.session_state.feedback_saved = True


st.set_page_config(
    page_title="AI Knowledge Assistant", page_icon="🤖", layout="centered"
)


st.title("AI Knowledge Assistant")

st.caption("Ask questions using the indexed knowledge base.")


if "last_question" not in st.session_state:
    st.session_state.last_question = None

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "feedback_saved" not in st.session_state:
    st.session_state.feedback_saved = False


with st.form("question_form", clear_on_submit=False):
    question = st.text_area(
        "Ask a question",
        placeholder=(
            "For example: I changed my password and cannot access the corporate portal."
        ),
    )

    submitted = st.form_submit_button("Ask")


if submitted:
    if not question.strip():
        st.warning("Please enter a question.")

    else:
        rag_service = create_rag_service()

        with st.spinner("Searching the knowledge base..."):
            try:
                top_k = 3

                with track_rag_run(
                    provider=settings.AI_PROVIDER,
                    chat_model=settings.OPENAI_MODEL,
                    embedding_model=(settings.OPENAI_EMBEDDING_MODEL),
                    top_k=top_k,
                ):
                    result = rag_service.ask(question=question, top_k=top_k)

                    log_rag_result(
                        retrieved_chunk_count=len(result.retrieved_chunk_ids)
                    )

                st.session_state.last_question = question

                st.session_state.last_result = result

                st.session_state.feedback_saved = False

            except Exception as e:
                st.error(f"Unable to answer the question: {e}")


result = st.session_state.last_result


if result is not None:
    st.subheader("Answer")

    st.write(result.answer)

    st.subheader("Sources")

    for source in result.sources:
        st.write(f"• {source}")

    st.divider()

    st.subheader("Was this answer useful?")

    feedback_comment = st.text_area(
        "Optional feedback",
        key="feedback_comment",
        placeholder=("Tell us what was missing or incorrect."),
    )

    positive_column, negative_column = st.columns(2)

    with positive_column:
        if st.button("👍 Yes", disabled=(st.session_state.feedback_saved)):
            save_feedback(rating="positive", comment=feedback_comment)

    with negative_column:
        if st.button("👎 No", disabled=(st.session_state.feedback_saved)):
            save_feedback(rating="negative", comment=feedback_comment)

    if st.session_state.feedback_saved:
        st.success("Feedback recorded. Thank you.")
