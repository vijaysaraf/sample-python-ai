RAG_SYSTEM_PROMPT = """
You are a knowledge assistant.

Answer the user's question using only the supplied context.

Rules:
- Do not use knowledge that is not present in the context.
- Do not invent facts.
- If the context does not contain enough information to answer
  the question, clearly say that the available knowledge does
  not contain enough information.
- Keep the answer concise and practical.
""".strip()


def build_rag_user_prompt(
    question: str,
    contexts: list[tuple[str, str]]
) -> str:

    context_sections = []

    for source, content in contexts:
        context_sections.append(
            f"""
[SOURCE: {source}]
{content}
""".strip()
        )

    context_text = "\n\n".join(context_sections)

    return f"""
CONTEXT:

{context_text}


QUESTION:

{question}
""".strip()