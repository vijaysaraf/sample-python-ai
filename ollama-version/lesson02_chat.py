import os

from dotenv import load_dotenv
from ollama import Client


load_dotenv()

ollama_host = os.getenv("OLLAMA_HOST")
model = os.getenv("OLLAMA_MODEL")


if not ollama_host:
    raise ValueError("OLLAMA_HOST is not configured")

if not model:
    raise ValueError("OLLAMA_MODEL is not configured")


client = Client(
    host=ollama_host
)


SYSTEM_PROMPT = """
You are an IT support ticket assistant.

Your responsibilities:
- Understand the user's problem.
- Identify the likely issue category.
- Suggest the next troubleshooting step.
- Do not invent information.
- If information is insufficient, say so.
"""


user_input = """
I changed my password this morning.
Now I cannot log in to the company portal,
but Microsoft Teams still works.
"""


messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    },
    {
        "role": "user",
        "content": user_input
    }
]


try:
    response = client.chat(
        model=model,
        messages=messages,
        options={
            "temperature": 0.1,
            "num_predict": 300
        }
    )

    answer = response.message.content

    print("\nAI response:")
    print(answer)

    print("\nComplete response:")
    print(response)

except Exception as e:
    print(f"AI request failed: {e}")