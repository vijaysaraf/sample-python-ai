import os

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
model = os.getenv("OPENAI_MODEL")

if not api_key:
    raise ValueError("OPENAI_API_KEY is not configured")

if not base_url:
    raise ValueError("OPENAI_BASE_URL is not configured")

if not model:
    raise ValueError("OPENAI_MODEL is not configured")

client = OpenAI(api_key=api_key, base_url=base_url)
try:
    response = client.chat.completions.create(
        model=model,
        max_tokens=1000,
        temperature=0.1,
        timeout=60,
        messages=[
            {
                "role": "system",
                "content": """
    You are an IT support ticket assistant.

    Your responsibilities:
    - Understand the user's problem.
    - Identify the likely issue category.
    - Ask the user one diagnostic question before suggesting a solution.
    - Do not invent information.
    - If information is insufficient, say so.
    """,
            },
            {
                "role": "user",
                "content": """
    I changed my password this morning.
    Now I cannot log in to the company portal,
    but Microsoft Teams still works.
    """,
            },
        ],
    )
    print(response.metadata)
    print("************")
    print(response.choices[0].message.content)
    print("************")
    print("Prompt tokens:", response.usage.prompt_tokens)
    print("Completion tokens:", response.usage.completion_tokens)
    print("Total tokens:", response.usage.total_tokens)
except OpenAIError as e:
    print("Error:", e)

