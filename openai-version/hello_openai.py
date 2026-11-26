import os

from dotenv import load_dotenv, find_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
model = os.getenv("OPENAI_MODEL")
base_url = os.getenv("OPENAI_BASE_URL")

client = OpenAI(base_url=base_url, api_key=api_key )

response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "system",
            "content": "You are Claude, an AI assistant."
        },
        {
            "role": "user",
            "content": "Hello, Claude!"
        }
    ]
)
print(response.choices[0].message.content)