from ollama import chat

response = chat(
    model="llama3.2",
    messages=[
        {
            "role": "user",
            "content": "Explain RAG in two sentences."
        }
    ]
)

print(response.message.content)