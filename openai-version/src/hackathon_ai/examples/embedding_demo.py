from hackathon_ai.embeddings import (
    OpenAIEmbeddingProvider
)


embedding_provider = OpenAIEmbeddingProvider()


text = """
I changed my password and now
I cannot access the company portal.
"""


vector = embedding_provider.embed(text)


print("Vector dimensions:", len(vector))

print("First 10 values:")

print(vector[:10])