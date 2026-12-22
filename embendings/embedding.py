
import os
import numpy as np
from google import genai
from google.genai import types

# 1. Connect to Gemini
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

# 2. Sample documents
documents = [
    "Python is a popular programming language.",
    "Machine learning helps computers learn from data.",
    "Artificial intelligence makes machines intelligent.",
    "Java is used for software development.",
    "Deep learning is a part of machine learning."
]

# 3. Generate document embeddings
response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=documents,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_DOCUMENT"
    )
)

vectors = [
    embedding.values
    for embedding in response.embeddings
]

print("Embeddings generated!")
print("Total documents:", len(vectors))
print("Vector dimensions:", len(vectors[0]))

# 4. Get user query
query = input("\nEnter your question: ")

# 5. Generate query embedding
query_response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=query,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_QUERY"
    )
)

query_vector = query_response.embeddings[0].values

# 6. Calculate similarity
scores = []

for i, vector in enumerate(vectors):

    similarity = np.dot(query_vector, vector) / (
        np.linalg.norm(query_vector) *
        np.linalg.norm(vector)
    )

    scores.append((similarity, documents[i]))

# 7. Find most relevant document
scores.sort(reverse=True)

print("\nMost Relevant Information:")

for score, document in scores[:3]:
    print("\nDocument:", document)
    print("Similarity:", round(float(score), 4))
