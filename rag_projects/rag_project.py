
from google import genai
import os
import math

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

# Our knowledge base
documents = [
    "Python is a high-level programming language.",
    "Machine Learning allows computers to learn from data.",
    "Deep Learning uses neural networks with multiple layers.",
    "Generative AI creates new content like text and images.",
    "RAG retrieves relevant information before generating answers."
]

# Generate document embeddings
doc_vectors = []

for doc in documents:
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=doc
    )
    doc_vectors.append(result.embeddings[0].values)


# Calculate cosine similarity
def similarity(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x*x for x in a))
    mag_b = math.sqrt(sum(x*x for x in b))
    return dot / (mag_a * mag_b)


# Ask a question
question = input("Ask a question: ")

# Convert question into embedding
result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=question
)

query_vector = result.embeddings[0].values

# Find the most relevant document
scores = []

for i in range(len(documents)):
    score = similarity(query_vector, doc_vectors[i])
    scores.append((score, documents[i]))

scores.sort(reverse=True)

context = scores[0][1]

print("\nRetrieved Information:")
print(context)

# Generate answer using retrieved information
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=f"""
    Answer the question using only the information below.

    Context: {context}

    Question: {question}

    If the answer is not in the context,
    say that the information is not available.
    """
)

print("\nAI Answer:")
print(response.text)
