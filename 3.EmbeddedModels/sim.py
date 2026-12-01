 
print("Python file is running!")
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

# Initialize embedding model
embedding = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    output_dimensionality=300
)

# Different documents
documents = [
    "Python is a popular programming language used in AI and machine learning.",
    "FastAPI is a Python framework used to build REST APIs.",
    "SQL is used to store, retrieve, and manage data in relational databases.",
    "Football is a popular sport played between two teams of eleven players.",
    "The Transformer architecture is widely used in modern large language models."
]

# User query
query = "Which Python framework is used to build APIs?"

# Generate document embeddings
doc_embeddings = embedding.embed_documents(documents)

# Generate query embedding
query_embedding = embedding.embed_query(query)

# Calculate cosine similarity
scores = cosine_similarity(
    [query_embedding],
    doc_embeddings
)[0]

# Find document with highest similarity
index, score = sorted(
    enumerate(scores),
    key=lambda x: x[1]
)[-1]

# Display result
print("User Query:", query)
print("\nMost Relevant Document:", documents[index])
print("\nSimilarity Score:", score)
