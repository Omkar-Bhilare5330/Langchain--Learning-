
import os
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore


# 1. Load API keys
load_dotenv()

print("Initializing Gemini...")

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# 2. Create documents
documents = [
    Document(
        page_content="Python is a high-level programming language.",
        metadata={"topic": "Python"}
    ),
    Document(
        page_content="FastAPI is a Python framework used to build APIs.",
        metadata={"topic": "FastAPI"}
    ),
    Document(
        page_content="LangChain is a framework for developing applications powered by LLMs.",
        metadata={"topic": "LangChain"}
    ),
    Document(
        page_content="Qdrant is a vector database used to store and search embeddings.",
        metadata={"topic": "Qdrant"}
    ),
    Document(
        page_content="RAG combines retrieval with generation to provide context to an LLM.",
        metadata={"topic": "RAG"}
    )
]


# 3. Create Qdrant vector store
print("Creating Qdrant vector store...")

vector_store = QdrantVectorStore.from_documents(
    documents=documents,
    embedding=embedding_model,
    location=":memory:",
    collection_name="rag_collection"
)

print("Documents successfully stored in Qdrant!")


# 4. Similarity search
query = "What is used to build APIs in Python?"

print("\nSearching for relevant documents...")

results = vector_store.similarity_search(
    query=query,
    k=2
)


# 5. Display results
print("\nRetrieved Documents:")

for i, doc in enumerate(results, start=1):
    print(f"\nResult {i}:")
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)
