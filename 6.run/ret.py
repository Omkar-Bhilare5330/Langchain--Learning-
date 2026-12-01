
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma

# 1. Load API key
load_dotenv()

print("Initializing embedding model...", flush=True)

# 2. Initialize Gemini embedding model
embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# 3. Create sample documents
documents = [
    Document(
        page_content="Python is a programming language.",
        metadata={"topic": "Python"}
    ),
    Document(
        page_content="FastAPI is used to build APIs.",
        metadata={"topic": "FastAPI"}
    ),
    Document(
        page_content="Machine learning learns patterns from data.",
        metadata={"topic": "ML"}
    )
]

print("Documents created!", flush=True)

# 4. Create Chroma vector store
print("Creating vector store...", flush=True)

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    collection_name="basic_collection"
)

print("Vector store created successfully!", flush=True)

# 5. Perform similarity search
print("Performing similarity search...", flush=True)

results = vector_store.similarity_search(
    "Which framework is used to build APIs?",
    k=2
)

# 6. Display results
print("\nRetrieved Documents:")

for i, doc in enumerate(results, start=1):
    print(f"\nDocument {i}:")
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)

print("\nTest completed!")
