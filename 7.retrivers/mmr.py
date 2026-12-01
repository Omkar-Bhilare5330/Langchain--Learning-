from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR.parent / ".env")


# --------------------------------------------------
# 2. Load PDF
# --------------------------------------------------

PDF_PATH = BASE_DIR / "retriever_practice_knowledge_base.pdf"

loader = PyPDFLoader(str(PDF_PATH))

documents = loader.load()

print(f"Total pages: {len(documents)}")


# --------------------------------------------------
# 3. Split documents into chunks
# --------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

print(f"Total chunks: {len(chunks)}")


# --------------------------------------------------
# 4. Initialize embedding model
# --------------------------------------------------

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# --------------------------------------------------
# 5. Store embeddings in Qdrant
# --------------------------------------------------

vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    location=":memory:",
    collection_name="mmr_collection"
)


# --------------------------------------------------
# 6. Create MMR Retriever
# --------------------------------------------------

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)


# --------------------------------------------------
# 7. Query
# --------------------------------------------------

query = "How does a database index improve query performance?"

results = retriever.invoke(query)


# --------------------------------------------------
# 8. Display Results
# --------------------------------------------------

print("\n" + "=" * 60)
print("QUERY:", query)
print("=" * 60)


for i, document in enumerate(results, start=1):

    print(f"\n--- Result {i} ---")

    print(document.page_content)

    print("\nMetadata:", document.metadata)

    print("-" * 60)