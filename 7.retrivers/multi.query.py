from pathlib import Path
from dotenv import load_dotenv
import logging

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq

from langchain_qdrant import QdrantVectorStore

from langchain_classic.retrievers import MultiQueryRetriever


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR.parent / ".env")


# Display generated queries in the terminal
logging.basicConfig(level=logging.INFO)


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
# 5. Create Qdrant vector store
# --------------------------------------------------

vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    location=":memory:",
    collection_name="multi_query_collection"
)


# --------------------------------------------------
# 6. Create Base Retriever
# --------------------------------------------------

base_retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 3
    }
)


# --------------------------------------------------
# 7. Initialize LLM
# --------------------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# --------------------------------------------------
# 8. Create Multi-Query Retriever
# --------------------------------------------------

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=llm,
    include_original=True
)


# --------------------------------------------------
# 9. Query
# --------------------------------------------------

query = "How can I make database queries faster?"

results = multi_query_retriever.invoke(query)


# --------------------------------------------------
# 10. Display Results
# --------------------------------------------------

print("\n")
print("=" * 60)
print("ORIGINAL QUERY:", query)
print("=" * 60)


for i, document in enumerate(results, start=1):

    print(f"\n--- RESULT {i} ---")

    print("\nContent:")
    print(document.page_content)

    print("\nMetadata:")
    print(document.metadata)

    print("-" * 60)