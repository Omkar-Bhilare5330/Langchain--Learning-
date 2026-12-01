from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore

from langchain_classic.retrievers import EnsembleRetriever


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
# 5. Create Qdrant vector store
# --------------------------------------------------

vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    location=":memory:",
    collection_name="hybrid_search_collection"
)


# --------------------------------------------------
# 6. Create Vector Retriever
# --------------------------------------------------

vector_retriever = vector_store.as_retriever(
    search_kwargs={
        "k": 3
    }
)


# --------------------------------------------------
# 7. Create BM25 Retriever
# --------------------------------------------------

bm25_retriever = BM25Retriever.from_documents(
    documents=chunks,
    k=3
)


# --------------------------------------------------
# 8. Combine both using EnsembleRetriever
# --------------------------------------------------

ensemble_retriever = EnsembleRetriever(
    retrievers=[
        bm25_retriever,
        vector_retriever
    ],
    weights=[0.8, 0.2]
)


# --------------------------------------------------
# 9. Query
# --------------------------------------------------
# query = "How can I make database queries faster?"
query = "database indexes improve read performance"

print("\n========== BM25 RESULTS ==========")

bm25_results = bm25_retriever.invoke(query)

for i, doc in enumerate(bm25_results, start=1):
    print(f"\nBM25 Rank {i}:")
    print(doc.page_content)


print("\n========== VECTOR RESULTS ==========")

vector_results = vector_retriever.invoke(query)

for i, doc in enumerate(vector_results, start=1):
    print(f"\nVector Rank {i}:")
    print(doc.page_content)


print("\n========== HYBRID RESULTS ==========")

hybrid_results = ensemble_retriever.invoke(query)

for i, doc in enumerate(hybrid_results, start=1):
    print(f"\nHybrid Rank {i}:")
    print(doc.page_content)




# query = "How can I make database queries faster?"

# results = ensemble_retriever.invoke(query)


# # --------------------------------------------------
# # 10. Display Results
# # --------------------------------------------------

# print("\n" + "=" * 60)
# print("HYBRID SEARCH RESULTS")
# print("=" * 60)

# print(f"\nQuery: {query}")
# print(f"Total retrieved documents: {len(results)}")


# for i, document in enumerate(results, start=1):

#     print(f"\n--- RESULT {i} ---")

#     print("\nContent:")
#     print(document.page_content)

#     print("\nMetadata:")
#     print(document.metadata)

#     print("-" * 60)