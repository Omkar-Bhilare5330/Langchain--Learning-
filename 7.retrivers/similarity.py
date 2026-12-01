
from pathlib import Path
from dotenv import load_dotenv



from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore


# --------------------------------------------------
# 1. Load PDF
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env")
PDF_PATH = BASE_DIR / "retriever_practice_knowledge_base.pdf"

print("Loading PDF...")

loader = PyPDFLoader(str(PDF_PATH))
documents = loader.load()

print(f"Total pages loaded: {len(documents)}")


# --------------------------------------------------
# 2. Split documents into chunks
# --------------------------------------------------

print("\nSplitting documents...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

print(f"Total chunks created: {len(chunks)}")


# --------------------------------------------------
# 3. Initialize embedding model
# --------------------------------------------------

print("\nInitializing Gemini embeddings...")

embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)


# --------------------------------------------------
# 4. Store chunks in Qdrant
# --------------------------------------------------

print("\nCreating vector store...")

vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    location=":memory:",
    collection_name="similarity_search_collection"
)

print("Vector store created successfully!")


# --------------------------------------------------
# 5. Create similarity search retriever
# --------------------------------------------------

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 1}
)


# --------------------------------------------------
# 6. Ask a question
# --------------------------------------------------

query = "How does a database index improve query performance?"

print("\nQuery:", query)


# --------------------------------------------------
# 7. Retrieve relevant documents
# --------------------------------------------------

results = retriever.invoke(query)


# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("\nRetrieved Documents:")

for i, doc in enumerate(results, start=1):

    print(f"\n{'=' * 50}")
    print(f"RESULT {i}")
    print(f"{'=' * 50}")

    print("\nContent:")
    print(doc.page_content)

    print("\nMetadata:")
    print(doc.metadata)
 