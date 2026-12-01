# import chromadb

# client = chromadb.Client()

# collection = client.create_collection("native_test")

# collection.add(
#     ids=["1"],
#     documents=["Python is a programming language."],
#     embeddings=[[0.1] * 3072]
# )

# print("Document added successfully!")
print("STEP 1: Script started", flush=True)

import chromadb

print("STEP 2: Chroma imported", flush=True)

client = chromadb.Client()

print("STEP 3: Client initialized", flush=True)

collection = client.create_collection("native_test")

print("Testing 3-dimensional vector...", flush=True)

collection.add(
    ids=["1"],
    documents=["Python is a programming language."],
    embeddings=[[0.1, 0.2, 0.3]]
)

print("3D vector added successfully!", flush=True)

print("STEP 5: Document added successfully", flush=True)

results = collection.query(
    query_embeddings=[[0.1] * 3072],
    n_results=1
)

print("STEP 6: Search completed", flush=True)
print(results["documents"])