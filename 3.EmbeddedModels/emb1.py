from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    output_dimensionality = 32
)

result = embedding.embed_query(
    "I love machine learning"
)

print(result)
print("Vector:", result)
print("Type:", type(result))
print("Dimensions:", len(result))