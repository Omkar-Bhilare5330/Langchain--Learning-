from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

result = model.invoke("Explain Python in simple words.")

print(result)
print(type(result))

print("\nOnly the content:")
print(result.content)