from dotenv import load_dotenv
import os

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

load_dotenv()

hf_token = os.getenv("HUGGING_API_KEY")

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-120b",
    task="text-generation",
    max_new_tokens=100,
    huggingfacehub_api_token=hf_token,
    provider="auto"
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is LangChain?")

print(result.content)