from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# Initialize model
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# Initialize parser
parser = StrOutputParser()

# Create chain
chain = model | parser

# Invoke chain
result = chain.invoke("Explain Python in simple words.")

print("Model output type:", type(result))
print("Content type:", type(result.content))

parsed_result = parser.invoke(result)

print("Parsed output type:", type(parsed_result))