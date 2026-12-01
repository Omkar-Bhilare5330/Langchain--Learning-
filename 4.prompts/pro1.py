
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0.7
)

# Create prompt template
template = PromptTemplate(
    input_variables=["topic"],
    template="Explain {topic} in simple words with one example."
)

# Fill the template
prompt = template.format(topic="Python")

print("Generated Prompt:", prompt)

# Send prompt to Gemini
result = llm.invoke(prompt)

print("AI Response:", result.content)
