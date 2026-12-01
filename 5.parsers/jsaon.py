from langchain_groq import ChatGroq
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

# Initialize model
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# Initialize parser
parser = JsonOutputParser()

# Create prompt template
template = PromptTemplate(
    template="""
    Answer the user query.
    {format_instructions}

    Query: {query}
    """,
    input_variables=["query"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)

# Create chain
chain = template | model | parser

# Invoke chain
result = chain.invoke({
    "query": "Give details of a fictional student with name, age and course."
})

print(result)
print(type(result))

print(result["name"])
print(result["age"])
print(result["course"])