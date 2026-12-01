from langchain_groq import ChatGroq
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# Initialize model
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# Define Pydantic schema
class Student(BaseModel):
    name: str = Field(description="Name of the student")
    age: int = Field(description="Age of the student")
    course: str = Field(description="Course studied by the student")

# Initialize parser
parser = PydanticOutputParser(pydantic_object=Student)

# Create prompt template
template = PromptTemplate(
    template="Answer the query.\n{format_instructions}\nQuery: {query}",
    input_variables=["query"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)

# Create chain
chain = template | model | parser

# Invoke chain
result = chain.invoke({

  "query": """
    Generate a fictional student.
    Set name to Rahul, age to 'twenty' and course to MCA.
    """

    # "query": "Generate details of a fictional student."
})

print(result)
print(type(result))

print(result.name)
print(result.age)
print(result.course)

# print(result.model_dump())
# print(result.model_dump_json())