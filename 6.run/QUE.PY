from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

prompt = PromptTemplate(
    template="Answer this question in simple words: {question}",
    input_variables=["question"]
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    "original_question": RunnablePassthrough(),
    "answer": prompt | model | parser
})

result = parallel_chain.invoke({
    "question": "What is RAG?"
})

print("Question:", result["original_question"])
print("Answer:", result["answer"])