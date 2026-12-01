from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

sentiment_prompt = PromptTemplate(
    template="Identify the sentiment of this review: {review}. Give a short answer.",
    input_variables=["review"]
)

summary_prompt = PromptTemplate(
    template="Summarise this review in one sentence: {review}",
    input_variables=["review"]
)

topic_prompt = PromptTemplate(
    template="Identify the main topic of this review: {review}. Give a short answer.",
    input_variables=["review"]
)

parallel_chain = RunnableParallel({
    "sentiment": sentiment_prompt | model,
    "summary": summary_prompt | model,
    "topic": topic_prompt | model
})

result = parallel_chain.invoke({
    # "review": "LangChain is useful, but its documentation is confusing."
    "Python is easy to learn, but debugging large applications is difficult."
})

print("Sentiment:", result["sentiment"].content)
print("Summary:", result["summary"].content)
print("Topic:", result["topic"].content)