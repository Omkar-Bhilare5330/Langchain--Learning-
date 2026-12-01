from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()

result = parser.invoke("Hello Python")

# print(result)
# print(type(result))
print(type(result))
print(type(result).__mro__)
