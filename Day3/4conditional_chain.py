from typing import Literal
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

model = ChatOllama(model="gpt-oss:120b-cloud", temperature=0)

class SentimentOutput(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description="Sentiment of feedback: 'positive' or 'negative'")

parser = PydanticOutputParser(pydantic_object=SentimentOutput)
prompt = ChatPromptTemplate.from_messages([
    ("user", "You are a sentiment assistant. Answer ONLY with JSON matching the schema below.\n{format_instructions}\n\nFeedback:\n{feedback}")
]).partial(format_instructions=parser.get_format_instructions())

chain = prompt | model | parser

# Single-run invocation
user_input = input("Enter feedback: ")
resp = chain.invoke({"feedback": user_input})
print(resp.sentiment)

