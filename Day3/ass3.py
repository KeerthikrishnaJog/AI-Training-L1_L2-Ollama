from typing import Literal
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
model = ChatOllama(model="gpt-oss:120b-cloud", temperature=0)

class Classification(BaseModel):
    category: Literal["technical", "business", "general", "ambiguous"] = Field(description="Query category")
    confidence: float = Field(description="Confidence score 0-1")

parser = PydanticOutputParser(pydantic_object=Classification)

classifier_prompt = PromptTemplate(
    input_variables=["query"],
    template="Classify this query into: technical, business, general, or ambiguous.\nQuery: {query}\n\n{format_instructions}",
    partial_variables={"format_instructions": parser.get_format_instructions()})

classifier = classifier_prompt | model | parser

technical_prompt = PromptTemplate(
    input_variables=["query"],
    template="You are a technical expert. Answer: {query}")
business_prompt = PromptTemplate(
    input_variables=["query"],
    template="You are a business analyst. Answer: {query}")
general_prompt = PromptTemplate(
    input_variables=["query"],
    template="Provide a clear explanation: {query}")
ambiguous_prompt = PromptTemplate(
    input_variables=["query"],
    template="This query is unclear. Ask for clarification: {query}")

technical_chain = technical_prompt | model | StrOutputParser()
business_chain = business_prompt | model | StrOutputParser()
general_chain = general_prompt | model | StrOutputParser()
ambiguous_chain = ambiguous_prompt | model | StrOutputParser()

def route_and_process(query):
    classification = classifier.invoke({"query": query})
    
    if classification.category == "technical":
        return technical_chain.invoke({"query": query})
    elif classification.category == "business":
        return business_chain.invoke({"query": query})
    elif classification.category == "general":
        return general_chain.invoke({"query": query})
    else:
        return ambiguous_chain.invoke({"query": query})

workflow = RunnableLambda(lambda x: route_and_process(x["query"]))

queries = ["What is machine learning and deep learning?",]

for query in queries:
    print(f"\nQuery: {query}")
    print(f"Response: {workflow.invoke({'query': query})[:10000]}...")