import ollama
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage 
from langchain_core.output_parsers import StrOutputParser, ListOutputParser, PydanticOutputParser, JsonOutputParser
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableSequence, RunnableParallel
model = ChatOllama(model="gpt-oss:120b-cloud")

p1 = PromptTemplate(
    template="List 5 food options for vitamin B12.",
)
p2 = PromptTemplate(
    template="List 5 food options for vitamin D.",
)
p3 = PromptTemplate(
    template="List 5 food options for vitamin A.",
)
p4 = PromptTemplate(
    template="List 5 food options to improve hemoglobin (Hb).",
)

parallel_chain = RunnableParallel(
    {
        "b12": p1 | model | StrOutputParser(),
        "vitamin_d": p2 | model | StrOutputParser(),
        "vitamin_a": p3 | model | StrOutputParser(),
        "hb": p4 | model | StrOutputParser(),
    }
)

prompt5 = PromptTemplate(
    template=(
        "Write a short note about the best food habits to maintain vitamin levels.\n"
        "B12: {b12}\n"
        "D: {vitamin_d}\n"
        "A: {vitamin_a}\n"
        "Hb: {hb}"
    ),
    input_variables=["b12", "vitamin_d", "vitamin_a", "hb"],
)

final_chain = RunnableSequence(parallel_chain, prompt5 | model | StrOutputParser())
print(final_chain.invoke({}))