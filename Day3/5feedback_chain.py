from typing import Literal
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
model = ChatOllama(model="gpt-oss:120b-cloud", temperature=0)

class SentimentOutput(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"] = Field(
        description="Sentiment of feedback: 'positive', 'negative', or 'neutral'")

parser = PydanticOutputParser(pydantic_object=SentimentOutput)

sentiment_prompt = ChatPromptTemplate([
    (
        "user",
        "Classify the sentiment of the customer feedback as one of: 'positive', 'negative', or 'neutral'.\n"
        "Respond ONLY with JSON matching the schema: {format_instructions} \n Feedback:{feedback}"
    )
]).partial(format_instructions=parser.get_format_instructions())

sentiment_chain = sentiment_prompt | model | parser

positive_prompt = ChatPromptTemplate([
    ("user", "Customer feedback: {feedback}\nCompose a brief (<=20 words) thank-you reply that references the specific aspect the customer praised. Use exact words or short phrases from the feedback when possible. Do NOT add new facts or invent details. Output only the reply text.")
])
negative_prompt = ChatPromptTemplate([
    ("user", "Customer feedback: {feedback}\nCompose a brief (<=25 words) apology that acknowledges the specific problem mentioned, offers to investigateon the problem occured, and asks the customer to provide any relevant detail to help. Do NOT invent facts. Output only the reply text.")
])
neutral_prompt = ChatPromptTemplate([
    ("user", "Customer feedback: Give a short neutral acknowledgement (default message) and offer help if needed.")
])

pos_chain = positive_prompt | model
neg_chain = negative_prompt | model
neutral_default = "Thank you for your feedback and time, we appreciate your input. If you need assistance, please let us know."

feedback = input("Enter customer feedback: ")
result = sentiment_chain.invoke({"feedback": feedback})

if result.sentiment == "positive":
    reply_obj = pos_chain.invoke({"feedback": feedback})
elif result.sentiment == "negative":
    reply_obj = neg_chain.invoke({"feedback": feedback})
else:
    reply_obj = neutral_default

reply = getattr(reply_obj, "content", reply_obj)
print("Sentiment:" + result.sentiment)
print(reply)
