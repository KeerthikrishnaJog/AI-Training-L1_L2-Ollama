import json
import streamlit as st
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

class TouristPlace(BaseModel):
    place: str = Field(description="Name of the tourist place")
    description: str = Field(description="Short description of the tourist place")

class TouristPlacesResponse(BaseModel):
    location: str = Field(description="City or country provided by the user")
    places: list[TouristPlace] = Field(description="Top five tourist places")

st.set_page_config(page_title="Tourist Places Chatbot")
st.title("Tourist Places Chatbot")

model = ChatOllama(model="gpt-oss:120b-cloud")
parser = PydanticOutputParser(pydantic_object=TouristPlacesResponse)

chat_prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a travel assistant. Return exactly 5 famous tourist places for the given city or country with short descriptions."),
    ("human", "Location: {user_input}\n\n{format_instructions}"),
]).partial(format_instructions=parser.get_format_instructions())

chain = chat_prompt_template | model | parser

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for message in st.session_state.chat_history:
    role = "assistant" if isinstance(message, AIMessage) else "user"
    with st.chat_message(role):
        if isinstance(message, AIMessage):
            payload = json.loads(message.content)
            rows = [
                {
                    "Sr No": index,
                    "Place": item["place"],
                    "Description": item["description"],
                }
                for index, item in enumerate(payload["places"], start=1)
            ]
            st.subheader(f"Top 5 tourist places in {payload['location']}")
            st.table(rows)
        else:
            st.markdown(message.content)

user_input = st.chat_input("Enter a city or country name...")

if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)
    parsed_response = chain.invoke({"user_input": user_input})

    st.session_state.chat_history.append(HumanMessage(content=user_input))
    st.session_state.chat_history.append(AIMessage(content=parsed_response.model_dump_json(indent=2)))

    with st.chat_message("assistant"):
        rows = [
            {
                "Sr No": index,
                "Place": item.place,
                "Description": item.description,
            }
            for index, item in enumerate(parsed_response.places, start=1)
        ]
        st.subheader(f"Top 5 tourist places in {parsed_response.location}")
        st.table(rows)