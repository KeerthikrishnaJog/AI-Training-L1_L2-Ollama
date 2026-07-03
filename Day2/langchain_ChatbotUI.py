import streamlit as st

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage

st.set_page_config(page_title="Chat with AI Assistant", page_icon="💬")
st.title("💬 Chat with AI Assistant")

model = ChatOllama(model="gpt-oss:120b-cloud")

chat_prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a personal AI assistant."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{user_input}"),
    ]
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for message in st.session_state.chat_history:
    role = "assistant" if isinstance(message, AIMessage) else "user"
    with st.chat_message(role):
        st.markdown(message.content)

user_input = st.chat_input("Type your message here...")

if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)

    prompt = chat_prompt_template.format_messages(
        chat_history=st.session_state.chat_history,
        user_input=user_input,
    )
    response = model.invoke(prompt)

    st.session_state.chat_history.append(HumanMessage(content=user_input))
    st.session_state.chat_history.append(AIMessage(content=response.content))

    with st.chat_message("assistant"):
        st.markdown(response.content)