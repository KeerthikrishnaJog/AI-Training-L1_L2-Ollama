import ollama
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage 
model = ChatOllama(model="gpt-oss:120b-cloud")

chat_history = []
chat_prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a personal AI assistant."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{user_input}"),
])

print("Chat with the AI assistant. Type 'exit' to quit.")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("Exiting the chat. Goodbye!")
        break
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content="..."))
    prompt = chat_prompt_template.format_messages(chat_history=chat_history, user_input=user_input)
    response = model.invoke(prompt)
    print("________________________________________________")
    print("AI:", response.content)

    
    
"""
This console chatbot achieves persistence by combining a standard 'while' loop 
with LangChain's structure. Because Large Language Models are stateless and 
forget previous interactions, this system manually maintains an in-memory list 
called 'chat_history'. The 'MessagesPlaceholder' acts as a dynamic slot inside 
the prompt template; every time the user enters a new message, the loop injects 
the entire backlog of past interactions directly into this placeholder right 
before the latest query. After the local Ollama Llama 3.2 model processes this 
bundled payload and returns an answer, the script converts the user's input 
into a 'HumanMessage' and the model's reply into an 'AIMessage'. Pushing both 
objects back into the 'chat_history' array ensures that the chatbot inherently 
remembers the full context of the conversation for all subsequent turns.
"""
