import streamlit as st
import ollama

# Page configuration
st.set_page_config(page_title="Chat with Ollama", page_icon="💬")

st.title("💬 Chat with Ollama Model")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Type your message here..."):
    
    # Display user message
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        # Send message to Ollama
        response = ollama.chat(
            model="llama3.2",  # Change to your model name if needed
            messages=st.session_state.messages
        )

        assistant_reply = response["message"]["content"]

        # Store assistant response
        st.session_state.messages.append(
            {"role": "assistant", "content": assistant_reply}
        )

        # Display assistant response
        with st.chat_message("assistant"):
            st.markdown(assistant_reply)

    except Exception as e:
        st.error(f"Unexpected error: {e}")

# Clear chat button
if st.button("🗑️ Clear Chat"):
    st.session_state.messages = []
    st.rerun()
