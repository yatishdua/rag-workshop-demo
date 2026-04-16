import os
from dotenv import load_dotenv

import streamlit as st
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

st.set_page_config(page_title="Basic Chatbot", page_icon="🤖", layout="centered")
st.title("01 - Basic Chatbot")
st.caption("Pure LLM chatbot using OpenAI Chat Completions (no RAG).")

# Read API key
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("❌ OPENAI_API_KEY not found. Please add it in your .env file.")
    st.stop()

client = OpenAI(api_key=api_key)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I am your basic chatbot. Ask me anything.",
        }
    ]

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
user_prompt = st.chat_input("Type your message...")

if user_prompt:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=st.session_state.messages,
                temperature=0.7,
            )
            assistant_reply = response.choices[0].message.content or "I could not generate a response."
            st.markdown(assistant_reply)

    # Save response
    st.session_state.messages.append(
        {"role": "assistant", "content": assistant_reply}
    )