import streamlit as st
from llm.respond import generate_response

st.set_page_config(page_title="Quliyat-e-Iqbal", page_icon="💬", layout="centered")

st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', sans-serif;
        }
        .stApp {
            background-color: #0e0e0e;
            color: #e8e8e8;
        }
        .stChatMessage {
            background: #1a1a1a !important;
            border: 1px solid #2a2a2a !important;
            border-radius: 4px !important;
        }
        .stChatInputContainer {
            border-top: 1px solid #2a2a2a !important;
        }
        textarea {
            font-family: 'IBM Plex Mono', monospace !important;
            background: #1a1a1a !important;
            color: #e8e8e8 !important;
        }
        h1 {
            font-family: 'IBM Plex Mono', monospace;
            font-weight: 500;
            letter-spacing: -0.5px;
            color: #e8e8e8;
        }
    </style>
""", unsafe_allow_html=True)

st.title("💬 Quliyat-e-Iqbal")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("say something..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response = st.write_stream(generate_response(prompt))

    st.session_state.messages.append({"role": "assistant", "content": response})