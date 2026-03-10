# respond.py
import os
from dotenv import load_dotenv
from google import genai
from llm.rag import build_rag_prompt, SYSTEM_INSTRUCTION
import streamlit as st
from utils.logger import QueryTracer

load_dotenv()
MODEL  = os.getenv("GEMINI_MODEL")
client = genai.Client()

def generate_response(query: str):
    tracer = QueryTracer(query)
    full_response = []

    try:
        with st.status("Retrieving works...", expanded=False) as status:
            prompt = build_rag_prompt(query, tracer)
            status.update(label="Prompt ready, generating...", state="running")

        stream = client.models.generate_content_stream(
            model=MODEL,
            contents=prompt,
            config={"system_instruction": SYSTEM_INSTRUCTION}
        )

        for chunk in stream:
            if chunk.text:
                full_response.append(chunk.text)
                yield chunk.text

        tracer.log_llm_response("".join(full_response))  # ← string, not stream object

    finally:
        tracer.flush()