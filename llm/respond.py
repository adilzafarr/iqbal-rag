import os
from dotenv import load_dotenv
from google import genai
from llm.rag import build_rag_prompt

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model   = os.getenv("GEMINI_MODEL")
client  = genai.Client()


def generate_response(query: str) -> str:

    prompt = build_rag_prompt(query)

    stream = client.models.generate_content_stream(
        model=model,
        contents=prompt,
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text