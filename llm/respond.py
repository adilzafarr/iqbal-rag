import os
from dotenv import load_dotenv
from google import genai
from utils.rag import build_rag_prompt

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model   = os.getenv("GEMINI_MODEL")
client  = genai.Client()


def generate_response(query: str) -> str:
    
    prompt = build_rag_prompt(query)

    response = client.models.generate_content(
        model=model,
        contents=prompt,
    )
    return response.text