from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from llm.respond import generate_response

app = FastAPI()

class ChatRequest(BaseModel):
    request: str

@app.post("/chat")
def chat(body: ChatRequest):

    user_message = body.request

    def stream():
        for token in generate_response(user_message):
            yield token

    return StreamingResponse(stream(), media_type="text/plain")

# @app.get("/health")
# def health():
