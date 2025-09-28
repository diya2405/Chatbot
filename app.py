import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from groq import Groq
from typing import List, Dict
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY environment variable not set")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Groq(api_key=GROQ_API_KEY)

class userInput(BaseModel):
    symptoms: List[str]
    role: str = "user"
    conversation_id: str

class conversationHistory(BaseModel):
    messages: List[Dict[str, str]] = Field(default_factory=lambda: [
        {"role": "system", "content": "You are a helpful medical assistant."}
    ])
    active: bool = True

conversations: Dict[str, conversationHistory] = {}

def groq_query_api(conversation: conversationHistory) -> str:
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=conversation.messages,
            max_tokens=1024,
            temperature=1,
            top_p=1,
            stream=True,
            stop=None,
        )
        response = ""
        for chunk in completion:
            response += chunk.choices[0].delta.content or ""

        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def get_or_create_conversation(conversation_id: str) -> conversationHistory:
    if conversation_id not in conversations:
        conversations[conversation_id] = conversationHistory()
    return conversations[conversation_id]

@app.post("/chat")
async def chat_endpoint(user_input: userInput):
    conversation = get_or_create_conversation(user_input.conversation_id)
    if not conversation.active:
        raise HTTPException(status_code=400, detail="Session ended pls start new session.")

    try:
        conversation.messages.append({"role": user_input.role, "content": " ".join(user_input.symptoms)})
        bot_response = groq_query_api(conversation)
        conversation.messages.append({"role": "assistant", "content": bot_response})
        return {"response": bot_response, "conversation_id": user_input.conversation_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
