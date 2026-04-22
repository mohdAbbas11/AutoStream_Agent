import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn
from dotenv import load_dotenv

from agent import run_agent

load_dotenv()

app = FastAPI(title="AutoStream AI Web Agent")

# Pydantic models for request/response
class ChatRequest(BaseModel):
    message: str
    thread_id: str

class ChatResponse(BaseModel):
    response: str

# API Endpoints
@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    try:
        # Pass the message to our LangGraph agent
        agent_response = run_agent(req.message, req.thread_id)
        return ChatResponse(response=agent_response)
    except Exception as e:
        return ChatResponse(response=f"Error: {str(e)}")

# Mount static files (HTML, CSS, JS)
static_dir = os.path.join(os.path.dirname(__file__), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)

app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Serve index.html at root
@app.get("/")
async def serve_frontend():
    return FileResponse(os.path.join(static_dir, "index.html"))

if __name__ == "__main__":
    print("Starting AutoStream AI Web Interface...")
    print("Open http://localhost:8000 in your browser.")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
