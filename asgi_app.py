import os
from pathlib import Path
from typing import Literal

import streamlit as st
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.routing import Mount

from docuagent_service import ask_agent, get_collection_count

STREAMLIT_SCRIPT = str(Path(__file__).with_name("app.py").resolve())

# --- FastAPI app mounted at /api ---
api = FastAPI(title="DocuAgent AI API", version="1.0.0")

allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]

api.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    question: str | None = None
    messages: list[ChatMessage] | None = None


def verify_api_key(x_api_key: str | None) -> None:
    """Require X-API-Key only when DOCUAGENT_API_KEY is configured."""
    expected_key = os.getenv("DOCUAGENT_API_KEY")
    if expected_key and x_api_key != expected_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


@api.get("/health")
async def health():
    return {
        "status": "ok",
        "stored_chunks": get_collection_count(),
        "model": os.getenv("OPENROUTER_MODEL", "not-configured"),
    }


@api.post("/chat")
async def chat(
    payload: ChatRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    verify_api_key(x_api_key)

    if payload.messages:
        messages = [msg.model_dump() for msg in payload.messages]
    elif payload.question and payload.question.strip():
        messages = [{"role": "user", "content": payload.question.strip()}]
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'question' or a non-empty 'messages' list.",
        )

    try:
        return await ask_agent(messages)
    except ValueError as err:
        raise HTTPException(status_code=500, detail=str(err)) from err
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Agent error: {err}") from err


# --- Combined ASGI app: Streamlit UI at / and FastAPI at /api ---
app = st.App(
    STREAMLIT_SCRIPT,
    routes=[Mount("/api", app=api)],
)
