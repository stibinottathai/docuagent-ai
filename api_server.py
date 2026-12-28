import asyncio
import json
import logging
from contextlib import asynccontextmanager
import os
from secrets import compare_digest
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.applications import Starlette
from starlette.routing import Mount

from docuagent_service import ask_agent, get_collection_count, retrieve, stream_cv

# --- FastAPI app mounted at /api ---
api = FastAPI(title="DocuAgent AI API", version="1.0.0")

allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "")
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
    cv_stream: bool = False
    question: str | None = None
    messages: list[ChatMessage] | None = None


def verify_api_key(x_api_key: str | None) -> None:
    """Require a configured key on Render and honor one locally."""
    expected_key = os.getenv("DOCUAGENT_API_KEY")
    if not expected_key and os.getenv("RENDER"):
        raise HTTPException(status_code=503, detail="API key is not configured.")
    if expected_key and not compare_digest((x_api_key or "").encode(), expected_key.encode()):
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

    if not os.getenv("OPENROUTER_API_KEY"):
        raise HTTPException(status_code=503, detail="Model credentials are not configured.")
    if payload.cv_stream:
        async def events():
            try:
                async for event in stream_cv(messages):
                    yield json.dumps(event) + "\n"
            except Exception as err:
                logging.getLogger("uvicorn.error").error("CV stream failed: %s", type(err).__name__)
                yield '{"error":true}\n'

        return StreamingResponse(
            events(), media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
        )

    try:
        return await ask_agent(messages)
    except Exception as err:
        logging.getLogger("uvicorn.error").error(
            "Agent failed: %s status=%s", type(err).__name__, getattr(err, "status_code", None)
        )
        raise HTTPException(status_code=500, detail="Agent request failed.") from err


@asynccontextmanager
async def lifespan(app):
    if os.getenv("RENDER"):
        logger = logging.getLogger("uvicorn.error")
        try:
            rows = await asyncio.to_thread(retrieve, "company leave policy")
            logger.info("Search warmup returned %d chunks", len(rows))
        except Exception as exc:
            logger.error("Search warmup failed: %s", type(exc).__name__)
    yield


app = Starlette(lifespan=lifespan, routes=[Mount("/api", app=api)])
