from pathlib import Path

import streamlit as st
from starlette.routing import Mount

from api_server import api

STREAMLIT_SCRIPT = str(Path(__file__).with_name("app.py").resolve())

# --- Combined ASGI app: Streamlit UI at / and FastAPI at /api ---
app = st.App(
    STREAMLIT_SCRIPT,
    routes=[Mount("/api", app=api)],
)
