"""
main.py

FastAPI application factory for MailMind.

Starts the LangGraph pipeline graph at startup (compiled once, reused
across all requests), mounts a /metrics endpoint for Prometheus scraping,
and includes the campaign routes.

Run with:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

from src.api.routes import router  # noqa: E402 — import after dotenv loaded

app = FastAPI(
    title="MailMind API",
    description=(
        "Adaptive AI email campaign optimizer. "
        "Generates personalized email variants, runs Bayesian A/B simulation, "
        "and evolves its own prompt library."
    ),
    version="1.0.0",
)

app.include_router(router)


@app.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
async def prometheus_metrics():
    """Expose Prometheus metrics for scraping."""
    return PlainTextResponse(
        generate_latest(), media_type=CONTENT_TYPE_LATEST
    )


@app.on_event("startup")
async def startup():
    """Pre-compile the LangGraph pipeline so the first request isn't slow."""
    from src.graph.runner import build_graph
    app.state.graph = build_graph()
    logging.getLogger(__name__).info("LangGraph pipeline compiled and ready.")
