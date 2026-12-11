"""
routes.py

FastAPI route definitions for the MailMind API.
Delegates to the LangGraph pipeline runner and converts
the CampaignState result into the Pydantic response schema.
"""

import uuid
import logging

from fastapi import APIRouter, HTTPException

from src.api.schemas import GenerateEmailRequest, GenerateEmailResponse
from src.graph.runner import run_campaign
from src.api import metrics as prom

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["campaigns"])


@router.post("/generate-email", response_model=GenerateEmailResponse)
async def generate_email(request: GenerateEmailRequest):
    """
    Run the full MailMind pipeline for a single customer.

    - Segments the customer
    - Generates 3 email variants via Gemini
    - Scores each variant's text (content score)
    - Runs Bayesian A/B simulation
    - Evolves the prompt library with the winner
    - Returns the winning email and all campaign metadata
    """
    campaign_id = request.campaign_id or f"CAMP_{uuid.uuid4().hex[:6].upper()}"
    customer = request.customer.model_dump()

    logger.info("Received campaign request %s for customer %s",
                campaign_id, customer["customer_id"])

    try:
        with prom.PIPELINE_LATENCY.labels(
            segment="unknown"
        ).time():
            state = run_campaign(
                customer_profile=customer,
                campaign_goal=request.campaign_goal,
                campaign_id=campaign_id,
            )
    except Exception as e:
        logger.error("Pipeline failed for campaign %s: %s", campaign_id, e)
        prom.PIPELINE_ERRORS.inc()
        raise HTTPException(status_code=500, detail=str(e))

    # Prometheus metrics
    segment = state["segment"]
    prom.CAMPAIGNS_TOTAL.labels(segment=segment).inc()
    prom.CAMPAIGN_CTR.labels(segment=segment).observe(
        state["simulation_results"][state["winner"]]["ctr"]
    )
    prom.BAYESIAN_CONFIDENCE.labels(segment=segment).observe(
        state["confidence"]
    )
    winner_score = (state.get("content_scores") or {}).get(state["winner"])
    if winner_score:
        prom.CONTENT_SCORE.labels(segment=segment).observe(
            winner_score["final"]
        )
    prom.PROMPT_VERSION.labels(segment=segment).set(
        _version_to_int(state.get("new_prompt_version", "v1"))
    )

    winning = state["variants"][state["winner"]]

    return GenerateEmailResponse(
        campaign_id=state["campaign_id"],
        segment=segment,
        winner=state["winner"],
        confidence=state["confidence"],
        prompt_version=state["prompt_version"],
        new_prompt_version=state.get("new_prompt_version", state["prompt_version"]),
        examples_updated=state.get("examples_updated", False),
        winning_email=winning,
        all_variants=state["variants"],
        simulation_results=state["simulation_results"],
        content_scores=state.get("content_scores") or {},
    )


@router.get("/health")
async def health():
    """Simple liveness check."""
    return {"status": "ok"}


@router.get("/segments")
async def list_segments():
    """Return available segment labels."""
    return {
        "segments": [
            "young_techies",
            "enterprise_pros",
            "small_biz_owners",
            "general_audience",
        ]
    }


def _version_to_int(version_str: str) -> int:
    """Convert 'v3' -> 3 for Prometheus gauge."""
    try:
        return int(version_str.lstrip("v"))
    except (ValueError, AttributeError):
        return 0
