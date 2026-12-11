"""
schemas.py

Pydantic request and response models for the FastAPI layer.
All field names mirror CampaignState keys so the runner result
can be mapped directly into the response.
"""

from typing import Optional
from pydantic import BaseModel, Field


# ── Request ──────────────────────────────────────────────────────────

class CustomerProfile(BaseModel):
    customer_id: str
    name: str
    age: int = Field(..., ge=18, le=100)
    gender: Optional[str] = None
    location: Optional[str] = None
    job_title: str
    company_size: int = Field(..., ge=1)
    interests: str  # pipe-delimited string, e.g. "ai|productivity|cloud"
    purchase_history: Optional[str] = None
    avg_order_value: float = Field(default=0.0, ge=0)
    email_open_rate_history: float = Field(default=0.0, ge=0, le=1)
    click_through_rate_history: float = Field(default=0.0, ge=0, le=1)
    last_purchase_days_ago: int = Field(default=0, ge=0)
    account_tenure_days: int = Field(default=0, ge=0)
    preferred_email_time: Optional[str] = None
    unsubscribe_risk: float = Field(default=0.0, ge=0, le=1)
    true_segment: Optional[str] = None


class GenerateEmailRequest(BaseModel):
    customer: CustomerProfile
    campaign_goal: str = "general_engagement"
    campaign_id: Optional[str] = None


# ── Response ─────────────────────────────────────────────────────────

class EmailVariantResponse(BaseModel):
    subject: str
    body: str
    cta: str
    preview_text: str
    strategy: str
    tone: str


class SimulationMetrics(BaseModel):
    sends: int
    clicks: int
    ctr: float
    open_rate: float
    unsubscribe_rate: float
    expected_ctr: float
    content_score: float


class ContentScoreResponse(BaseModel):
    heuristic: Optional[float] = None
    llm: Optional[float] = None
    final: float
    notes: list[str] = []


class GenerateEmailResponse(BaseModel):
    campaign_id: str
    segment: str
    winner: str
    confidence: float
    prompt_version: str
    new_prompt_version: str
    examples_updated: bool
    winning_email: EmailVariantResponse
    all_variants: dict[str, EmailVariantResponse]
    simulation_results: dict[str, SimulationMetrics]
    content_scores: dict[str, ContentScoreResponse] = {}
