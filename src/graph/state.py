"""
state.py

Defines the CampaignState TypedDict — the shared state object passed
through every node in the LangGraph pipeline. Every field is typed
and documented so downstream nodes know exactly what to read/write.
"""

from typing import TypedDict, Optional, Dict, Any, List


class EmailVariant(TypedDict):
    """A single generated email variant."""
    subject: str
    body: str
    cta: str
    preview_text: str
    strategy: str       # "benefit_led" | "feature_led" | "social_proof"
    tone: str           # "casual" | "formal" | "trust_building"


class ContentScore(TypedDict):
    """How good one variant's text is, from src/scoring/content_score.py."""
    heuristic: Optional[float]   # 0–1 rule-based grade (None if not run)
    llm: Optional[float]         # 0–1 LLM judge grade (None if not run/failed)
    final: float                 # 0–1 grade used by the simulation
    notes: List[str]             # human-readable reasons


class SimulationResult(TypedDict):
    """Simulated performance metrics for one variant."""
    sends: int
    clicks: int
    ctr: float
    open_rate: float
    unsubscribe_rate: float
    expected_ctr: float          # benchmark + strategy + content, before luck
    content_score: float         # the 0–1 grade that shifted expected_ctr


class CampaignState(TypedDict):
    """Full state passed through the LangGraph pipeline."""
    customer_profile: Dict[str, Any]
    campaign_id: str
    campaign_goal: str
    segment: Optional[str]
    variants: Optional[Dict[str, EmailVariant]]
    prompt_version: Optional[str]
    content_scores: Optional[Dict[str, ContentScore]]
    simulation_results: Optional[Dict[str, SimulationResult]]
    winner: Optional[str]
    confidence: Optional[float]
    examples_updated: Optional[bool]
    new_prompt_version: Optional[str]
    retry_count: int
