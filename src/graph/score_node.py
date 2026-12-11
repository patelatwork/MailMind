"""
score_node.py

Node between generate and simulate. Grades the text of each email
variant (subject, body, CTA) so the simulation can reward well-written,
well-targeted emails instead of judging them only by strategy label.
"""

import logging

from src.graph.state import CampaignState
from src.scoring.content_score import score_variants, scorer_mode

logger = logging.getLogger(__name__)


def score_node(state: CampaignState) -> dict:
    """Give every variant a 0–1 content score."""
    mode = scorer_mode()
    scores = score_variants(
        segment=state["segment"],
        customer_profile=state["customer_profile"],
        campaign_goal=state.get("campaign_goal", "general_engagement"),
        variants=state["variants"],
        mode=mode,
    )

    for label, s in scores.items():
        logger.info(
            "Variant %s content score %.2f (heuristic=%s, llm=%s, mode=%s)",
            label, s["final"],
            "-" if s["heuristic"] is None else f"{s['heuristic']:.2f}",
            "-" if s["llm"] is None else f"{s['llm']:.2f}",
            mode,
        )

    return {"content_scores": scores}
