"""
generate_node.py

Node 2 in the LangGraph pipeline. Generates three email variants
using LangChain's FewShotPromptTemplate conditioned on the customer's
segment. Each variant uses a distinct rhetorical strategy.
"""

import json
import logging
from pathlib import Path

from src.graph.state import CampaignState
from src.generation.variants import generate_variants

logger = logging.getLogger(__name__)


def _get_prompt_version(segment: str) -> str:
    """Read current prompt version from the few-shot library size."""
    path = Path(f"data/few_shot_examples/{segment}.json")
    if not path.exists():
        return "v1"
    with open(path, "r", encoding="utf-8") as f:
        examples = json.load(f)
    # Version = number of unique campaign IDs seen + 1
    campaign_ids = {e.get("campaign_id", "") for e in examples}
    seed_ids = {cid for cid in campaign_ids if cid.startswith("SEED_")}
    evolved_ids = campaign_ids - seed_ids
    return f"v{len(evolved_ids) + 1}"


def generate_node(state: CampaignState) -> dict:
    """Generate three email variants for the customer's segment."""
    segment = state["segment"]
    customer_profile = state["customer_profile"]
    campaign_goal = state.get("campaign_goal", "general_engagement")
    retry_count = state.get("retry_count", 0)

    logger.info(
        "Generating variants for segment=%s, retry=%d",
        segment, retry_count,
    )

    variants = generate_variants(
        segment=segment,
        customer_profile=customer_profile,
        campaign_goal=campaign_goal,
        retry_count=retry_count,
    )

    prompt_version = _get_prompt_version(segment)

    return {
        "variants": variants,
        "prompt_version": prompt_version,
    }
