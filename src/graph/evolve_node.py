"""
evolve_node.py

Node 5 in the LangGraph pipeline. Appends the winning email variant
to the segment's few-shot example library, sorts by historical CTR,
and trims to the top N examples. This closes the self-improvement loop.
"""

import json
import os
import logging
from pathlib import Path

from src.graph.state import CampaignState
from src.generation.personas import summarize_profile

logger = logging.getLogger(__name__)


def evolve_node(state: CampaignState) -> dict:
    """Add winning email to the prompt library and bump version."""
    segment = state["segment"]
    winner_key = state["winner"]
    winner_email = state["variants"][winner_key]
    winner_ctr = state["simulation_results"][winner_key]["ctr"]
    winner_score = (state.get("content_scores") or {}).get(winner_key)
    prompt_ver = state.get("prompt_version", "v1")

    library_path = Path(f"data/few_shot_examples/{segment}.json")

    if library_path.exists():
        with open(library_path, "r", encoding="utf-8") as f:
            library = json.load(f)
    else:
        library = []

    new_example = {
        "profile_summary": summarize_profile(state["customer_profile"]),
        "subject": winner_email["subject"],
        "body": winner_email["body"],
        "cta": winner_email["cta"],
        "strategy": winner_email["strategy"],
        "historical_ctr": winner_ctr,
        "content_score": winner_score["final"] if winner_score else None,
        "campaign_id": state["campaign_id"],
        "prompt_version": prompt_ver,
    }

    library.append(new_example)

    max_examples = int(os.getenv("MAX_FEW_SHOT_EXAMPLES_PER_SEGMENT", "5"))
    library = sorted(
        library,
        key=lambda x: x.get("historical_ctr", 0),
        reverse=True,
    )[:max_examples]

    with open(library_path, "w", encoding="utf-8") as f:
        json.dump(library, f, indent=2)

    version_num = int(prompt_ver.replace("v", "")) + 1
    new_version = f"v{version_num}"

    logger.info(
        "Evolved %s library: %d examples, version %s -> %s",
        segment, len(library), prompt_ver, new_version,
    )

    return {
        "examples_updated": True,
        "new_prompt_version": new_version,
    }
