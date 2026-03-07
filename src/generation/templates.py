"""
templates.py

Builds FewShotPromptTemplate objects per segment and strategy.
Loads examples from the evolving prompt library, sorts by historical CTR,
and constructs the full prompt string for LLM generation.
"""

import json
import os
from pathlib import Path

from langchain.prompts import FewShotPromptTemplate, PromptTemplate

from src.generation.personas import get_tone_guide


def load_few_shot_examples(segment: str) -> list[dict]:
    """Load the few-shot example library for a segment."""
    path = Path(f"data/few_shot_examples/{segment}.json")
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_variant_prompt(
    segment: str,
    strategy: str,
    profile_summary: str,
    campaign_goal: str,
) -> str:
    """
    Build a complete FewShotPromptTemplate string for one variant.

    Loads examples matching the strategy, sorted by historical CTR,
    and injects them as few-shot context for generation.
    """
    all_examples = load_few_shot_examples(segment)
    max_examples = int(os.getenv("MAX_FEW_SHOT_EXAMPLES_PER_SEGMENT", "5"))

    # Filter to matching strategy and sort by historical CTR
    strategy_examples = sorted(
        [e for e in all_examples if e.get("strategy") == strategy],
        key=lambda x: x.get("historical_ctr", 0),
        reverse=True,
    )[:max_examples]

    # If no strategy-specific examples, use all examples
    if not strategy_examples:
        strategy_examples = sorted(
            all_examples,
            key=lambda x: x.get("historical_ctr", 0),
            reverse=True,
        )[:max_examples]

    example_template = PromptTemplate(
        input_variables=["profile_summary", "subject", "body", "cta"],
        template=(
            "Customer: {profile_summary}\n"
            "Subject: {subject}\n"
            "Body: {body}\n"
            "CTA: {cta}\n"
        ),
    )

    tone_guide = get_tone_guide(segment, strategy)

    prompt = FewShotPromptTemplate(
        examples=strategy_examples,
        example_prompt=example_template,
        prefix=(
            f"You are writing a {strategy.replace('_', ' ')} marketing email "
            f"for the {segment.replace('_', ' ')} segment.\n"
            f"Tone guide: {tone_guide}\n\n"
            "Study these high-performing examples, then write a new email.\n"
        ),
        suffix=(
            "Now write a new email for this customer.\n"
            "Customer: {profile_summary}\n"
            "Campaign goal: {campaign_goal}\n\n"
            "Respond with exactly this format (no extra text):\n"
            "Subject: ...\n"
            "Body: ...\n"
            "CTA: ...\n"
            "Preview-text: ...\n"
        ),
        input_variables=["profile_summary", "campaign_goal"],
    )

    return prompt.format(
        profile_summary=profile_summary,
        campaign_goal=campaign_goal,
    )
