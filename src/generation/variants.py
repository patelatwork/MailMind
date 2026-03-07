"""
variants.py

Multi-variant generation orchestration. Calls the LLM three times
(once per strategy) and parses the structured output into EmailVariant dicts.
"""

import os
import re
import logging

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage

from src.graph.state import EmailVariant
from src.generation.templates import build_variant_prompt
from src.generation.personas import summarize_profile

logger = logging.getLogger(__name__)

# Strategy -> variant label mapping
VARIANT_STRATEGIES = {
    "A": {"strategy": "benefit_led", "tone": "casual"},
    "B": {"strategy": "feature_led", "tone": "informative"},
    "C": {"strategy": "social_proof", "tone": "trust_building"},
}


def parse_llm_response(text: str, strategy: str, tone: str) -> EmailVariant:
    """Parse the structured LLM response into an EmailVariant dict."""
    lines = text.strip()

    subject_match = re.search(r"Subject:\s*(.+?)(?:\n|$)", lines)
    cta_match = re.search(r"CTA:\s*(.+?)(?:\n|$)", lines)
    preview_match = re.search(r"Preview-text:\s*(.+?)(?:\n|$)", lines)

    # Body is everything between "Body:" and "CTA:"
    body_match = re.search(
        r"Body:\s*(.+?)(?=\nCTA:|\nPreview-text:|\Z)",
        lines,
        re.DOTALL,
    )

    return EmailVariant(
        subject=subject_match.group(1).strip() if subject_match else "Untitled",
        body=body_match.group(1).strip() if body_match else text,
        cta=cta_match.group(1).strip() if cta_match else "Learn More",
        preview_text=preview_match.group(1).strip() if preview_match else "",
        strategy=strategy,
        tone=tone,
    )


def generate_variants(
    segment: str,
    customer_profile: dict,
    campaign_goal: str,
    retry_count: int = 0,
) -> dict[str, EmailVariant]:
    """
    Generate three email variants using the Anthropic API.

    On retries, uses a lower temperature for more focused output.
    """
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    base_temp = 0.9
    retry_temp = 0.5
    temperature = retry_temp if retry_count > 0 else base_temp

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        max_output_tokens=2048,
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )

    profile_summary = summarize_profile(customer_profile)
    variants = {}

    for label, config in VARIANT_STRATEGIES.items():
        strategy = config["strategy"]
        tone = config["tone"]

        prompt_text = build_variant_prompt(
            segment=segment,
            strategy=strategy,
            profile_summary=profile_summary,
            campaign_goal=campaign_goal,
        )

        logger.info(
            "Generating variant %s (%s) for segment %s",
            label, strategy, segment,
        )

        response = llm.invoke([HumanMessage(content=prompt_text)])
        parsed = parse_llm_response(response.content, strategy, tone)
        variants[label] = parsed

    return variants
