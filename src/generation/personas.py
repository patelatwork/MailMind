"""
personas.py

Maps segments to persona descriptions and tone guides. Used by
the template builder to condition LLM generation on segment-appropriate
style and messaging strategy.
"""

SEGMENT_PERSONAS = {
    "young_techies": {
        "description": (
            "Tech-savvy professionals aged 22-32 who value speed, "
            "innovation, and developer experience. They respond to "
            "casual, punchy copy with technical credibility."
        ),
        "formality": "low",
        "urgency_response": "high",
    },
    "enterprise_pros": {
        "description": (
            "Senior technical leaders aged 36-54 at large organizations. "
            "They value data-backed claims, risk reduction, and ROI. "
            "They expect formal, structured communication."
        ),
        "formality": "high",
        "urgency_response": "low",
    },
    "small_biz_owners": {
        "description": (
            "Business owners aged 30-55 running companies with 2-50 people. "
            "They care about cost-effectiveness, simplicity, and quick wins. "
            "They respond to friendly, practical messaging."
        ),
        "formality": "medium",
        "urgency_response": "medium",
    },
    "general_audience": {
        "description": (
            "Mixed professionals aged 25-65 across various roles and industries. "
            "They respond to clear, straightforward value propositions "
            "without heavy jargon or aggressive urgency."
        ),
        "formality": "medium",
        "urgency_response": "low",
    },
}

# Per-segment, per-strategy tone instructions
TONE_GUIDE = {
    "young_techies": {
        "benefit_led": (
            "Casual and punchy. Lead with the outcome they care about. "
            "Use urgency without being salesy. Short sentences. "
            "Speak like a fellow developer, not a marketer."
        ),
        "feature_led": (
            "Informative but not boring. Use numbered lists. "
            "Include specific metrics. Technical credibility matters. "
            "Don't oversimplify — they'll notice."
        ),
        "social_proof": (
            "Community-driven. Mention real numbers (users, teams). "
            "Use direct quotes. Frame joining as 'being part of something.' "
            "Keep it authentic — no corporate testimonial voice."
        ),
    },
    "enterprise_pros": {
        "benefit_led": (
            "Professional and measured. Lead with risk reduction or "
            "efficiency gains. Cite percentages. Avoid hype. "
            "Offer a structured next step like a technical review."
        ),
        "feature_led": (
            "Structured and thorough. Use numbered capability lists. "
            "Mention compliance, security, and integration. "
            "Offer downloadable specs — they share these internally."
        ),
        "social_proof": (
            "Peer-validated. Reference Fortune 500 or named companies. "
            "Use titled quotes (VP of X, CTO of Y). "
            "Offer reference calls — enterprise buyers verify claims."
        ),
    },
    "small_biz_owners": {
        "benefit_led": (
            "Friendly and direct. Lead with a pain point they feel daily. "
            "Mention ROI timeline ('see results in 2 weeks'). "
            "Offer a free trial — they need to try before committing."
        ),
        "feature_led": (
            "Practical and no-nonsense. List what they get for the price. "
            "Emphasize 'no per-seat charges' or 'flat rate.' "
            "Compare against what they're doing manually now."
        ),
        "social_proof": (
            "Relatable stories from similar-sized businesses. "
            "Use first names and specific outcomes. "
            "Frame it as 'small teams getting big results.'"
        ),
    },
    "general_audience": {
        "benefit_led": (
            "Clear and approachable. Lead with a universal productivity gain. "
            "Avoid jargon. Keep it under 150 words. "
            "One clear benefit, one clear CTA."
        ),
        "feature_led": (
            "Simple comparison format. '5 things X does that Y can't.' "
            "Use familiar reference points (spreadsheets, email). "
            "Don't assume technical knowledge."
        ),
        "social_proof": (
            "Broad community appeal. Use large round numbers. "
            "Mix industry types in quotes. "
            "Frame as 'join the movement' rather than specific ROI."
        ),
    },
}


def get_persona(segment: str) -> dict:
    """Get persona config for a segment."""
    return SEGMENT_PERSONAS.get(segment, SEGMENT_PERSONAS["general_audience"])


def get_tone_guide(segment: str, strategy: str) -> str:
    """Get tone instructions for a segment + strategy combination."""
    seg_tones = TONE_GUIDE.get(segment, TONE_GUIDE["general_audience"])
    return seg_tones.get(strategy, seg_tones["benefit_led"])


def summarize_profile(profile: dict) -> str:
    """Create a one-line profile summary for prompt injection."""
    age = profile.get("age", "unknown age")
    title = profile.get("job_title", "professional")
    company = profile.get("company_size", "unknown")

    raw_interests = profile.get("interests", [])
    if isinstance(raw_interests, str):
        interests = [i.strip() for i in raw_interests.split("|")]
    else:
        interests = list(raw_interests)

    interest_str = ", ".join(interests[:3]) if interests else "general topics"

    return (
        f"{age}-year-old {title} at a {company}-person company, "
        f"interested in {interest_str}."
    )
