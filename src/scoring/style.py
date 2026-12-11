"""
style.py

Small text-style measurements shared by the Enron extraction script
(scripts/extract_enron_styles.py) and the content scorer
(src/scoring/content_score.py). Keeping one copy means the formality
of a generated email is measured exactly the way the Enron reference
data was measured.
"""

import re


def detect_greeting_style(body: str) -> str:
    """Detect the greeting style from the beginning of the email body."""
    first_line = body.split("\n")[0].strip().lower() if body else ""
    formal = ["dear ", "good morning", "good afternoon", "good evening"]
    casual = ["hi ", "hey ", "hello ", "howdy", "what's up", "sup "]
    if any(first_line.startswith(g) for g in formal):
        return "formal"
    if any(first_line.startswith(g) for g in casual):
        return "casual"
    return "none"


def detect_closing_style(body: str) -> str:
    """Detect the closing/sign-off from the end of the email body."""
    lines = [l.strip() for l in body.strip().split("\n") if l.strip()]
    if not lines:
        return "none"
    last_lines = " ".join(lines[-3:]).lower()
    if "regards" in last_lines:
        return "Regards"
    if "best" in last_lines:
        return "Best"
    if "thanks" in last_lines or "thank you" in last_lines:
        return "Thanks"
    if "sincerely" in last_lines:
        return "Sincerely"
    if "cheers" in last_lines:
        return "Cheers"
    return "none"


def compute_formality_score(body: str) -> float:
    """
    Estimate formality on a 0.0–1.0 scale.
    Based on: contractions (informal), long words (formal),
    punctuation density, greeting/closing presence.
    """
    if not body:
        return 0.5
    words = body.split()
    if not words:
        return 0.5

    score = 0.5
    # Contractions lower formality
    contractions = re.findall(r"\b\w+'\w+\b", body)
    contraction_ratio = len(contractions) / max(len(words), 1)
    score -= contraction_ratio * 2.0

    # Long words increase formality
    long_words = [w for w in words if len(w) > 8]
    long_ratio = len(long_words) / max(len(words), 1)
    score += long_ratio * 1.5

    # Exclamation marks lower formality
    excl_count = body.count("!")
    score -= min(excl_count * 0.05, 0.2)

    # Formal greeting/closing boost
    if detect_greeting_style(body) == "formal":
        score += 0.15
    if detect_closing_style(body) in ("Regards", "Sincerely"):
        score += 0.1

    return round(max(0.0, min(1.0, score)), 2)
