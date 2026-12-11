"""
content_score.py

Grades the actual text of each email variant, so that what an email
says (and not only its strategy label) changes its simulated click rate.

Every variant gets a content score from 0.0 (poor) to 1.0 (excellent).
The simulate node turns it into a click-rate shift:

    content_effect = (content_score - 0.5) * CONTENT_WEIGHT

so 0.5 is neutral, and with the default weight of 0.10 a perfect email
gains +5 points of CTR and a very poor one loses 5.

Two scorers, chosen with the CONTENT_SCORER environment variable:

    heuristic  Free, instant, deterministic rules, tuned per segment:
               subject line, body length, formality fit (calibrated on
               the Enron corpus), call to action, personalization, and
               whether urgency and numbers suit the segment.
    llm        One Gemini call grades all variants against a rubric.
    hybrid     Average of both (default). Falls back to heuristic alone
               if the LLM call fails.
    off        Every variant gets 0.5, which reproduces the old behaviour.
"""

import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

from src.generation.personas import get_persona, summarize_profile
from src.graph.state import ContentScore
from src.scoring.style import compute_formality_score
from src.simulation.metrics import load_benchmarks_from_csv

logger = logging.getLogger(__name__)

VALID_MODES = {"hybrid", "heuristic", "llm", "off"}


# ── Segment style expectations ───────────────────────────────────────

# Ideal body length in words, per segment (from the tone guides in
# personas.py: e.g. general_audience "keep it under 150 words").
BODY_WORD_RANGE = {
    "young_techies": (50, 150),
    "enterprise_pros": (90, 220),
    "small_biz_owners": (60, 170),
    "general_audience": (40, 150),
}

# Which percentile of Enron formality each persona formality level maps to.
FORMALITY_PERCENTILE = {"low": 10, "medium": 50, "high": 75}

# Used if data/enron_style_samples.json is missing (values measured
# from the 10,000-email extract).
DEFAULT_FORMALITY_TARGETS = {"low": 0.51, "medium": 0.66, "high": 0.75}

HEURISTIC_WEIGHTS = {
    "subject": 0.20,
    "length": 0.15,
    "formality": 0.20,
    "cta": 0.15,
    "personalization": 0.15,
    "persuasion_fit": 0.15,
}

SPAM_WORDS = [
    "act now", "100% free", "guaranteed", "risk-free", "no cost",
    "winner", "click here", "buy now", "limited time only", "$$$",
    "once in a lifetime", "amazing deal",
]

URGENCY_PATTERN = re.compile(
    r"\b(today|now|tonight|limited|ends|ending|last chance|hurry|deadline|"
    r"this week|before it'?s gone|don'?t miss|only \d+ (?:days?|spots?|seats?))\b",
    re.IGNORECASE,
)

# Concrete numbers: percentages, multipliers, money, counts like "3,000"
DATA_PATTERN = re.compile(
    r"\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?x\b|\$\s?\d|\b\d{1,3}(?:,\d{3})+\b|\b\d{2,}\b"
)

CTA_VERBS = {
    "start", "get", "book", "try", "see", "join", "download", "claim",
    "schedule", "explore", "request", "upgrade", "watch", "read", "sign",
    "grab", "unlock", "reserve", "discover", "compare", "talk", "chat",
    "activate", "build", "ship", "create", "register", "view",
}

WEAK_CTAS = {"learn more", "click here", "submit", "more", "here", "go"}


@lru_cache(maxsize=1)
def formality_targets(
    path: str = "data/enron_style_samples.json",
) -> dict[str, float]:
    """
    Turn the Enron style data into a formality target per level.

    "low" = the 10th percentile of real Enron business emails,
    "medium" = the median, "high" = the 75th percentile.
    """
    p = Path(path)
    if not p.exists():
        return dict(DEFAULT_FORMALITY_TARGETS)
    try:
        with open(p, "r", encoding="utf-8") as f:
            samples = json.load(f)
        values = sorted(
            float(s["formality_score"]) for s in samples
            if "formality_score" in s
        )
        if not values:
            return dict(DEFAULT_FORMALITY_TARGETS)
    except (OSError, ValueError, TypeError, KeyError) as e:
        logger.warning("Could not read Enron style data (%s); using defaults", e)
        return dict(DEFAULT_FORMALITY_TARGETS)

    def pct(q: int) -> float:
        idx = min(len(values) - 1, round(q / 100 * (len(values) - 1)))
        return round(values[idx], 2)

    return {level: pct(q) for level, q in FORMALITY_PERCENTILE.items()}


# ── Heuristic scorer ─────────────────────────────────────────────────

def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def _score_subject(subject: str, notes: list[str]) -> float:
    s = subject.strip()
    if not s or s == "Untitled":
        notes.append("no usable subject line")
        return 0.0

    n = len(s.split())
    if 3 <= n <= 9:
        score = 1.0
    elif n <= 12:
        score = 0.6
        notes.append(f"subject length {n} words (ideal 3–9)")
    else:
        score = 0.3
        notes.append(f"subject too long ({n} words)")

    words = [w for w in re.findall(r"[A-Za-z]+", s) if len(w) > 1]
    caps = [w for w in words if w.isupper() and len(w) > 3]
    if words and len(caps) / len(words) > 0.3:
        score -= 0.3
        notes.append("subject shouts in capitals")
    if s.count("!") > 1:
        score -= 0.2
        notes.append("too many exclamation marks in subject")
    if any(w in s.lower() for w in SPAM_WORDS):
        score -= 0.3
        notes.append("spammy wording in subject")
    return _clip(score)


def _score_length(body: str, segment: str, notes: list[str]) -> float:
    lo, hi = BODY_WORD_RANGE.get(segment, BODY_WORD_RANGE["general_audience"])
    n = len(body.split())
    if lo <= n <= hi:
        return 1.0
    if n < lo:
        notes.append(f"body short ({n} words, ideal {lo}–{hi})")
        return _clip(n / lo)
    notes.append(f"body long ({n} words, ideal {lo}–{hi})")
    return _clip(hi / n)


def _score_formality(body: str, segment: str, notes: list[str]) -> float:
    level = get_persona(segment).get("formality", "medium")
    target = formality_targets().get(level, 0.66)
    actual = compute_formality_score(body)

    # One-sided at the extremes: a "high" segment (enterprise) is never
    # put off by extra formality, a "low" segment (young techies) never
    # by extra casualness. "medium" segments are checked both ways.
    if level == "high":
        diff = max(0.0, target - actual)
    elif level == "low":
        diff = max(0.0, actual - target)
    else:
        diff = abs(actual - target)

    if diff > 0.15:
        direction = "too formal" if actual > target else "too casual"
        notes.append(
            f"{direction} for segment (formality {actual:.2f}, "
            f"target {target:.2f})"
        )
    return _clip(1.0 - diff / 0.30)


def _score_cta(cta: str, notes: list[str]) -> float:
    c = cta.strip().rstrip(".!").strip()
    if not c:
        notes.append("no call to action")
        return 0.0
    low = c.lower()
    if low in WEAK_CTAS:
        notes.append(f"generic call to action ('{c}')")
        return 0.4

    n = len(c.split())
    score = 1.0 if 2 <= n <= 5 else 0.6
    if not (2 <= n <= 5):
        notes.append(f"call to action is {n} words (ideal 2–5)")
    first = re.sub(r"[^a-z]", "", low.split()[0]) if low.split() else ""
    if first not in CTA_VERBS:
        score -= 0.3
        notes.append("call to action doesn't start with an action verb")
    return _clip(score)


def _profile_terms(profile: dict) -> set[str]:
    """Words from the customer profile worth echoing back in the email."""
    terms: set[str] = set()

    title = str(profile.get("job_title", "")).lower()
    for w in re.findall(r"[a-z]+", title):
        if len(w) > 3 and w not in {"head", "chief", "senior", "director"}:
            terms.add(w)
    for short in ("cto", "ceo", "vp", "sre", "qa"):
        if re.search(rf"\b{short}\b", title):
            terms.add(short)

    raw = profile.get("interests", [])
    interests = raw.split("|") if isinstance(raw, str) else list(raw)
    for interest in interests:
        interest = interest.strip().lower()
        if not interest:
            continue
        terms.add(interest)
        for part in re.split(r"[-/ ]", interest):
            if len(part) > 3 or part in {"ai", "ml", "seo", "ux"}:
                terms.add(part)
    return terms


def _score_personalization(
    text: str, profile: dict, notes: list[str]
) -> float:
    low = text.lower()
    hits = {
        t for t in _profile_terms(profile)
        if re.search(rf"(?<![a-z]){re.escape(t)}(?![a-z])", low)
    }
    size = profile.get("company_size")
    if size and re.search(rf"\b{int(size)}\b", low):
        hits.add("company size")

    if not hits:
        notes.append("nothing specific to this customer")
        return 0.3
    if len(hits) == 1:
        return 0.7
    return 1.0


def _score_persuasion_fit(
    text: str, segment: str, benchmarks: dict, notes: list[str]
) -> float:
    """Reward urgency/numbers only for segments that respond to them."""
    bench = benchmarks.get(segment, benchmarks.get("general_audience", {}))
    likes_urgency = bool(bench.get("responsive_to_urgency", False))
    likes_data = bool(bench.get("responsive_to_data", False))

    has_urgency = bool(URGENCY_PATTERN.search(text))
    has_data = bool(DATA_PATTERN.search(text))

    score = 0.5
    if likes_data:
        if has_data:
            score += 0.25
        else:
            score -= 0.1
            notes.append("no concrete numbers for a data-driven segment")
    if likes_urgency:
        if has_urgency:
            score += 0.25
    else:
        if has_urgency:
            score -= 0.25
            notes.append("urgency pressure this segment dislikes")
        else:
            score += 0.15
    return _clip(score)


def heuristic_score(
    variant: dict,
    segment: str,
    customer_profile: dict,
    benchmarks: Optional[dict] = None,
) -> tuple[float, list[str]]:
    """Rule-based grade of one email. Returns (score 0–1, notes)."""
    if benchmarks is None:
        benchmarks = load_benchmarks_from_csv()

    subject = variant.get("subject", "") or ""
    body = variant.get("body", "") or ""
    cta = variant.get("cta", "") or ""
    full_text = f"{subject}\n{body}\n{cta}"

    notes: list[str] = []
    parts = {
        "subject": _score_subject(subject, notes),
        "length": _score_length(body, segment, notes),
        "formality": _score_formality(body, segment, notes),
        "cta": _score_cta(cta, notes),
        "personalization": _score_personalization(
            full_text, customer_profile, notes
        ),
        "persuasion_fit": _score_persuasion_fit(
            full_text, segment, benchmarks, notes
        ),
    }
    score = sum(HEURISTIC_WEIGHTS[k] * v for k, v in parts.items())
    return round(_clip(score), 3), notes


# ── LLM judge ────────────────────────────────────────────────────────

JUDGE_PROMPT = """You are a strict, experienced email marketing reviewer.
Grade each email below on how likely THIS customer is to click its call to action.

Audience segment: {segment}
Segment description: {persona}
Customer: {profile_summary}
Campaign goal: {campaign_goal}

Rubric (equal weight):
1. Relevance to this specific customer and their role
2. Subject line: would they open it?
3. Clarity and length: easy to read, no filler
4. Call to action: clear, specific, low friction
5. Trust: no hype, spammy wording or unbelievable claims

Score each email from 1 (very unlikely to click) to 10 (very likely).
Use the full range and do not give every email the same score.

{emails}

Respond with only JSON, no other text, in exactly this shape:
{{{json_shape}}}"""


def _response_text(content) -> str:
    """LangChain message content can be a string or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p.get("text", "") if isinstance(p, dict) else str(p)
            for p in content
        )
    return str(content)


def parse_judge_response(
    text: str, labels: list[str]
) -> Optional[dict[str, tuple[float, str]]]:
    """
    Parse the judge's JSON into {label: (score 0–1, reason)}.
    Returns None if any label is missing or unreadable.
    """
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

    result = {}
    for label in labels:
        entry = data.get(label)
        if isinstance(entry, (int, float)):
            raw, reason = float(entry), ""
        elif isinstance(entry, dict) and "score" in entry:
            try:
                raw = float(entry["score"])
            except (TypeError, ValueError):
                return None
            reason = str(entry.get("reason", "")).strip()
        else:
            return None
        raw = max(1.0, min(10.0, raw))
        result[label] = (round((raw - 1.0) / 9.0, 3), reason)
    return result


def llm_scores(
    segment: str,
    customer_profile: dict,
    campaign_goal: str,
    variants: dict,
) -> Optional[dict[str, tuple[float, str]]]:
    """Ask Gemini to grade all variants in one call. None on failure."""
    labels = list(variants.keys())
    emails = "\n\n".join(
        f"--- Email {label} ---\n"
        f"Subject: {v.get('subject', '')}\n"
        f"Body: {v.get('body', '')}\n"
        f"CTA: {v.get('cta', '')}"
        for label, v in variants.items()
    )
    json_shape = ", ".join(
        f'"{label}": {{"score": <1-10>, "reason": "<one short sentence>"}}'
        for label in labels
    )
    prompt = JUDGE_PROMPT.format(
        segment=segment.replace("_", " "),
        persona=get_persona(segment)["description"],
        profile_summary=summarize_profile(customer_profile),
        campaign_goal=campaign_goal,
        emails=emails,
        json_shape=json_shape,
    )

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain.schema import HumanMessage

        llm = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
            temperature=0.0,
            max_output_tokens=1024,
            google_api_key=os.getenv("GEMINI_API_KEY"),
        )
        response = llm.invoke([HumanMessage(content=prompt)])
    except Exception as e:  # network, quota, missing key, ...
        logger.warning("LLM content judge failed: %s", e)
        return None

    parsed = parse_judge_response(_response_text(response.content), labels)
    if parsed is None:
        logger.warning("LLM content judge returned unreadable output")
    return parsed


# ── Public entry point ───────────────────────────────────────────────

def scorer_mode() -> str:
    mode = os.getenv("CONTENT_SCORER", "hybrid").strip().lower()
    if mode not in VALID_MODES:
        logger.warning("Unknown CONTENT_SCORER=%r, using 'hybrid'", mode)
        return "hybrid"
    return mode


def score_variants(
    segment: str,
    customer_profile: dict,
    campaign_goal: str,
    variants: dict,
    benchmarks: Optional[dict] = None,
    mode: Optional[str] = None,
) -> dict[str, ContentScore]:
    """Grade every variant. Returns {label: ContentScore}."""
    mode = mode or scorer_mode()

    if mode == "off":
        return {
            label: ContentScore(
                heuristic=None, llm=None, final=0.5,
                notes=["content scoring disabled"],
            )
            for label in variants
        }

    if benchmarks is None:
        benchmarks = load_benchmarks_from_csv()

    heuristic = {}
    if mode in ("heuristic", "hybrid", "llm"):
        # Computed even in "llm" mode as the fallback if the call fails.
        heuristic = {
            label: heuristic_score(v, segment, customer_profile, benchmarks)
            for label, v in variants.items()
        }

    judged = None
    if mode in ("llm", "hybrid"):
        judged = llm_scores(segment, customer_profile, campaign_goal, variants)

    llm_weight = float(os.getenv("CONTENT_LLM_WEIGHT", "0.5"))
    llm_weight = max(0.0, min(1.0, llm_weight))

    results: dict[str, ContentScore] = {}
    for label in variants:
        h_score, notes = heuristic[label]
        notes = list(notes)
        l_score = None

        if judged is not None:
            l_score, reason = judged[label]
            if reason:
                notes.insert(0, f"judge: {reason}")

        if l_score is None:
            final = h_score
            if mode in ("llm", "hybrid"):
                notes.append("LLM judge unavailable; heuristic score only")
        elif mode == "llm":
            final = l_score
        else:  # hybrid
            final = llm_weight * l_score + (1 - llm_weight) * h_score

        results[label] = ContentScore(
            heuristic=h_score,
            llm=l_score,
            final=round(final, 3),
            notes=notes,
        )
    return results
