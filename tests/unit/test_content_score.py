"""
Tests for content scoring: the email text must change the simulated CTR.

Run with:  pytest tests/unit/test_content_score.py
"""

import numpy as np

from src.scoring import content_score as cs
from src.simulation.metrics import (
    SEGMENT_BENCHMARKS,
    content_effect,
    simulate_variant,
)

CTO = {
    "customer_id": "CUST_TEST01",
    "name": "Test Person",
    "age": 45,
    "job_title": "CTO",
    "company_size": 1200,
    "interests": "security|compliance|cloud-infrastructure",
}

GOOD_ENTERPRISE_EMAIL = {
    "subject": "How Fortune 500 teams cut audit time by 40%",
    "body": (
        "Dear colleague,\n\n"
        "As CTO of a 1200-person organization, you are accountable for "
        "security and compliance across an increasingly complex cloud "
        "infrastructure. Our platform consolidates audit evidence, access "
        "reviews and policy monitoring into a single, verifiable workflow.\n\n"
        "Organizations comparable to yours have reported:\n"
        "1. A 40% reduction in quarterly audit preparation time\n"
        "2. Continuous SOC 2 and ISO 27001 control monitoring\n"
        "3. Native integration with existing identity providers\n\n"
        "The VP of Engineering at a Fortune 500 manufacturer described the "
        "deployment as predictable, well documented and measurably "
        "beneficial to their governance programme. We would welcome the "
        "opportunity to walk your architecture team through a structured "
        "technical evaluation tailored to your environment.\n\n"
        "Regards,\nThe Platform Team"
    ),
    "cta": "Schedule a Technical Review",
    "preview_text": "Measured results from peer organizations.",
    "strategy": "feature_led",
    "tone": "informative",
}

BAD_EMAIL = {
    "subject": "AMAZING DEAL!!! ACT NOW",
    "body": "Hey! Hurry, this ends today! Don't miss it!",
    "cta": "Click here",
    "preview_text": "",
    "strategy": "feature_led",
    "tone": "informative",
}


# ── Heuristic scorer ─────────────────────────────────────────────────

def test_good_email_beats_bad_email():
    good, good_notes = cs.heuristic_score(
        GOOD_ENTERPRISE_EMAIL, "enterprise_pros", CTO, SEGMENT_BENCHMARKS
    )
    bad, bad_notes = cs.heuristic_score(
        BAD_EMAIL, "enterprise_pros", CTO, SEGMENT_BENCHMARKS
    )
    assert good >= 0.75, (good, good_notes)
    assert bad <= 0.30, (bad, bad_notes)
    assert any("spammy" in n for n in bad_notes)
    assert any("generic call to action" in n for n in bad_notes)


def test_scores_are_between_zero_and_one():
    for email in (GOOD_ENTERPRISE_EMAIL, BAD_EMAIL, {}):
        for segment in SEGMENT_BENCHMARKS:
            score, _ = cs.heuristic_score(email, segment, CTO, SEGMENT_BENCHMARKS)
            assert 0.0 <= score <= 1.0


def test_unparsed_email_scores_low():
    # What variants.py produces when the LLM ignores the output format
    broken = {"subject": "Untitled", "body": "", "cta": "Learn More"}
    score, notes = cs.heuristic_score(
        broken, "general_audience", CTO, SEGMENT_BENCHMARKS
    )
    assert score < 0.4, (score, notes)


def test_urgency_helps_urgency_segment_but_hurts_enterprise():
    email = {
        "subject": "Your free trial ends today",
        "body": "Start now and see results this week. " * 12,
        "cta": "Start Free Trial",
    }
    owner = {"job_title": "Founder", "company_size": 10, "interests": ""}
    _, ent_notes = cs.heuristic_score(
        email, "enterprise_pros", owner, SEGMENT_BENCHMARKS
    )
    assert any("urgency" in n for n in ent_notes)

    fit_biz = cs._score_persuasion_fit(
        email["body"], "small_biz_owners", SEGMENT_BENCHMARKS, []
    )
    fit_ent = cs._score_persuasion_fit(
        email["body"], "enterprise_pros", SEGMENT_BENCHMARKS, []
    )
    assert fit_biz > fit_ent


def test_personalization_detects_profile_terms():
    notes: list[str] = []
    hit = cs._score_personalization(
        "Built for CTOs who care about security", CTO, notes
    )
    miss = cs._score_personalization("A great product for everyone", CTO, notes)
    assert hit > miss


def test_formality_targets_follow_persona_levels():
    targets = cs.formality_targets()
    assert targets["low"] < targets["medium"] < targets["high"]


# ── LLM judge parsing (no network) ───────────────────────────────────

def test_parse_judge_response_handles_code_fences():
    text = '```json\n{"A": {"score": 10, "reason": "great"}, "B": {"score": 1}}\n```'
    parsed = cs.parse_judge_response(text, ["A", "B"])
    assert parsed == {"A": (1.0, "great"), "B": (0.0, "")}


def test_parse_judge_response_rejects_missing_label():
    assert cs.parse_judge_response('{"A": {"score": 5}}', ["A", "B"]) is None
    assert cs.parse_judge_response("not json at all", ["A"]) is None


def test_hybrid_falls_back_to_heuristic_when_llm_fails():
    original = cs.llm_scores
    cs.llm_scores = lambda *a, **k: None
    try:
        scores = cs.score_variants(
            "enterprise_pros", CTO, "upgrade",
            {"A": GOOD_ENTERPRISE_EMAIL, "B": BAD_EMAIL},
            benchmarks=SEGMENT_BENCHMARKS, mode="hybrid",
        )
    finally:
        cs.llm_scores = original
    assert scores["A"]["llm"] is None
    assert scores["A"]["final"] == scores["A"]["heuristic"]
    assert scores["A"]["final"] > scores["B"]["final"]


def test_hybrid_blends_llm_and_heuristic():
    original = cs.llm_scores
    cs.llm_scores = lambda *a, **k: {"A": (1.0, "clear"), "B": (0.0, "spam")}
    try:
        scores = cs.score_variants(
            "enterprise_pros", CTO, "upgrade",
            {"A": GOOD_ENTERPRISE_EMAIL, "B": BAD_EMAIL},
            benchmarks=SEGMENT_BENCHMARKS, mode="hybrid",
        )
    finally:
        cs.llm_scores = original
    a = scores["A"]
    assert a["llm"] == 1.0
    assert abs(a["final"] - round(0.5 * 1.0 + 0.5 * a["heuristic"], 3)) < 1e-9
    assert a["notes"][0] == "judge: clear"


def test_off_mode_is_neutral():
    scores = cs.score_variants(
        "enterprise_pros", CTO, "upgrade",
        {"A": GOOD_ENTERPRISE_EMAIL, "B": BAD_EMAIL}, mode="off",
    )
    assert scores["A"]["final"] == scores["B"]["final"] == 0.5


# ── Simulation: the score must move the CTR ──────────────────────────

def test_content_effect_math():
    assert content_effect(0.5, 0.10) == 0.0
    assert abs(content_effect(1.0, 0.10) - 0.05) < 1e-12
    assert abs(content_effect(0.0, 0.10) + 0.05) < 1e-12
    assert content_effect(None, 0.10) == 0.0


def test_better_text_gets_more_clicks_on_average():
    np.random.seed(0)
    runs = 2000

    def mean_ctr(score):
        return np.mean([
            simulate_variant(
                "enterprise_pros", "feature_led", 500,
                SEGMENT_BENCHMARKS, content_score=score, content_weight=0.10,
            )["ctr"]
            for _ in range(runs)
        ])

    good, neutral, bad = mean_ctr(0.9), mean_ctr(0.5), mean_ctr(0.1)
    assert good > neutral > bad
    # 0.9 vs 0.1 at weight 0.10 should be about 8 CTR points apart
    assert 0.06 < good - bad < 0.10, (good, bad)


def test_expected_ctr_is_reported():
    r = simulate_variant(
        "enterprise_pros", "feature_led", 500, SEGMENT_BENCHMARKS,
        content_score=1.0, content_weight=0.10,
    )
    # 0.17 benchmark + 0.03 feature_led + 0.05 perfect content
    assert abs(r["expected_ctr"] - 0.25) < 1e-9
    assert r["content_score"] == 1.0
