"""
metrics.py

Simulation engine that generates plausible email campaign metrics
for each variant using segment benchmarks and strategy modifiers.
Produces the synthetic "experiment results" that feed the Bayesian evaluator.
"""

import csv
import os
from pathlib import Path

import numpy as np

from src.graph.state import SimulationResult


# ── Segment benchmarks (also loadable from CSV) ─────────────────────

SEGMENT_BENCHMARKS = {
    "young_techies": {
        "avg_open_rate": 0.42,
        "avg_ctr": 0.24,
        "avg_unsubscribe_rate": 0.003,
        "std_dev_ctr": 0.05,
        "responsive_to_urgency": True,
        "responsive_to_data": True,
    },
    "enterprise_pros": {
        "avg_open_rate": 0.35,
        "avg_ctr": 0.17,
        "avg_unsubscribe_rate": 0.002,
        "std_dev_ctr": 0.04,
        "responsive_to_urgency": False,
        "responsive_to_data": True,
    },
    "small_biz_owners": {
        "avg_open_rate": 0.38,
        "avg_ctr": 0.20,
        "avg_unsubscribe_rate": 0.004,
        "std_dev_ctr": 0.06,
        "responsive_to_urgency": True,
        "responsive_to_data": False,
    },
    "general_audience": {
        "avg_open_rate": 0.28,
        "avg_ctr": 0.13,
        "avg_unsubscribe_rate": 0.005,
        "std_dev_ctr": 0.04,
        "responsive_to_urgency": False,
        "responsive_to_data": False,
    },
}

# Strategy modifiers: how much each strategy shifts CTR for each segment
STRATEGY_MODIFIERS = {
    ("young_techies", "benefit_led"): +0.03,
    ("young_techies", "feature_led"): +0.01,
    ("young_techies", "social_proof"): +0.01,
    ("enterprise_pros", "benefit_led"): -0.02,
    ("enterprise_pros", "feature_led"): +0.03,
    ("enterprise_pros", "social_proof"): +0.01,
    ("small_biz_owners", "benefit_led"): +0.02,
    ("small_biz_owners", "feature_led"): -0.01,
    ("small_biz_owners", "social_proof"): +0.02,
    ("general_audience", "benefit_led"): +0.01,
    ("general_audience", "feature_led"): +0.00,
    ("general_audience", "social_proof"): +0.01,
}


def load_benchmarks_from_csv(
    csv_path: str = "data/email_benchmarks.csv",
) -> dict:
    """Load benchmarks from CSV if available, else use hardcoded defaults."""
    path = Path(csv_path)
    if not path.exists():
        return SEGMENT_BENCHMARKS

    benchmarks = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seg = row["segment"]
            benchmarks[seg] = {
                "avg_open_rate": float(row["avg_open_rate"]),
                "avg_ctr": float(row["avg_ctr"]),
                "avg_unsubscribe_rate": float(row["avg_unsubscribe_rate"]),
                "std_dev_ctr": float(row["std_dev_ctr"]),
                "responsive_to_urgency": row["responsive_to_urgency"] == "True",
                "responsive_to_data": row["responsive_to_data"] == "True",
            }
    return benchmarks


def content_effect(
    content_score: float | None,
    weight: float | None = None,
) -> float:
    """
    Convert a 0–1 content grade into a CTR shift.

    0.5 is neutral. With the default weight of 0.10, a perfect email
    (1.0) adds +0.05 to the expected CTR and a very poor one (0.0)
    subtracts 0.05.
    """
    if content_score is None:
        return 0.0
    if weight is None:
        weight = float(os.getenv("CONTENT_WEIGHT", "0.10"))
    score = max(0.0, min(1.0, float(content_score)))
    return (score - 0.5) * weight


def simulate_variant(
    segment: str,
    strategy: str,
    n_sends: int = 500,
    benchmarks: dict | None = None,
    content_score: float | None = None,
    content_weight: float | None = None,
) -> SimulationResult:
    """
    Simulate email campaign metrics for a single variant.

    expected CTR = benchmark + strategy modifier + content effect.
    Draws a true CTR from Normal(expected, std_dev) for luck,
    then simulates individual send/click events via Binomial.
    """
    if benchmarks is None:
        benchmarks = SEGMENT_BENCHMARKS

    benchmark = benchmarks.get(segment, SEGMENT_BENCHMARKS["general_audience"])
    modifier = STRATEGY_MODIFIERS.get((segment, strategy), 0.0)
    effect = content_effect(content_score, content_weight)
    expected_ctr = benchmark["avg_ctr"] + modifier + effect

    true_ctr = float(np.clip(
        np.random.normal(
            loc=expected_ctr,
            scale=benchmark["std_dev_ctr"],
        ),
        0.01,
        0.60,
    ))

    clicks = int(np.random.binomial(n=n_sends, p=true_ctr))
    opens = int(np.random.binomial(
        n=n_sends,
        p=min(benchmark["avg_open_rate"] * 1.05, 0.99),
    ))
    unsubs = int(np.random.binomial(
        n=n_sends,
        p=benchmark["avg_unsubscribe_rate"],
    ))

    return SimulationResult(
        sends=n_sends,
        clicks=clicks,
        ctr=round(clicks / n_sends, 4),
        open_rate=round(opens / n_sends, 4),
        unsubscribe_rate=round(unsubs / n_sends, 5),
        expected_ctr=round(expected_ctr, 4),
        content_score=round(
            0.5 if content_score is None else float(content_score), 3
        ),
    )
