"""
simulate_node.py

Node 3 in the LangGraph pipeline. Takes generated email variants
and simulates what would happen if each were sent to a real audience,
using segment benchmarks, strategy-specific modifiers, and the
content score that the score node gave each variant's text.
"""

import os

from src.graph.state import CampaignState
from src.simulation.metrics import simulate_variant, load_benchmarks_from_csv


def simulate_node(state: CampaignState) -> dict:
    """Simulate campaign metrics for each variant."""
    segment = state["segment"]
    variants = state["variants"]
    n_sends = int(os.getenv("N_SIMULATED_SENDS", "500"))

    content_scores = state.get("content_scores") or {}

    benchmarks = load_benchmarks_from_csv()

    simulation_results = {}
    for variant_name, variant in variants.items():
        score = content_scores.get(variant_name)
        result = simulate_variant(
            segment=segment,
            strategy=variant["strategy"],
            n_sends=n_sends,
            benchmarks=benchmarks,
            content_score=score["final"] if score else None,
        )
        simulation_results[variant_name] = result

    return {"simulation_results": simulation_results}
