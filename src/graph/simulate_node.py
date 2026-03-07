"""
simulate_node.py

Node 3 in the LangGraph pipeline. Takes generated email variants
and simulates what would happen if each were sent to a real audience,
using segment benchmarks and strategy-specific modifiers.
"""

import os

from src.graph.state import CampaignState
from src.simulation.metrics import simulate_variant, load_benchmarks_from_csv


def simulate_node(state: CampaignState) -> dict:
    """Simulate campaign metrics for each variant."""
    segment = state["segment"]
    variants = state["variants"]
    n_sends = int(os.getenv("N_SIMULATED_SENDS", "500"))

    benchmarks = load_benchmarks_from_csv()

    simulation_results = {}
    for variant_name, variant in variants.items():
        result = simulate_variant(
            segment=segment,
            strategy=variant["strategy"],
            n_sends=n_sends,
            benchmarks=benchmarks,
        )
        simulation_results[variant_name] = result

    return {"simulation_results": simulation_results}
