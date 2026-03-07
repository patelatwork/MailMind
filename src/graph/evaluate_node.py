"""
evaluate_node.py

Node 4 in the LangGraph pipeline. Runs Bayesian A/B testing on the
simulation results and decides whether to declare a winner or
route back to the generate node for another attempt.
"""

import os

from src.graph.state import CampaignState
from src.simulation.bayesian import BayesianABTester


def evaluate_node(state: CampaignState) -> dict:
    """Evaluate variants via Bayesian comparison and decide next step."""
    simulation_results = state["simulation_results"]
    n_samples = int(os.getenv("BAYESIAN_N_SAMPLES", "50000"))
    threshold = float(os.getenv("BAYESIAN_CONFIDENCE_THRESHOLD", "0.80"))

    tester = BayesianABTester()

    variants_data = {
        name: {"sends": r["sends"], "clicks": r["clicks"]}
        for name, r in simulation_results.items()
    }

    result = tester.compare(variants_data, n_samples=n_samples)

    confidence = result["confidence"]
    winner = result["winner"]

    retry_count = state.get("retry_count", 0)

    # If confidence is below threshold and we haven't exhausted retries,
    # increment retry_count (the conditional edge in runner.py will
    # route back to generate)
    if confidence < threshold and retry_count < int(
        os.getenv("MAX_GENERATION_RETRIES", "2")
    ):
        return {
            "winner": winner,
            "confidence": confidence,
            "retry_count": retry_count + 1,
        }

    return {
        "winner": winner,
        "confidence": confidence,
    }
