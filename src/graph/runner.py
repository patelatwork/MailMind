"""
runner.py

Assembles the LangGraph pipeline and provides the entry point for
running campaigns. Wires all six nodes with conditional retry routing
and integrates MLflow tracking.

Usage:
    python -m src.graph.runner --customer_id CUST_A3F9B2
"""

import argparse
import csv
import json
import logging
import os
import sys
import uuid

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

from src.graph.state import CampaignState
from src.graph.segment_node import segment_node
from src.graph.generate_node import generate_node
from src.graph.score_node import score_node
from src.graph.simulate_node import simulate_node
from src.graph.evaluate_node import evaluate_node
from src.graph.evolve_node import evolve_node
from src.tracking.logger import MLflowCampaignLogger

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ── Conditional routing ──────────────────────────────────────────────

def route_after_evaluate(state: CampaignState) -> str:
    """Decide whether to evolve (accept winner) or retry generation."""
    threshold = float(os.getenv("BAYESIAN_CONFIDENCE_THRESHOLD", "0.80"))
    max_retries = int(os.getenv("MAX_GENERATION_RETRIES", "2"))

    if state.get("confidence", 0) >= threshold:
        return "evolve"
    elif state.get("retry_count", 0) < max_retries:
        logger.info(
            "Confidence %.2f < %.2f, retrying (attempt %d/%d)",
            state["confidence"], threshold,
            state["retry_count"], max_retries,
        )
        return "generate"
    else:
        logger.info(
            "Max retries reached, accepting winner at confidence %.2f",
            state["confidence"],
        )
        return "evolve"


# ── Graph assembly ───────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """Assemble the six-node LangGraph pipeline."""
    graph = StateGraph(CampaignState)

    # Node names must not collide with CampaignState keys
    graph.add_node("classify", segment_node)
    graph.add_node("generate", generate_node)
    graph.add_node("score", score_node)
    graph.add_node("simulate", simulate_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("evolve", evolve_node)

    graph.set_entry_point("classify")
    graph.add_edge("classify", "generate")
    graph.add_edge("generate", "score")
    graph.add_edge("score", "simulate")
    graph.add_edge("simulate", "evaluate")
    graph.add_edge("evolve", END)

    graph.add_conditional_edges("evaluate", route_after_evaluate)

    return graph.compile()


# ── Customer loading ─────────────────────────────────────────────────

def load_customer(customer_id: str) -> dict | None:
    """Load a customer profile from synthetic_crm.csv by ID."""
    csv_path = "data/synthetic_crm.csv"
    if not os.path.exists(csv_path):
        logger.error("CRM file not found: %s", csv_path)
        return None

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["customer_id"] == customer_id:
                # Convert numeric fields
                row["age"] = int(row["age"])
                row["company_size"] = int(row["company_size"])
                row["avg_order_value"] = float(row["avg_order_value"])
                row["email_open_rate_history"] = float(
                    row["email_open_rate_history"]
                )
                row["click_through_rate_history"] = float(
                    row["click_through_rate_history"]
                )
                row["last_purchase_days_ago"] = int(
                    row["last_purchase_days_ago"]
                )
                row["account_tenure_days"] = int(row["account_tenure_days"])
                row["unsubscribe_risk"] = float(row["unsubscribe_risk"])
                return row

    logger.error("Customer %s not found in CRM", customer_id)
    return None


# ── Pipeline execution ───────────────────────────────────────────────

def run_campaign(
    customer_profile: dict,
    campaign_goal: str = "general_engagement",
    campaign_id: str | None = None,
) -> CampaignState:
    """
    Run the full pipeline for a single customer.

    Returns the final CampaignState with winner, confidence, and variants.
    """
    if campaign_id is None:
        campaign_id = f"CAMP_{uuid.uuid4().hex[:6].upper()}"

    initial_state = CampaignState(
        customer_profile=customer_profile,
        campaign_id=campaign_id,
        campaign_goal=campaign_goal,
        segment=None,
        variants=None,
        prompt_version=None,
        content_scores=None,
        simulation_results=None,
        winner=None,
        confidence=None,
        examples_updated=None,
        new_prompt_version=None,
        retry_count=0,
    )

    # MLflow tracking
    mlflow_logger = MLflowCampaignLogger()
    graph = build_graph()

    logger.info("Starting campaign %s", campaign_id)
    final_state = graph.invoke(initial_state)

    # Log everything to MLflow
    try:
        mlflow_logger.start_run(campaign_id, final_state["segment"])
        mlflow_logger.log_generation(
            final_state["variants"], final_state["prompt_version"]
        )
        mlflow_logger.log_content_scores(final_state.get("content_scores"))
        mlflow_logger.log_simulation(final_state["simulation_results"])

        # Compute win probabilities for logging
        from src.simulation.bayesian import BayesianABTester
        tester = BayesianABTester()
        variants_data = {
            name: {"sends": r["sends"], "clicks": r["clicks"]}
            for name, r in final_state["simulation_results"].items()
        }
        eval_result = tester.compare(variants_data)
        mlflow_logger.log_evaluation(
            eval_result["win_probabilities"],
            final_state["winner"],
            final_state["confidence"],
        )

        if final_state.get("examples_updated"):
            lib_path = f"data/few_shot_examples/{final_state['segment']}.json"
            with open(lib_path, "r") as f:
                lib = json.load(f)
            mlflow_logger.log_evolution(
                final_state["new_prompt_version"], len(lib)
            )
    except Exception as e:
        logger.warning("MLflow logging failed: %s", e)
    finally:
        mlflow_logger.end_run()

    # Print summary
    print("\n" + "=" * 60)
    print(f"Campaign: {campaign_id}")
    print(f"Segment:  {final_state['segment']}")
    print(f"Winner:   Variant {final_state['winner']} "
          f"(confidence: {final_state['confidence']:.2%})")
    print(f"Prompt:   {final_state['prompt_version']} -> "
          f"{final_state.get('new_prompt_version', 'N/A')}")
    print("-" * 60)

    winner_email = final_state["variants"][final_state["winner"]]
    print(f"Subject:  {winner_email['subject']}")
    print(f"CTA:      {winner_email['cta']}")
    print(f"Strategy: {winner_email['strategy']}")
    print("-" * 60)

    scores = final_state.get("content_scores") or {}
    for name, r in final_state["simulation_results"].items():
        marker = " <-- WINNER" if name == final_state["winner"] else ""
        print(f"  Variant {name}: content={r['content_score']:.2f}, "
              f"expected CTR={r['expected_ctr']:.4f}, "
              f"CTR={r['ctr']:.4f}, "
              f"clicks={r['clicks']}/{r['sends']}{marker}")
        for note in (scores.get(name) or {}).get("notes", [])[:3]:
            print(f"      - {note}")

    print("=" * 60 + "\n")

    return final_state


# ── CLI entry point ──────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run MailMind campaign pipeline for a customer."
    )
    parser.add_argument(
        "--customer_id",
        required=True,
        help="Customer ID from synthetic_crm.csv",
    )
    parser.add_argument(
        "--campaign_goal",
        default="general_engagement",
        help="Campaign goal string (e.g., upgrade_to_enterprise)",
    )
    args = parser.parse_args()

    customer = load_customer(args.customer_id)
    if customer is None:
        print(f"Error: Customer {args.customer_id} not found.")
        sys.exit(1)

    print(f"Customer: {customer['name']}, {customer['age']}, "
          f"{customer['job_title']}")
    print(f"Goal: {args.campaign_goal}")

    run_campaign(customer, args.campaign_goal)


if __name__ == "__main__":
    main()
