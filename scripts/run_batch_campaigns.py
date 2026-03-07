"""
run_batch_campaigns.py

Runs the MailMind pipeline across a slice of the synthetic CRM dataset.
Writes results to outputs/campaign_results.csv and logs every run to MLflow.

Usage:
    python scripts/run_batch_campaigns.py --n 50 --segment young_techies
    python scripts/run_batch_campaigns.py --n 20 --random_seed 99
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph.runner import load_customer, run_campaign  # noqa: E402

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_PATH = Path("outputs/campaign_results.csv")
OUTPUT_FIELDS = [
    "campaign_id", "customer_id", "segment", "winner",
    "confidence", "winner_ctr", "prompt_version",
    "new_prompt_version", "examples_updated", "retries",
    "winner_subject", "winner_strategy",
]


def load_customers(segment_filter: str | None = None,
                   n: int = 100,
                   random_seed: int = 42) -> list[dict]:
    """Load customers from synthetic_crm.csv, optionally filtered by segment."""
    import random
    random.seed(random_seed)

    crm_path = Path("data/synthetic_crm.csv")
    if not crm_path.exists():
        logger.error("CRM file not found: %s", crm_path)
        sys.exit(1)

    rows = []
    with open(crm_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if segment_filter and row.get("true_segment") != segment_filter:
                continue
            rows.append(row)

    random.shuffle(rows)
    return rows[:n]


def run_batch(customers: list[dict],
              campaign_goal: str = "general_engagement",
              delay_seconds: float = 2.0) -> list[dict]:
    """
    Run the pipeline for each customer, collecting results.

    delay_seconds: pause between LLM calls to respect rate limits.
    """
    results = []
    total = len(customers)

    for i, raw_customer in enumerate(customers, 1):
        customer_id = raw_customer["customer_id"]
        logger.info("[%d/%d] Processing customer %s", i, total, customer_id)

        customer = load_customer(customer_id)
        if customer is None:
            logger.warning("Skipping %s — not found in CRM", customer_id)
            continue

        try:
            state = run_campaign(customer, campaign_goal=campaign_goal)
            winner = state["winner"]
            winner_email = state["variants"][winner]

            result = {
                "campaign_id": state["campaign_id"],
                "customer_id": customer_id,
                "segment": state["segment"],
                "winner": winner,
                "confidence": round(state["confidence"], 4),
                "winner_ctr": round(
                    state["simulation_results"][winner]["ctr"], 4
                ),
                "prompt_version": state["prompt_version"],
                "new_prompt_version": state.get(
                    "new_prompt_version", state["prompt_version"]
                ),
                "examples_updated": state.get("examples_updated", False),
                "retries": state.get("retry_count", 0),
                "winner_subject": winner_email["subject"],
                "winner_strategy": winner_email["strategy"],
            }
            results.append(result)

        except Exception as e:
            logger.error("Pipeline failed for %s: %s", customer_id, e)
            results.append({
                "campaign_id": "ERROR",
                "customer_id": customer_id,
                "segment": raw_customer.get("true_segment", "unknown"),
                "winner": "ERROR",
                "confidence": 0.0,
                "winner_ctr": 0.0,
                "prompt_version": "N/A",
                "new_prompt_version": "N/A",
                "examples_updated": False,
                "retries": 0,
                "winner_subject": str(e)[:80],
                "winner_strategy": "N/A",
            })

        if i < total:
            time.sleep(delay_seconds)

    return results


def write_results(results: list[dict]) -> None:
    """Append results to outputs/campaign_results.csv."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = OUTPUT_PATH.exists()

    with open(OUTPUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerows(results)

    logger.info("Results written to %s (%d rows)", OUTPUT_PATH, len(results))


def print_summary(results: list[dict]) -> None:
    """Print a quick per-segment summary."""
    from collections import defaultdict
    seg_stats: dict[str, list] = defaultdict(list)
    for r in results:
        if r["winner"] != "ERROR":
            seg_stats[r["segment"]].append(r)

    print("\n" + "=" * 60)
    print("BATCH RUN SUMMARY")
    print("=" * 60)
    for seg, rows in sorted(seg_stats.items()):
        avg_conf = sum(r["confidence"] for r in rows) / len(rows)
        avg_ctr = sum(r["winner_ctr"] for r in rows) / len(rows)
        strategies = [r["winner_strategy"] for r in rows]
        top_strategy = max(set(strategies), key=strategies.count)
        print(f"{seg} ({len(rows)} campaigns)")
        print(f"  Avg confidence: {avg_conf:.2%}")
        print(f"  Avg winner CTR: {avg_ctr:.4f}")
        print(f"  Top strategy:   {top_strategy}")
    errors = sum(1 for r in results if r["winner"] == "ERROR")
    if errors:
        print(f"\n  Errors: {errors}")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Run MailMind pipeline across a batch of CRM customers."
    )
    parser.add_argument("--n", type=int, default=20,
                        help="Number of customers to process (default: 20)")
    parser.add_argument("--segment", type=str, default=None,
                        help="Filter to a specific segment")
    parser.add_argument("--campaign_goal", type=str,
                        default="general_engagement")
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--delay", type=float, default=2.0,
                        help="Seconds between LLM calls (rate limit buffer)")
    args = parser.parse_args()

    customers = load_customers(
        segment_filter=args.segment,
        n=args.n,
        random_seed=args.random_seed,
    )
    logger.info("Loaded %d customers to process", len(customers))

    results = run_batch(customers, args.campaign_goal, args.delay)
    write_results(results)
    print_summary(results)


if __name__ == "__main__":
    main()
