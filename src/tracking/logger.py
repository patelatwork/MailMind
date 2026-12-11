"""
logger.py

MLflow integration for campaign tracking. Logs parameters, metrics,
and email artifacts for every pipeline run. Provides full experiment
history for comparing performance across prompt versions and segments.
"""

import logging
import os
import tempfile
from pathlib import Path

import mlflow

logger = logging.getLogger(__name__)


class MLflowCampaignLogger:
    """Logs campaign run data to MLflow."""

    def __init__(self):
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlflow_runs/")
        experiment_name = os.getenv(
            "MLFLOW_EXPERIMENT_NAME", "mailmind_campaigns"
        )
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self._run = None

    def start_run(self, campaign_id: str, segment: str):
        """Start a new MLflow run for a campaign."""
        self._run = mlflow.start_run(run_name=campaign_id)
        mlflow.log_params({
            "campaign_id": campaign_id,
            "segment": segment,
            "model": os.getenv("GEMINI_MODEL", "gemini-2.0-flash-lite"),
            "num_variants": int(
                os.getenv("NUM_VARIANTS_PER_CAMPAIGN", "3")
            ),
            "bayesian_threshold": float(
                os.getenv("BAYESIAN_CONFIDENCE_THRESHOLD", "0.80")
            ),
            "n_simulated_sends": int(
                os.getenv("N_SIMULATED_SENDS", "500")
            ),
        })

    def log_generation(self, variants: dict, prompt_version: str):
        """Log generated email variants as artifacts."""
        mlflow.log_param("prompt_version", prompt_version)

        for name, variant in variants.items():
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".txt",
                prefix=f"variant_{name}_",
                delete=False,
            ) as f:
                f.write(f"Subject: {variant['subject']}\n\n")
                f.write(variant["body"])
                f.write(f"\n\nCTA: {variant['cta']}")
                f.write(f"\nPreview: {variant.get('preview_text', '')}")
                tmp_path = f.name

            mlflow.log_artifact(tmp_path)
            Path(tmp_path).unlink(missing_ok=True)

    def log_content_scores(self, scores: dict | None):
        """Log the 0–1 content grade of each variant."""
        mlflow.log_param(
            "content_scorer", os.getenv("CONTENT_SCORER", "hybrid")
        )
        mlflow.log_param(
            "content_weight", float(os.getenv("CONTENT_WEIGHT", "0.10"))
        )
        for name, s in (scores or {}).items():
            metrics = {f"variant_{name}_content_score": s["final"]}
            if s.get("heuristic") is not None:
                metrics[f"variant_{name}_content_heuristic"] = s["heuristic"]
            if s.get("llm") is not None:
                metrics[f"variant_{name}_content_llm"] = s["llm"]
            mlflow.log_metrics(metrics)

    def log_simulation(self, results: dict):
        """Log simulation metrics for each variant."""
        for name, r in results.items():
            mlflow.log_metrics({
                f"variant_{name}_ctr": r["ctr"],
                f"variant_{name}_open_rate": r["open_rate"],
                f"variant_{name}_sends": r["sends"],
                f"variant_{name}_clicks": r["clicks"],
                f"variant_{name}_expected_ctr": r.get("expected_ctr", 0.0),
            })

    def log_evaluation(
        self, win_probs: dict, winner: str, confidence: float
    ):
        """Log Bayesian evaluation results."""
        metrics = {"winner_confidence": confidence}
        for name, prob in win_probs.items():
            metrics[f"prob_{name}_wins"] = prob
        mlflow.log_metrics(metrics)
        mlflow.log_param("winner_variant", winner)

    def log_evolution(self, new_version: str, example_count: int):
        """Log prompt evolution metadata."""
        mlflow.log_params({
            "new_prompt_version": new_version,
            "total_examples_in_lib": example_count,
        })
        mlflow.log_metric("prompt_library_size", example_count)

    def end_run(self):
        """End the current MLflow run."""
        if self._run:
            mlflow.end_run()
            self._run = None
