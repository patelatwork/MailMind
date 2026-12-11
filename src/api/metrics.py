"""
metrics.py

Prometheus metrics definitions for the MailMind API.
Imported by routes.py to record per-request observability data,
and exposed at /metrics by main.py via prometheus_client.
"""

from prometheus_client import Counter, Histogram, Gauge

CAMPAIGNS_TOTAL = Counter(
    "mailmind_campaigns_total",
    "Total number of campaigns processed",
    ["segment"],
)

CAMPAIGN_CTR = Histogram(
    "mailmind_campaign_winner_ctr",
    "Simulated CTR of the winning variant per campaign",
    ["segment"],
    buckets=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50],
)

BAYESIAN_CONFIDENCE = Histogram(
    "mailmind_bayesian_confidence",
    "Bayesian win confidence for the declared winner",
    ["segment"],
    buckets=[0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.0],
)

CONTENT_SCORE = Histogram(
    "mailmind_winner_content_score",
    "Content score (0-1) of the winning variant per campaign",
    ["segment"],
    buckets=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

PROMPT_VERSION = Gauge(
    "mailmind_prompt_version",
    "Current prompt library version number per segment",
    ["segment"],
)

PIPELINE_LATENCY = Histogram(
    "mailmind_pipeline_duration_seconds",
    "End-to-end pipeline latency in seconds",
    ["segment"],
    buckets=[1, 5, 10, 20, 30, 60, 90, 120],
)

PIPELINE_ERRORS = Counter(
    "mailmind_pipeline_errors_total",
    "Total number of pipeline errors",
)
