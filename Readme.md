# MailMind: Adaptive AI Email Campaign Optimizer

An intelligent, self-improving email marketing system that generates personalized email variants per customer segment, runs simulated Bayesian A/B tests, and iteratively evolves its own generation strategy based on campaign performance. Every component from data ingestion to live monitoring is production-grade and fully observable.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Datasets](#datasets)
  - [Enron Email Dataset](#enron-email-dataset)
  - [Synthetic CRM Profiles](#synthetic-crm-profiles)
  - [Email Marketing Benchmark Metrics](#email-marketing-benchmark-metrics)
- [Full Pipeline Walkthrough](#full-pipeline-walkthrough)
- [System Components](#system-components)
  - [LangGraph Orchestration](#langgraph-orchestration)
  - [Node 1: Customer Segmentation](#node-1-customer-segmentation)
  - [Node 2: Variant Generation](#node-2-variant-generation)
  - [Content Scoring](#content-scoring)
  - [Node 3: Simulation](#node-3-simulation)
  - [Node 4: Evaluation and Bayesian AB Testing](#node-4-evaluation-and-bayesian-ab-testing)
  - [Node 5: Prompt Evolution](#node-5-prompt-evolution)
- [MLOps Stack](#mlops-stack)
  - [MLflow: Experiment Tracking](#mlflow-experiment-tracking)
  - [DVC: Data Version Control](#dvc-data-version-control)
  - [FastAPI: REST Interface](#fastapi-rest-interface)
  - [Docker: Containerization](#docker-containerization)
  - [GitHub Actions: CI/CD](#github-actions-cicd)
  - [Prometheus and Grafana: Observability](#prometheus-and-grafana-observability)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [Running Experiments](#running-experiments)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Email marketing performance degrades when the same copy is sent to every customer. A 24-year-old developer, a 45-year-old enterprise CTO, and a 62-year-old small business owner respond to fundamentally different tones, structures, and calls to action. Sending the same email to all three does not just underperform — it signals that the sender does not know who they are talking to.

MailMind addresses this by combining persona-conditioned generation with a closed feedback loop:

1. Classify each customer into a behavioral segment based on their CRM profile
2. Generate three stylistically distinct email variants using LangChain few-shot prompts conditioned on segment-specific winning examples
3. Simulate A/B test metrics including CTR, open rate, and unsubscribe rate using Bayesian Beta distribution sampling seeded by real published benchmarks
4. Select a winner per segment using Monte Carlo probability comparison with a configurable confidence threshold
5. Feed the winning variant back into the prompt library so future generation for that segment improves automatically

The result is a system that gets measurably better at writing emails for each customer segment over successive campaigns, without any manual prompt engineering after initial setup.

---

## Architecture

```
Customer CRM Profile (POST /api/v1/generate-email)
        |
        v
+--------------------------------------------------------------------+
|                        LANGGRAPH PIPELINE                          |
|                                                                    |
|  [1] SEGMENT NODE                                                  |
|       Reads age, job title, company size, interests.               |
|       Assigns customer to one of four behavioral segments.         |
|          |                                                         |
|          v                                                         |
|  [2] GENERATE NODE                                                 |
|       Loads FewShotPromptTemplate for the assigned segment.        |
|       Calls Gemini API three times, one per variant strategy:      |
|       benefit-led (A), feature-led (B), social proof-led (C).      |
|          |                                                         |
|          v                                                         |
|  [2b] SCORE NODE                                                   |
|       Grades each email's actual text 0-1: rule-based checks       |
|       (subject, length, formality, CTA, personalization) plus      |
|       an optional Gemini judge.                                    |
|          |                                                         |
|          v                                                         |
|  [3] SIMULATE NODE                                                 |
|       Expected CTR = segment benchmark + strategy modifier         |
|       + content effect. Adds random variation, then simulates      |
|       500 sends with binomial draws.                               |
|          |                                                         |
|          v                                                         |
|  [4] EVALUATE NODE                                                 |
|       Runs 50,000-sample Monte Carlo comparison across variants.   |
|       Declares winner if P(best variant) exceeds threshold.        |
|       Routes back to GENERATE if confidence is insufficient.       |
|          |                                                         |
|          v                                                         |
|  [5] EVOLVE NODE                                                   |
|       Appends winning email to segment's few-shot example          |
|       library. Trims to top N by historical CTR. Bumps version.    |
+--------------------------------------------------------------------+
        |
        v
+-------------+    +------------------------+    +--------------------+
|  FastAPI    |    |  MLflow Experiment     |    |  Prometheus        |
|  REST API   |    |  Tracking              |    |  + Grafana         |
|             |    |  Logs params, metrics, |    |  Live CTR,         |
|  Returns    |    |  and email artifacts   |    |  win rates,        |
|  winner     |    |  for every run.        |    |  latency, prompt   |
|  email JSON |    |                        |    |  version trends.   |
+-------------+    +------------------------+    +--------------------+
```

---

## Project Structure

```
mailmind/
|
|-- data/
|   |-- raw/
|   |   `-- Enrol/
|   |       `-- emails.csv             # Enron emails CSV used by style extraction
|   |-- synthetic_crm.csv               # 800 generated customer profiles
|   |-- email_benchmarks.csv            # Segment-level CTR and open rate baselines
|   |-- enron_style_samples.json        # Style features extracted from Enron corpus
|   `-- few_shot_examples/              # Evolving prompt libraries per segment
|       |-- young_techies.json
|       |-- enterprise_pros.json
|       |-- small_biz_owners.json
|       `-- general_audience.json
|
|-- src/
|   |-- graph/                          # LangGraph node definitions
|   |   |-- state.py                    # CampaignState TypedDict schema
|   |   |-- runner.py                   # Graph assembly and invocation
|   |   |-- segment_node.py
|   |   |-- generate_node.py
|   |   |-- simulate_node.py
|   |   |-- evaluate_node.py
|   |   `-- evolve_node.py
|   |
|   |-- generation/                     # LangChain prompt logic
|   |   |-- templates.py                # FewShotPromptTemplate builders per segment
|   |   |-- personas.py                 # Segment-to-persona and tone mappings
|   |   `-- variants.py                 # Multi-variant generation orchestration
|   |
|   |-- simulation/                     # Bayesian A/B testing engine
|   |   |-- bayesian.py                 # Beta distribution sampling and comparison
|   |   `-- metrics.py                  # CTR, open rate, unsubscribe simulation
|   |
|   |-- tracking/                       # MLflow integration
|   |   `-- logger.py                   # Per-node logging helpers
|   |
|   `-- api/                            # FastAPI application
|       |-- main.py
|       |-- routes.py
|       `-- schemas.py                  # Pydantic request and response models
|
|-- scripts/
|   |-- generate_crm.py                 # Produces synthetic_crm.csv
|   |-- generate_benchmarks.py          # Produces email_benchmarks.csv
|   |-- extract_enron_styles.py         # Processes Enron CSV into style JSON
|   |-- run_batch_campaigns.py          # Runs pipeline across full CRM dataset
|   `-- generate_segment_report.py      # Produces per-segment HTML performance report
|
|-- tests/
|   |-- unit/
|   |   |-- test_segment_node.py
|   |   |-- test_generate_node.py
|   |   |-- test_simulate_node.py
|   |   |-- test_evaluate_node.py
|   |   `-- test_evolve_node.py
|   |-- integration/
|   |   `-- test_full_pipeline.py
|   |-- quality/
|   |   |-- test_email_structure.py
|   |   `-- test_simulation_ranges.py
|   `-- fixtures/                       # Pre-recorded LLM responses for mock testing
|
|-- docker/
|   |-- Dockerfile
|   `-- docker-compose.yml
|
|-- monitoring/
|   |-- prometheus.yml
|   `-- grafana_dashboard.json
|
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|
|-- outputs/
|   |-- campaign_results.csv
|   `-- reports/
|
|-- dvc.yaml
|-- dvc.lock
|-- params.yaml
|-- mlflow_runs/
|-- requirements.txt
`-- .env.example
```

---

## Datasets

### Enron Email Dataset

**What it is:**
The Enron Email Dataset contains approximately 500,000 real internal business emails from Enron Corporation employees, released during a US federal investigation in 2001. It is one of the largest publicly available collections of real workplace email communication and is widely used in NLP research.

**Where to get it:**

```
Homepage:  https://www.cs.cmu.edu/~enron/
Download:  https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz
Size:      423 MB compressed, approximately 1.7 GB uncompressed
Format:    MailMind input expects a CSV file with a `message` column containing raw RFC-style emails
```

After preparing a CSV with a `message` column, place it at `data/raw/Enrol/emails.csv` before running `scripts/extract_enron_styles.py`.

**What one CSV row's `message` value looks like:**

```
From: phillip.allen@enron.com
To: tim.belden@enron.com
Date: Mon, 14 May 2001 16:39:00 -0700
Subject: Re: Hello

Here is the updated schedule for next week.
Please review and let me know if you have any concerns.

Thanks,
Phillip
```

**How MailMind uses this dataset:**

The actual email content is not used — it is about energy trading and is entirely irrelevant to marketing. The dataset is mined purely for writing style patterns. The extraction script parses each email and produces a feature record covering sentence length, formality score, greeting and closing style, subject line type, and paragraph structure:

```python
{
  "subject_line_length":   4,        # word count
  "subject_line_type":     "action", # question / statement / action / curiosity
  "greeting_style":        "none",   # formal / casual / none
  "closing_style":         "Thanks", # Thanks / Best / Regards / none
  "avg_sentence_length":   12.4,     # words per sentence
  "paragraph_count":       2,
  "total_word_count":      89,
  "formality_score":       0.62,     # 0.0 = very casual, 1.0 = very formal
  "uses_bullet_points":    False,
  "has_explicit_cta":      True,
  "tone_label":            "professional"
}
```

These features serve two purposes. First, they establish statistical distributions of what natural business email writing looks like, which are used by the email quality validator to check whether generated emails fall within plausible structural ranges. Second, they inform the initial seed examples in each segment's few-shot prompt library, grounding the model's output in real human communication patterns rather than generic AI writing.

**Extraction script usage:**

```bash
python scripts/extract_enron_styles.py \
  --input_file data/raw/Enrol/emails.csv \
  --output data/enron_style_samples.json \
  --max_emails 10000 \
  --min_word_count 30
```

---

### Synthetic CRM Profiles

**Why synthetic:**
Real CRM data is proprietary and cannot be released publicly. The schema and generation logic are based on the field structures of commercial CRM platforms such as HubSpot and Salesforce. Generating synthetic data that mirrors real statistical distributions is standard practice in applied ML projects.

**What one record looks like:**

```python
{
  "customer_id":                "CUST_A3F9B2",
  "name":                       "Priya Nair",
  "age":                        29,
  "gender":                     "female",
  "location":                   "Bangalore, India",
  "job_title":                  "Frontend Developer",
  "company_size":               150,
  "interests":                  ["open-source", "AI/ML", "UI/UX"],
  "purchase_history":           ["Pro Plan 2023", "Analytics Add-on 2024"],
  "avg_order_value":            89.50,
  "email_open_rate_history":    0.42,
  "click_through_rate_history": 0.19,
  "last_purchase_days_ago":     34,
  "account_tenure_days":        410,
  "preferred_email_time":       "morning",
  "unsubscribe_risk":           0.08,
  "true_segment":               "young_techies"
}
```

**Generation script usage:**

```bash
python scripts/generate_crm.py --n_per_segment 200 --seed 42
# Produces data/synthetic_crm.csv with 800 records across 4 segments
```

The four segments are generated with statistically distinct attribute ranges so the segmentation node has meaningful signal to classify against:

| Segment           | Age Range | Company Size  | Formality Response | Urgency Response |
|-------------------|-----------|---------------|-------------------|-----------------|
| young_techies     | 22 to 32  | 10 to 500     | Low               | High            |
| enterprise_pros   | 36 to 54  | 200 to 10000  | High              | Low             |
| small_biz_owners  | 30 to 55  | 2 to 50       | Medium            | Medium          |
| general_audience  | 25 to 65  | Any           | Medium            | Low             |

---

### Email Marketing Benchmark Metrics

**Where the numbers come from:**

The baseline CTR and open rate values used to parameterize the simulation are derived from publicly available industry benchmark reports. Primary sources include the Mailchimp Email Benchmarks report (mailchimp.com/resources/email-marketing-benchmarks), the Campaign Monitor Industry Benchmarks guide, and the Klaviyo Email Benchmark Report. All figures are adapted for the software and SaaS vertical.

**How they are encoded:**

```python
SEGMENT_BENCHMARKS = {
  "young_techies": {
    "avg_open_rate":         0.42,
    "avg_ctr":               0.24,
    "avg_unsubscribe_rate":  0.003,
    "std_dev_ctr":           0.05,
    "responsive_to_urgency": True,
    "responsive_to_data":    True,
  },
  "enterprise_pros": {
    "avg_open_rate":         0.35,
    "avg_ctr":               0.17,
    "avg_unsubscribe_rate":  0.002,
    "std_dev_ctr":           0.04,
    "responsive_to_urgency": False,
    "responsive_to_data":    True,
  },
  "small_biz_owners": {
    "avg_open_rate":         0.38,
    "avg_ctr":               0.20,
    "avg_unsubscribe_rate":  0.004,
    "std_dev_ctr":           0.06,
    "responsive_to_urgency": True,
    "responsive_to_data":    False,
  },
  "general_audience": {
    "avg_open_rate":         0.28,
    "avg_ctr":               0.13,
    "avg_unsubscribe_rate":  0.005,
    "std_dev_ctr":           0.04,
    "responsive_to_urgency": False,
    "responsive_to_data":    False,
  }
}
```

The `std_dev_ctr` field is critical: it controls the width of the Beta distribution used in simulation. A higher value means the simulator produces more variable results, which forces the Bayesian evaluator to accumulate more evidence before declaring a confident winner.

---

## Full Pipeline Walkthrough

The following traces what happens from the moment an API request arrives to the moment a winning email is returned.

```
POST /api/v1/generate-email  { customer profile JSON }
        |
        v
[FastAPI]
  Validates request schema via Pydantic.
  Assigns a unique campaign_id (e.g. CAMP_0089).
  Initializes CampaignState TypedDict with customer profile.
        |
        v
[LangGraph] graph.invoke(initial_state)
        |
        +---> NODE 1: SEGMENT
        |       Input:  customer_profile dict
        |       Action: Evaluates age, job_title, company_size, interests
        |               against rule-based classifier logic.
        |       Output: state.segment = "young_techies"
        |
        +---> NODE 2: GENERATE
        |       Input:  state.segment, state.customer_profile
        |       Action: Loads few_shot_examples/young_techies.json.
        |               Builds FewShotPromptTemplate with top N examples
        |               sorted by historical CTR.
        |               Calls Gemini API three times in parallel,
        |               each with a different system prompt strategy:
        |                 Variant A: benefit-led, casual, urgency-driven
        |                 Variant B: feature-led, informative, data-backed
        |                 Variant C: social proof-led, trust-building
        |       Output: state.variants = { A: {...}, B: {...}, C: {...} }
        |               state.prompt_version = "v4"
        |
        +---> NODE 3: SIMULATE
        |       Input:  state.variants, SEGMENT_BENCHMARKS["young_techies"]
        |       Action: For each variant, samples a true CTR from
        |               Normal(avg_ctr + strategy_modifier, std_dev).
        |               Simulates 500 binary send/click events via Binomial.
        |               Records sends, clicks, observed_ctr, open_rate.
        |       Output: state.simulation_results = {
        |                 A: { sends: 500, clicks: 128, ctr: 0.256 },
        |                 B: { sends: 500, clicks:  96, ctr: 0.192 },
        |                 C: { sends: 500, clicks: 108, ctr: 0.216 }
        |               }
        |
        +---> NODE 4: EVALUATE
        |       Input:  state.simulation_results
        |       Action: Updates Beta posterior for each variant:
        |                 A -> Beta(129, 373)
        |                 B -> Beta(97,  405)
        |                 C -> Beta(109, 393)
        |               Draws 50,000 samples from each posterior.
        |               Counts fraction of draws where each variant wins.
        |               P(A wins) = 0.87, P(B) = 0.06, P(C) = 0.07
        |               0.87 exceeds the 0.80 threshold, proceed.
        |               If below threshold and retries < 2, route back
        |               to NODE 2 with a lower-temperature prompt.
        |       Output: state.winner = "A", state.confidence = 0.87
        |
        +---> NODE 5: EVOLVE
                Input:  state.winner, state.variants, state.segment
                Action: Appends Variant A email as a new few-shot example
                        to few_shot_examples/young_techies.json.
                        Sorts library by historical_ctr descending.
                        Trims to MAX_FEW_SHOT_EXAMPLES_PER_SEGMENT.
                        Increments prompt version to "v5".
                Output: state.examples_updated = True
                        state.new_prompt_version = "v5"
        |
        v
[MLflow Logger]
  Logs all parameters, simulation metrics, win probabilities,
  and variant email text as artifacts for this campaign run.
  Runs in background so it does not block the API response.
        |
        v
[Prometheus]
  Increments campaigns_total counter for segment "young_techies".
  Records campaign_ctr histogram observation of 0.256.
  Records pipeline_duration_seconds observation.
        |
        v
[FastAPI]
  Assembles JSON response from final state.
  Returns winning email to the caller.
```

---

## System Components

### LangGraph Orchestration

LangGraph is a framework for defining stateful AI workflows as directed graphs. Each node is a Python function that reads from and writes to a shared `CampaignState` TypedDict. Unlike a plain sequential script, LangGraph provides typed shared state across all nodes, conditional routing for retry logic when Bayesian confidence is insufficient, graph visualization output as a project deliverable, async support for parallel LLM calls in the generate node, and checkpointing to resume interrupted pipeline runs.

**The typed state schema:**

```python
from typing import TypedDict, Optional, Dict, Any

class EmailVariant(TypedDict):
    subject:      str
    body:         str
    cta:          str
    preview_text: str
    strategy:     str   # "benefit_led" | "feature_led" | "social_proof"
    tone:         str   # "casual" | "formal" | "trust_building"

class SimulationResult(TypedDict):
    sends:            int
    clicks:           int
    ctr:              float
    open_rate:        float
    unsubscribe_rate: float

class CampaignState(TypedDict):
    customer_profile:    Dict[str, Any]
    campaign_id:         str
    campaign_goal:       str
    segment:             Optional[str]
    variants:            Optional[Dict[str, EmailVariant]]
    prompt_version:      Optional[str]
    simulation_results:  Optional[Dict[str, SimulationResult]]
    winner:              Optional[str]
    confidence:          Optional[float]
    examples_updated:    Optional[bool]
    new_prompt_version:  Optional[str]
    retry_count:         int
```

**Graph assembly with conditional retry routing:**

```python
from langgraph.graph import StateGraph, END

graph = StateGraph(CampaignState)

graph.add_node("segment",  segment_node)
graph.add_node("generate", generate_node)
graph.add_node("simulate", simulate_node)
graph.add_node("evaluate", evaluate_node)
graph.add_node("evolve",   evolve_node)

graph.set_entry_point("segment")
graph.add_edge("segment",  "generate")
graph.add_edge("generate", "simulate")
graph.add_edge("simulate", "evaluate")
graph.add_edge("evolve",   END)

def route_after_evaluate(state: CampaignState) -> str:
    if state["confidence"] >= 0.80:
        return "evolve"
    elif state["retry_count"] < 2:
        return "generate"   # regenerate with a lower-temperature prompt
    else:
        return "evolve"     # accept best available after max retries

graph.add_conditional_edges("evaluate", route_after_evaluate)
```

---

### Node 1: Customer Segmentation

**What it does:**
Reads the incoming customer profile and assigns a segment label. The label controls which prompt template, which benchmark parameters, and which few-shot example library are used by all downstream nodes.

**Implementation:**

The initial implementation is rule-based, which is intentional. Rule-based classifiers are interpretable and sufficient when segment definitions are known upfront. The node interface is designed so that the rule logic can be replaced with a trained ML classifier without changing anything in the surrounding graph.

```python
def segment_node(state: CampaignState) -> CampaignState:
    p = state["customer_profile"]

    age          = p["age"]
    title        = p["job_title"].lower()
    company_size = p.get("company_size", 100)
    interests    = set(i.lower() for i in p.get("interests", []))
    tech_kws     = {"tech", "ai", "ml", "open-source", "gaming",
                    "cloud", "devops", "kubernetes", "hackathon"}

    if age < 32 and len(tech_kws & interests) >= 1:
        segment = "young_techies"
    elif any(t in title for t in ["cto", "vp", "director", "head of"]) \
         and company_size > 200:
        segment = "enterprise_pros"
    elif any(t in title for t in ["founder", "owner", "ceo"]) \
         and company_size < 50:
        segment = "small_biz_owners"
    else:
        segment = "general_audience"

    return {**state, "segment": segment}
```

---

### Node 2: Variant Generation

**What it does:**
Generates three email variants using LangChain's `FewShotPromptTemplate`. Each variant uses a distinct rhetorical strategy matched to the kinds of messaging that historically perform well for the customer's segment.

**The three variant strategies:**

| Variant | Strategy       | Tone          | Subject Style           | CTA Style          |
|---------|----------------|---------------|-------------------------|--------------------|
| A       | Benefit-led    | Casual, punchy | Problem or FOMO framing | Urgency-driven     |
| B       | Feature-led    | Informative    | Numbered list or "how"  | Descriptive        |
| C       | Social proof   | Trust-building | Social validation cue   | Community-framed   |

**How the few-shot prompt is constructed:**

```python
from langchain.prompts import FewShotPromptTemplate, PromptTemplate
import json

def build_variant_prompt(segment: str, strategy: str,
                          customer_profile: dict,
                          campaign_goal: str) -> str:

    with open(f"data/few_shot_examples/{segment}.json") as f:
        all_examples = json.load(f)

    # Use only examples matching this strategy, sorted by historical CTR
    examples = sorted(
        [e for e in all_examples if e["strategy"] == strategy],
        key=lambda x: x["historical_ctr"],
        reverse=True
    )[:3]

    example_template = PromptTemplate(
        input_variables=["profile_summary", "subject", "body", "cta"],
        template=(
            "Customer: {profile_summary}\n"
            "Subject: {subject}\n"
            "Body: {body}\n"
            "CTA: {cta}\n"
        )
    )

    prompt = FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_template,
        prefix=(
            f"You are writing a {strategy.replace('_', ' ')} marketing email "
            f"for the {segment.replace('_', ' ')} segment.\n"
            f"Tone guide: {TONE_GUIDE[segment][strategy]}\n"
            "Study these high-performing examples, then write a new email.\n"
        ),
        suffix=(
            "Now write a new email for this customer.\n"
            "Customer: {profile_summary}\n"
            "Campaign goal: {campaign_goal}\n\n"
            "Respond with exactly:\n"
            "Subject: ...\nBody: ...\nCTA: ...\nPreview-text: ...\n"
        ),
        input_variables=["profile_summary", "campaign_goal"]
    )

    return prompt.format(
        profile_summary=summarize_profile(customer_profile),
        campaign_goal=campaign_goal
    )
```

As the prompt library accumulates winning examples, the `sorted by historical_ctr` logic ensures that the few-shot context always contains the highest-performing emails known for that segment and strategy.

---

### Content Scoring

**What it does:**
Runs between generation and simulation (`src/graph/score_node.py`, `src/scoring/content_score.py`). It grades the text of every variant from 0.0 (poor) to 1.0 (excellent), so what an email actually says changes its simulated click rate. Without it, only the segment and the strategy label would matter.

**Two scorers, selected with `CONTENT_SCORER`:**

| Mode | What it does | Cost |
|---|---|---|
| `heuristic` | Rule-based checks tuned per segment (table below) | Free, instant |
| `llm` | One Gemini call grades all variants on a 1-10 rubric: relevance, subject, clarity, CTA, trust | 1 LLM call per round |
| `hybrid` (default) | Average of both, weighted by `CONTENT_LLM_WEIGHT`. Falls back to heuristic alone if the LLM call fails | 1 LLM call per round |
| `off` | Every variant gets 0.5, so the text has no effect (old behaviour) | Free |

**Heuristic checks:**

| Check | Weight | Rule |
|---|---|---|
| Subject | 0.20 | 3-9 words. Penalties for capitals, `!!`, spam phrases |
| Length | 0.15 | Body inside the segment's ideal range (for example, enterprise 90-220 words) |
| Formality | 0.20 | Close to the segment's target, calibrated from the Enron corpus: low = 10th percentile, medium = median, high = 75th percentile |
| CTA | 0.15 | 2-5 words, starts with an action verb, not generic ("Learn More", "Click here") |
| Personalization | 0.15 | Mentions the customer's role, interests or company size |
| Persuasion fit | 0.15 | Urgency and numbers rewarded or penalized using `responsive_to_urgency` and `responsive_to_data` from the benchmarks CSV |

**How the score changes the click rate:**

```python
content_effect = (content_score - 0.5) * CONTENT_WEIGHT   # default weight 0.10
expected_ctr   = avg_ctr + strategy_modifier + content_effect
```

A perfect email (1.0) gains 5 CTR points and a very poor one (0.0) loses 5. Each score, with its reasons, is returned by the API, logged to MLflow, and stored with the winning email in the few-shot library.

### Node 3: Simulation

**What it does:**
Simulates what would happen if each variant were sent to a real audience. Because the system has no live email list, it uses segment benchmark data and statistical sampling to generate plausible performance metrics for each variant.

**How the simulation works:**

For each variant, the simulator works out an expected CTR (segment benchmark + strategy modifier + [content effect](#content-scoring)). It then draws a true CTR from a normal distribution centered on that value, which models campaign-to-campaign luck, and simulates 500 individual send/click events using a binomial draw.

The code below is simplified. See `src/simulation/metrics.py` for the version that includes the content effect.

```python
import numpy as np

STRATEGY_MODIFIERS = {
    ("young_techies",   "benefit_led"):  +0.03,
    ("young_techies",   "feature_led"):  +0.01,
    ("young_techies",   "social_proof"): +0.01,
    ("enterprise_pros", "benefit_led"):  -0.02,
    ("enterprise_pros", "feature_led"):  +0.03,
    ("enterprise_pros", "social_proof"): +0.01,
    ("small_biz_owners","benefit_led"):  +0.02,
    ("small_biz_owners","feature_led"):  -0.01,
    ("small_biz_owners","social_proof"): +0.02,
}

def simulate_variant(segment: str, strategy: str,
                      n_sends: int = 500) -> SimulationResult:
    benchmark = SEGMENT_BENCHMARKS[segment]
    modifier  = STRATEGY_MODIFIERS.get((segment, strategy), 0.0)

    true_ctr = float(np.clip(
        np.random.normal(
            loc=benchmark["avg_ctr"] + modifier,
            scale=benchmark["std_dev_ctr"]
        ), 0.01, 0.60
    ))

    clicks = int(np.random.binomial(n=n_sends, p=true_ctr))
    opens  = int(np.random.binomial(n=n_sends,
                 p=benchmark["avg_open_rate"] * 1.05))
    unsubs = int(np.random.binomial(n=n_sends,
                 p=benchmark["avg_unsubscribe_rate"]))

    return SimulationResult(
        sends=n_sends,
        clicks=clicks,
        ctr=round(clicks / n_sends, 4),
        open_rate=round(opens / n_sends, 4),
        unsubscribe_rate=round(unsubs / n_sends, 5)
    )
```

---

### Node 4: Evaluation and Bayesian AB Testing

**What it does:**
Determines which variant is most likely the true best performer using Bayesian inference, and decides whether to proceed to the evolve node or route back to generate for another attempt.

**Why Bayesian over frequentist testing:**

Classic frequentist A/B testing requires a predetermined sample size and produces a binary yes/no decision via p-value. Bayesian testing models each variant's unknown click rate as a probability distribution, updates it with observed data, and produces an interpretable probability: given what has been seen, what is the chance that each variant is the best? This converges faster with small sample sizes and provides a meaningful confidence measure rather than a threshold crossing.

**The full comparison procedure:**

```python
import numpy as np

class BayesianABTester:

    def __init__(self, prior_alpha: float = 1.0, prior_beta: float = 1.0):
        # Beta(1, 1): uniform prior, any CTR equally plausible before data
        self.prior_alpha = prior_alpha
        self.prior_beta  = prior_beta

    def update_posterior(self, sends: int, clicks: int):
        alpha = self.prior_alpha + clicks
        beta  = self.prior_beta + (sends - clicks)
        return alpha, beta

    def compare(self, variants_data: dict,
                 n_samples: int = 50000) -> dict:

        posteriors = {}
        for name, data in variants_data.items():
            alpha, beta = self.update_posterior(
                data["sends"], data["clicks"]
            )
            posteriors[name] = np.random.beta(alpha, beta, size=n_samples)

        names   = list(posteriors.keys())
        samples = np.stack([posteriors[n] for n in names])

        winner_indices = np.argmax(samples, axis=0)

        win_probs = {
            name: float(np.mean(winner_indices == i))
            for i, name in enumerate(names)
        }

        declared_winner = max(win_probs, key=win_probs.get)
        confidence      = win_probs[declared_winner]

        return {
            "win_probabilities": win_probs,
            "winner":            declared_winner,
            "confidence":        confidence,
            "sufficient":        confidence >= 0.80
        }
```

**Example output after 500 simulated sends per variant:**

```
Variant A: 128 clicks / 500 sends  ->  posterior Beta(129, 373)
Variant B:  96 clicks / 500 sends  ->  posterior Beta(97,  405)
Variant C: 108 clicks / 500 sends  ->  posterior Beta(109, 393)

Monte Carlo comparison, 50,000 samples:
  P(A is best) = 0.87
  P(B is best) = 0.06
  P(C is best) = 0.07

Decision: Variant A wins at 87% confidence. Threshold met. Proceed to evolve.
```

---

### Node 5: Prompt Evolution

**What it does:**
Extracts the winning email and adds it to the segment's few-shot example library so that future generation calls for this segment are informed by empirically validated copy.

**Why this closes the self-improvement loop:**

Standard prompt engineering is static — a human writes examples once and they never change. Prompt evolution makes the example library dynamic. After each campaign, the winning email replaces the weakest historical example, causing the average quality of the few-shot context to increase over time. Because the generate node always injects the top N examples by historical CTR, the quality floor of generation rises with each campaign.

```python
import json
from pathlib import Path

def evolve_node(state: CampaignState) -> CampaignState:
    segment      = state["segment"]
    winner_key   = state["winner"]
    winner_email = state["variants"][winner_key]
    winner_ctr   = state["simulation_results"][winner_key]["ctr"]
    prompt_ver   = state["prompt_version"]

    library_path = Path(f"data/few_shot_examples/{segment}.json")

    with open(library_path) as f:
        library = json.load(f)

    new_example = {
        "profile_summary": summarize_profile(state["customer_profile"]),
        "subject":         winner_email["subject"],
        "body":            winner_email["body"],
        "cta":             winner_email["cta"],
        "strategy":        winner_email["strategy"],
        "historical_ctr":  winner_ctr,
        "campaign_id":     state["campaign_id"],
        "prompt_version":  prompt_ver,
    }

    library.append(new_example)

    max_ex  = int(os.getenv("MAX_FEW_SHOT_EXAMPLES_PER_SEGMENT", 5))
    library = sorted(library, key=lambda x: x["historical_ctr"],
                     reverse=True)[:max_ex]

    with open(library_path, "w") as f:
        json.dump(library, f, indent=2)

    version_num     = int(prompt_ver.replace("v", "")) + 1
    new_version     = f"v{version_num}"

    return {**state, "examples_updated": True,
            "new_prompt_version": new_version}
```

**How the library evolves over campaigns:**

```
Campaign 1:   library = [seed_1, seed_2, seed_3]               avg CTR = 0.21
Campaign 5:   library = [seed_1, seed_2, winner_C3]            avg CTR = 0.24
Campaign 10:  library = [winner_C3, winner_C7, winner_C9]      avg CTR = 0.28
Campaign 20:  library = [winner_C14, winner_C17, winner_C19]   avg CTR = 0.31
```

---

## MLOps Stack

### MLflow: Experiment Tracking

**What it is:**
MLflow is an open-source platform for logging and comparing machine learning experiments. Every campaign run records the parameters used, the metrics produced, and the email artifacts generated. This makes every run fully reproducible and comparable across prompt versions and segments.

**What it answers:**
Did switching from prompt v2 to v3 actually improve CTR? Which segment improves fastest? What were the exact prompts used in the run that achieved a 0.31 CTR? Is the evolution loop working, or is performance flat?

**What is logged at each stage:**

```python
import mlflow

class MLflowCampaignLogger:

    def start_run(self, campaign_id: str, segment: str):
        mlflow.set_experiment("mailmind_campaigns")
        mlflow.start_run(run_name=campaign_id)
        mlflow.log_params({
            "campaign_id":        campaign_id,
            "segment":            segment,
            "model":              "claude-sonnet-4-20250514",
            "num_variants":       3,
            "bayesian_threshold": 0.80,
            "n_simulated_sends":  500,
        })

    def log_generation(self, variants: dict, prompt_version: str):
        mlflow.log_param("prompt_version", prompt_version)
        for name, variant in variants.items():
            with open(f"/tmp/variant_{name}.txt", "w") as f:
                f.write(f"Subject: {variant['subject']}\n\n")
                f.write(variant["body"])
                f.write(f"\n\nCTA: {variant['cta']}")
            mlflow.log_artifact(f"/tmp/variant_{name}.txt")

    def log_simulation(self, results: dict):
        for name, r in results.items():
            mlflow.log_metrics({
                f"variant_{name}_ctr":       r["ctr"],
                f"variant_{name}_open_rate": r["open_rate"],
                f"variant_{name}_sends":     r["sends"],
                f"variant_{name}_clicks":    r["clicks"],
            })

    def log_evaluation(self, win_probs: dict,
                        winner: str, confidence: float):
        mlflow.log_metrics({
            "winner_confidence": confidence,
            "prob_a_wins":       win_probs.get("A", 0),
            "prob_b_wins":       win_probs.get("B", 0),
            "prob_c_wins":       win_probs.get("C", 0),
        })
        mlflow.log_param("winner_variant", winner)

    def log_evolution(self, new_version: str, example_count: int):
        mlflow.log_params({
            "new_prompt_version":    new_version,
            "total_examples_in_lib": example_count,
        })
        mlflow.log_metric("prompt_library_size", example_count)
```

**Querying history to validate the evolution loop:**

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
runs = client.search_runs(
    experiment_ids=["1"],
    filter_string="params.segment = 'young_techies'",
    order_by=["params.prompt_version ASC"]
)

for run in runs:
    print(
        run.data.params.get("prompt_version"),
        run.data.metrics.get("variant_a_ctr")
    )
# An upward trend confirms the evolution loop is working
```

Start the MLflow UI:

```bash
mlflow ui --backend-store-uri mlflow_runs/
# Visit http://localhost:5000
```

---

### DVC: Data Version Control

**What it is:**
DVC treats datasets and data pipelines the same way Git treats source code. It records which version of each input file produced which output, making experiments fully reproducible and data changes trackable alongside code changes.

**What it solves here:**
If the CRM generation script is updated to add a new field, DVC detects that `synthetic_crm.csv` has changed and automatically re-runs only the downstream pipeline stages that depend on it, skipping stages whose inputs are unchanged.

**The DVC pipeline:**

```yaml
# dvc.yaml

stages:

  generate_crm_data:
    cmd: python scripts/generate_crm.py --n_per_segment 200
    deps:
      - scripts/generate_crm.py
    outs:
      - data/synthetic_crm.csv
    params:
      - params.yaml:
          - crm.n_per_segment
          - crm.seed

  extract_enron_styles:
    cmd: python scripts/extract_enron_styles.py
    deps:
      - scripts/extract_enron_styles.py
      - data/raw/Enrol/emails.csv
    outs:
      - data/enron_style_samples.json
    params:
      - params.yaml:
          - enron.max_emails
          - enron.min_word_count

  generate_benchmarks:
    cmd: python scripts/generate_benchmarks.py
    deps:
      - scripts/generate_benchmarks.py
    outs:
      - data/email_benchmarks.csv

  run_campaign_batch:
    cmd: python scripts/run_batch_campaigns.py
    deps:
      - data/synthetic_crm.csv
      - data/email_benchmarks.csv
      - data/few_shot_examples/
      - src/graph/
    outs:
      - outputs/campaign_results.csv
    metrics:
      - outputs/metrics_summary.json:
          cache: false
```

**Common DVC commands:**

```bash
dvc repro           # Re-run stages whose inputs changed
dvc dag             # Print the dependency graph as ASCII art
dvc params diff     # Show which params changed between commits
dvc metrics show    # Print metrics_summary.json
dvc diff            # Show which data files changed
```

---

### FastAPI: REST Interface

**What it is:**
FastAPI is a Python web framework for building REST APIs with automatic schema validation via Pydantic and auto-generated interactive documentation at `/docs`. It exposes the LangGraph pipeline as an HTTP endpoint so any external system can submit a customer profile and receive a personalized email.

**Key endpoints:**

```
POST   /api/v1/generate-email          Submit customer profile, receive best email
GET    /api/v1/segment-report/{seg}    Full performance history for a segment
GET    /health                         Service health check
GET    /metrics                        Prometheus scrape endpoint
GET    /docs                           Auto-generated interactive API documentation
```

**Request and response example:**

```
POST /api/v1/generate-email

Request:
{
  "name": "Priya Nair",
  "age": 29,
  "job_title": "Frontend Developer",
  "interests": ["tech", "open-source"],
  "purchase_history": ["Pro Plan 2023"],
  "avg_order_value": 89.50,
  "email_open_rate_history": 0.42,
  "campaign_goal": "upgrade_to_enterprise"
}

Response:
{
  "customer_id": "CUST_A3F9B2",
  "campaign_id": "CAMP_0089",
  "segment": "young_techies",
  "winner_variant": "A",
  "confidence_score": 0.87,
  "prompt_version": "v4",
  "email": {
    "subject": "Your dev workflow called. It wants an upgrade.",
    "body": "Hey Priya, ...",
    "cta": "Unlock Enterprise Features",
    "preview_text": "Join 10,000+ developers who already switched"
  },
  "simulation_summary": {
    "A": { "ctr": 0.256, "open_rate": 0.441 },
    "B": { "ctr": 0.192, "open_rate": 0.389 },
    "C": { "ctr": 0.216, "open_rate": 0.402 }
  }
}
```

---

### Docker: Containerization

**What it is:**
Docker packages the entire application — code, dependencies, and environment configuration — into containers that run identically on any machine. Docker Compose starts all four services together with a single command.

```yaml
# docker-compose.yml

services:

  mailmind-api:
    build: .
    ports: ["8000:8000"]
    environment:
      - GEMINI_API_KEY=${GEMINI_API_KEY}
      - MLFLOW_TRACKING_URI=http://mlflow:5000
    depends_on: [mlflow]
    volumes:
      - ./data:/app/data
      - ./outputs:/app/outputs

  mlflow:
    image: ghcr.io/mlflow/mlflow:latest
    ports: ["5000:5000"]
    command: mlflow server --host 0.0.0.0 --backend-store-uri sqlite:///mlflow.db
    volumes:
      - mlflow_data:/mlflow

  prometheus:
    image: prom/prometheus
    ports: ["9090:9090"]
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml

  grafana:
    image: grafana/grafana
    ports: ["3000:3000"]
    depends_on: [prometheus]
    volumes:
      - ./monitoring/grafana_dashboard.json:/var/lib/grafana/dashboards/mailmind.json

volumes:
  mlflow_data:
```

| Service      | URL                    | Purpose                      |
|--------------|------------------------|------------------------------|
| mailmind-api | http://localhost:8000  | FastAPI application          |
| mlflow       | http://localhost:5000  | Experiment tracking UI       |
| grafana      | http://localhost:3000  | Metrics dashboards           |
| prometheus   | http://localhost:9090  | Metrics storage and query    |

---

### GitHub Actions: CI/CD

**What it is:**
GitHub Actions runs automated checks on every push and every pull request. It ensures that broken code, degraded simulation behavior, or invalid email structure cannot reach the main branch without being caught first.

**The six pipeline stages and what each one catches:**

**Stage 1: Lint and type check.** Runs `flake8` for syntax and style errors and `mypy` for type correctness. Catches undefined variables, incorrect TypedDict field access, and state schema mismatches between nodes before any code executes.

**Stage 2: Unit tests per node.** Tests each LangGraph node in isolation using mock LLM responses. Verifies that the segment node correctly classifies known profile fixtures, the simulate node produces CTR values within valid bounds, and the evaluate node returns a properly structured result.

**Stage 3: Integration test with mock LLM.** Runs the complete five-node LangGraph graph against a sample customer profile using pre-recorded Gemini API responses stored in `tests/fixtures/`. Verifies that the final `CampaignState` has all required fields and that the FastAPI response schema validates via Pydantic.

**Stage 4: Email quality validation.** For each email produced in the integration test, asserts that a subject line is present and under 60 characters, a greeting is present, the customer name appears in the body, a CTA string is present, and no unfilled template placeholders remain in the output.

**Stage 5: Segment benchmark regression test.** Runs 100 simulations per segment and asserts that the mean simulated CTR is within two standard deviations of the published benchmark. This catches cases where benchmark data was accidentally modified or simulation logic was broken by a code change.

**Stage 6: Docker build test.** Runs `docker-compose build` to verify the Dockerfile compiles without errors. Services are not started in CI because startup time would make the pipeline impractically slow.

```yaml
# .github/workflows/ci.yml

name: MailMind CI

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: flake8 src/ tests/
      - run: mypy src/
      - run: pytest tests/unit/ -v
      - run: pytest tests/integration/ -v
        env:
          USE_MOCK_LLM: "true"
      - run: pytest tests/quality/ -v
      - run: docker-compose build
```

---

### Prometheus and Grafana: Observability

**What they are:**
Prometheus is a time-series metrics database that scrapes the `/metrics` endpoint of the FastAPI application on a configurable interval and stores all values with timestamps. Grafana queries Prometheus and renders live dashboards.

**Metrics exposed by MailMind:**

```python
from prometheus_client import Counter, Histogram, Gauge

campaigns_total = Counter(
    "mailmind_campaigns_total",
    "Total campaigns run",
    ["segment", "winner_variant"]
)

campaign_ctr = Histogram(
    "mailmind_campaign_ctr",
    "Simulated CTR per campaign",
    ["segment"],
    buckets=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
)

bayesian_confidence = Histogram(
    "mailmind_bayesian_confidence",
    "Bayesian confidence score at decision time",
    ["segment"],
    buckets=[0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
)

pipeline_duration = Histogram(
    "mailmind_pipeline_duration_seconds",
    "End-to-end pipeline execution time in seconds",
    ["segment"]
)

prompt_version_gauge = Gauge(
    "mailmind_prompt_version",
    "Current prompt library version per segment",
    ["segment"]
)

few_shot_example_count = Gauge(
    "mailmind_few_shot_examples",
    "Number of examples in prompt library per segment",
    ["segment"]
)
```

**What the Grafana dashboard panels show:**

| Panel | What it shows | What to watch for |
|---|---|---|
| Campaigns / minute by segment | Request traffic per segment | A segment going quiet, or traffic approaching Gemini rate limits |
| Winner CTR distribution (p50 / p90) | Typical and top winner CTR per segment | Whether one segment consistently outperforms another |
| Bayesian confidence (p50 by segment) | How decisive the evaluator is | Values hovering near 0.80 mean variants are too similar, causing more retries and more Gemini calls |
| Prompt library version by segment | The evolution counter | A rising line shows the few-shot library is being updated |
| Pipeline latency p95 (seconds) | The slowest 5% of requests | Slowness from the Gemini API, or retry loops |
| Pipeline errors / second | Failed requests | Spikes from API key, quota or parsing problems |
| Winner content score by segment | Average (solid) and 10th percentile (dashed) content score of winning emails, with a dashed line at the 0.5 neutral mark | Scores dropping toward or below 0.5 mean weak emails are winning, often because Gemini output is not being parsed |

Quantile panels use the standard `histogram_quantile(q, sum by (le, segment) (rate(..._bucket[window])))` form. They show gaps when no campaigns ran in the window.

---

## Getting Started

### Prerequisites

- Python 3.11 or higher
- Docker and Docker Compose
- A free Google Gemini API key (get one at https://aistudio.google.com/apikey)
- Enron emails CSV available at `data/raw/Enrol/emails.csv` (must include a `message` column)

### Installation

```bash
git clone https://github.com/your-org/mailmind.git
cd mailmind

cp .env.example .env
# Open .env and add your GEMINI_API_KEY (free at https://aistudio.google.com/apikey)

pip install -r requirements.txt
```

### Prepare Datasets

```bash
# Extract writing style features from the Enron corpus
python scripts/extract_enron_styles.py
# Output: data/enron_style_samples.json

# Generate synthetic CRM profiles
python scripts/generate_crm.py --n_per_segment 200
# Output: data/synthetic_crm.csv  (800 records)

# Generate segment benchmark metrics
python scripts/generate_benchmarks.py
# Output: data/email_benchmarks.csv

# Alternatively, run all three stages via DVC
dvc repro
```

### Run the Pipeline for a Single Customer

```bash
python -m src.graph.runner --customer_id CUST_A3F9B2
```

### Start the API Server

```bash
uvicorn src.api.main:app --reload --port 8000
# Interactive API documentation at http://localhost:8000/docs
```

### Start All Services with Docker

```bash
docker-compose up --build
```

---

## Configuration

All runtime configuration is managed via environment variables. Copy `.env.example` to `.env` and set the required values.

```bash
# .env.example

# Required (free tier at https://aistudio.google.com/apikey)
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.5-flash

# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=mailmind_campaigns

# Bayesian testing
BAYESIAN_CONFIDENCE_THRESHOLD=0.80
BAYESIAN_N_SAMPLES=50000
N_SIMULATED_SENDS=500
MAX_GENERATION_RETRIES=2

# Content scoring (how much the email text affects simulated CTR)
CONTENT_SCORER=hybrid        # hybrid | heuristic | llm | off
CONTENT_WEIGHT=0.10          # CTR shift = (score - 0.5) * weight
CONTENT_LLM_WEIGHT=0.5       # share of the Gemini judge in hybrid mode

# Prompt library
MAX_FEW_SHOT_EXAMPLES_PER_SEGMENT=5
NUM_VARIANTS_PER_CAMPAIGN=3

# Observability
PROMETHEUS_PORT=9090
LOG_LEVEL=INFO
```

Parameters that affect reproducible pipeline behavior are also stored in `params.yaml` and tracked by DVC:

```yaml
# params.yaml
crm:
  n_per_segment: 200
  seed: 42

enron:
  max_emails: 10000
  min_word_count: 30

bayesian:
  confidence_threshold: 0.80
  n_samples: 50000
  n_simulated_sends: 500
```

---

## Running Experiments

### Single Campaign Run

```bash
python -m src.graph.runner \
  --customer_id CUST_A3F9B2 \
  --campaign_goal upgrade_to_enterprise
```

### Batch Campaign Run Across All CRM Customers

```bash
python scripts/run_batch_campaigns.py \
  --input data/synthetic_crm.csv \
  --output outputs/campaign_results.csv
```

### Generate Segment Performance Report

```bash
python scripts/generate_segment_report.py \
  --segment young_techies \
  --output outputs/reports/young_techies_report.html
```

### View MLflow Experiment History

```bash
mlflow ui --backend-store-uri mlflow_runs/
# Open http://localhost:5000
```

### Run DVC Pipeline

```bash
dvc repro           # Re-run stages whose inputs changed
dvc metrics show    # Print metrics_summary.json
dvc dag             # Visualize pipeline dependency graph
dvc params diff     # Show parameter changes between commits
```

---

## Contributing

1. Fork the repository and create a feature branch from `develop`
2. Write unit tests for any new or modified node logic before submitting
3. Ensure all CI checks pass locally by running `pytest tests/` and `flake8 src/`
4. Update `params.yaml` if you are adding a new configurable pipeline parameter
5. Submit a pull request against `develop` with a clear description of what changed and why

---

