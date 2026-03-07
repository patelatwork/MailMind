"""
generate_crm.py

Generates synthetic CRM customer profiles modeled after HubSpot/Salesforce
field structures. Produces statistically distinct attribute distributions
per segment so the segmentation node has meaningful signal.

Usage:
    python scripts/generate_crm.py --n_per_segment 200 --seed 42
    # Produces data/synthetic_crm.csv with 800 records across 4 segments
"""

import argparse
import csv
import random
import uuid
from pathlib import Path


# ── Segment-specific generation configs ──────────────────────────────

SEGMENT_CONFIGS = {
    "young_techies": {
        "age_range": (22, 32),
        "company_size_range": (10, 500),
        "job_titles": [
            "Frontend Developer", "Backend Developer", "Full Stack Developer",
            "ML Engineer", "Data Scientist", "DevOps Engineer",
            "Software Engineer", "Cloud Engineer", "Mobile Developer",
            "SRE", "Security Engineer", "QA Engineer",
        ],
        "interests_pool": [
            "tech", "AI/ML", "open-source", "gaming", "cloud",
            "devops", "kubernetes", "hackathon", "blockchain",
            "UI/UX", "web3", "indie-hacking", "side-projects",
        ],
        "purchase_products": [
            "Pro Plan 2023", "Developer Toolkit", "Analytics Add-on 2024",
            "Cloud Credits Bundle", "API Pro Tier",
        ],
        "avg_order_value_range": (29.0, 149.0),
        "open_rate_range": (0.35, 0.55),
        "ctr_range": (0.15, 0.30),
        "tenure_days_range": (30, 600),
        "unsub_risk_range": (0.02, 0.10),
        "preferred_times": ["morning", "evening", "late_night"],
        "locations": [
            "San Francisco, USA", "Bangalore, India", "Berlin, Germany",
            "Austin, USA", "Toronto, Canada", "London, UK",
            "Tel Aviv, Israel", "Singapore", "Stockholm, Sweden",
            "São Paulo, Brazil",
        ],
    },
    "enterprise_pros": {
        "age_range": (36, 54),
        "company_size_range": (200, 10000),
        "job_titles": [
            "CTO", "VP of Engineering", "Director of IT",
            "Head of Product", "VP of Technology", "Chief Architect",
            "Director of Engineering", "Head of Infrastructure",
            "VP of Data", "Director of Platform",
        ],
        "interests_pool": [
            "enterprise-software", "cloud-infrastructure", "data-governance",
            "team-scaling", "compliance", "security", "SaaS",
            "digital-transformation", "AI-strategy", "ROI-optimization",
        ],
        "purchase_products": [
            "Enterprise Suite 2023", "Security Add-on", "Compliance Module",
            "Team License 50-seat", "Premium Support Plan",
        ],
        "avg_order_value_range": (200.0, 2500.0),
        "open_rate_range": (0.28, 0.42),
        "ctr_range": (0.10, 0.24),
        "tenure_days_range": (180, 1500),
        "unsub_risk_range": (0.01, 0.05),
        "preferred_times": ["morning", "afternoon"],
        "locations": [
            "New York, USA", "Chicago, USA", "London, UK",
            "Tokyo, Japan", "Sydney, Australia", "Munich, Germany",
            "Seattle, USA", "Zurich, Switzerland", "Dubai, UAE",
            "Paris, France",
        ],
    },
    "small_biz_owners": {
        "age_range": (30, 55),
        "company_size_range": (2, 50),
        "job_titles": [
            "Founder", "CEO", "Owner", "Co-Founder",
            "Managing Director", "Sole Proprietor",
            "Partner", "Founder & CEO",
        ],
        "interests_pool": [
            "growth-hacking", "marketing", "sales", "small-business",
            "bootstrapping", "e-commerce", "local-SEO",
            "customer-retention", "cost-optimization", "productivity",
        ],
        "purchase_products": [
            "Starter Plan", "Marketing Toolkit", "Invoice Module",
            "Social Media Integration", "Small Biz Bundle",
        ],
        "avg_order_value_range": (19.0, 99.0),
        "open_rate_range": (0.30, 0.48),
        "ctr_range": (0.12, 0.28),
        "tenure_days_range": (60, 900),
        "unsub_risk_range": (0.03, 0.12),
        "preferred_times": ["morning", "afternoon", "evening"],
        "locations": [
            "Portland, USA", "Denver, USA", "Nashville, USA",
            "Manchester, UK", "Melbourne, Australia", "Dublin, Ireland",
            "Amsterdam, Netherlands", "Cape Town, South Africa",
            "Vancouver, Canada", "Lisbon, Portugal",
        ],
    },
    "general_audience": {
        "age_range": (25, 65),
        "company_size_range": (1, 5000),
        "job_titles": [
            "Marketing Manager", "Operations Manager", "Consultant",
            "Project Manager", "Business Analyst", "Sales Manager",
            "Account Executive", "HR Manager", "Product Manager",
            "Customer Success Manager",
        ],
        "interests_pool": [
            "productivity", "career-growth", "management",
            "leadership", "remote-work", "work-life-balance",
            "networking", "learning", "wellness", "finance",
        ],
        "purchase_products": [
            "Standard Plan", "Webinar Access 2024", "eBook Bundle",
            "Professional Development Course", "Newsletter Premium",
        ],
        "avg_order_value_range": (15.0, 120.0),
        "open_rate_range": (0.20, 0.36),
        "ctr_range": (0.08, 0.20),
        "tenure_days_range": (10, 1200),
        "unsub_risk_range": (0.03, 0.15),
        "preferred_times": ["morning", "afternoon", "evening"],
        "locations": [
            "Los Angeles, USA", "Boston, USA", "Atlanta, USA",
            "Birmingham, UK", "Toronto, Canada", "Mumbai, India",
            "Madrid, Spain", "Rome, Italy", "Helsinki, Finland",
            "Warsaw, Poland",
        ],
    },
}

FIRST_NAMES = [
    "Priya", "James", "Sofia", "Liam", "Aisha", "Chen", "Maria",
    "David", "Yuki", "Omar", "Emma", "Raj", "Fatima", "Lucas",
    "Nina", "Ethan", "Zara", "Marcus", "Ingrid", "Diego",
    "Ava", "Tariq", "Chloe", "Hiroshi", "Elena", "Noah", "Amara",
    "Viktor", "Leila", "Samuel", "Mia", "Ankit", "Hannah",
    "Carlos", "Mei", "Oliver", "Sara", "Kwame", "Julia", "Arjun",
]

LAST_NAMES = [
    "Nair", "Smith", "Rodriguez", "Chen", "Kim", "Müller", "Patel",
    "Johnson", "Tanaka", "Al-Rashid", "Williams", "Gupta", "Santos",
    "Brown", "Ivanova", "Garcia", "Okafor", "O'Brien", "Singh",
    "Johansson", "Davis", "Nakamura", "Ali", "Fernandez", "Lee",
    "Wilson", "Becker", "Costa", "Chowdhury", "Eriksson",
]

GENDERS = ["male", "female", "non-binary"]


def generate_customer_id() -> str:
    """Generate a unique customer ID."""
    short = uuid.uuid4().hex[:6].upper()
    return f"CUST_{short}"


def generate_profile(segment: str, rng: random.Random) -> dict:
    """Generate a single customer profile for a given segment."""
    cfg = SEGMENT_CONFIGS[segment]

    age = rng.randint(*cfg["age_range"])
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    name = f"{first} {last}"
    gender = rng.choice(GENDERS)
    location = rng.choice(cfg["locations"])
    job_title = rng.choice(cfg["job_titles"])
    company_size = rng.randint(*cfg["company_size_range"])

    n_interests = rng.randint(2, 5)
    interests = rng.sample(cfg["interests_pool"], min(n_interests, len(cfg["interests_pool"])))

    n_purchases = rng.randint(0, 3)
    purchase_history = rng.sample(cfg["purchase_products"], min(n_purchases, len(cfg["purchase_products"])))

    avg_order_value = round(rng.uniform(*cfg["avg_order_value_range"]), 2)
    open_rate = round(rng.uniform(*cfg["open_rate_range"]), 2)
    ctr = round(rng.uniform(*cfg["ctr_range"]), 2)
    last_purchase_days = rng.randint(1, 365)
    tenure_days = rng.randint(*cfg["tenure_days_range"])
    preferred_time = rng.choice(cfg["preferred_times"])
    unsub_risk = round(rng.uniform(*cfg["unsub_risk_range"]), 2)

    return {
        "customer_id": generate_customer_id(),
        "name": name,
        "age": age,
        "gender": gender,
        "location": location,
        "job_title": job_title,
        "company_size": company_size,
        "interests": "|".join(interests),  # pipe-delimited for CSV
        "purchase_history": "|".join(purchase_history),
        "avg_order_value": avg_order_value,
        "email_open_rate_history": open_rate,
        "click_through_rate_history": ctr,
        "last_purchase_days_ago": last_purchase_days,
        "account_tenure_days": tenure_days,
        "preferred_email_time": preferred_time,
        "unsubscribe_risk": unsub_risk,
        "true_segment": segment,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic CRM customer profiles."
    )
    parser.add_argument(
        "--n_per_segment",
        type=int,
        default=200,
        help="Number of profiles to generate per segment.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--output",
        default="data/synthetic_crm.csv",
        help="Output CSV file path.",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    segments = list(SEGMENT_CONFIGS.keys())
    all_profiles = []

    for segment in segments:
        for _ in range(args.n_per_segment):
            profile = generate_profile(segment, rng)
            all_profiles.append(profile)

    # Shuffle so segments aren't in order
    rng.shuffle(all_profiles)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(all_profiles[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_profiles)

    total = len(all_profiles)
    print(f"Generated {total} customer profiles across {len(segments)} segments.")
    for seg in segments:
        count = sum(1 for p in all_profiles if p["true_segment"] == seg)
        print(f"  {seg}: {count}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
