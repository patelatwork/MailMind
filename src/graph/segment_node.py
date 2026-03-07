"""
segment_node.py

Node 1 in the LangGraph pipeline. Reads the customer profile and
assigns a behavioral segment label. All downstream nodes — prompt
selection, simulation benchmarks, few-shot examples — key off this label.
"""

from src.graph.state import CampaignState


def segment_node(state: CampaignState) -> dict:
    """Classify customer into one of four behavioral segments."""
    p = state["customer_profile"]

    age = int(p.get("age", 30))
    title = str(p.get("job_title", "")).lower()
    company_size = int(p.get("company_size", 100))

    # Handle interests as list or pipe-delimited string
    raw_interests = p.get("interests", [])
    if isinstance(raw_interests, str):
        interests = set(i.strip().lower() for i in raw_interests.split("|"))
    else:
        interests = set(i.lower() for i in raw_interests)

    tech_keywords = {
        "tech", "ai", "ml", "ai/ml", "open-source", "gaming",
        "cloud", "devops", "kubernetes", "hackathon", "blockchain",
        "web3", "indie-hacking", "side-projects",
    }

    if age < 32 and len(tech_keywords & interests) >= 1:
        segment = "young_techies"
    elif any(t in title for t in ["cto", "vp", "director", "head of"]) \
            and company_size > 200:
        segment = "enterprise_pros"
    elif any(t in title for t in ["founder", "owner", "ceo", "co-founder",
                                   "sole proprietor", "managing director"]) \
            and company_size < 50:
        segment = "small_biz_owners"
    else:
        segment = "general_audience"

    return {"segment": segment}
