"""
extract_enron_styles.py

Parses the Enron email CSV (data/raw/Enrol/emails.csv) and extracts
writing style features from each email. Outputs a JSON file of style
feature records used to ground email generation in real human patterns.

Usage:
    python scripts/extract_enron_styles.py \
        --input_file data/raw/Enrol/emails.csv \
        --output data/enron_style_samples.json \
        --max_emails 10000 \
        --min_word_count 30
"""

import argparse
import csv
import email
import json
import re
import sys
from pathlib import Path

# Make the project root importable when run as `python scripts/...`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scoring.style import (  # noqa: E402
    compute_formality_score,
    detect_closing_style,
    detect_greeting_style,
)


def parse_raw_message(raw: str) -> dict:
    """Parse an RFC-style email string into headers + body."""
    msg = email.message_from_string(raw)
    body = msg.get_payload(decode=False)
    if isinstance(body, list):
        body = body[0].get_payload(decode=False) if body else ""
    if not isinstance(body, str):
        body = str(body) if body else ""
    return {
        "subject": msg.get("Subject", ""),
        "from": msg.get("From", ""),
        "to": msg.get("To", ""),
        "body": body.strip(),
    }


def classify_subject_type(subject: str) -> str:
    """Classify subject line into a type category."""
    s = subject.strip().lower()
    if not s:
        return "empty"
    if s.endswith("?"):
        return "question"
    action_words = ["re:", "fw:", "fwd:", "action", "update", "please",
                    "need", "request", "follow up", "urgent", "asap"]
    if any(w in s for w in action_words):
        return "action"
    curiosity_words = ["idea", "thought", "interesting", "check this",
                       "look at", "new", "opportunity"]
    if any(w in s for w in curiosity_words):
        return "curiosity"
    return "statement"


def classify_tone(formality: float, has_cta: bool, uses_bullets: bool) -> str:
    """Assign a tone label based on computed features."""
    if formality >= 0.6:
        return "professional"
    elif formality >= 0.4:
        return "neutral"
    else:
        return "casual"


def extract_features(parsed: dict) -> dict | None:
    """Extract style features from a parsed email."""
    body = parsed["body"]
    subject = parsed["subject"] or ""

    words = body.split()
    word_count = len(words)

    sentences = re.split(r"[.!?]+", body)
    sentences = [s.strip() for s in sentences if s.strip()]
    avg_sentence_length = (
        round(word_count / len(sentences), 1) if sentences else 0.0
    )

    paragraphs = re.split(r"\n\s*\n", body)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    paragraph_count = len(paragraphs)

    uses_bullet_points = bool(
        re.search(r"^\s*[-*•]\s", body, re.MULTILINE)
    )

    cta_patterns = [
        r"let me know", r"please (respond|reply|confirm|advise|send)",
        r"can you", r"could you", r"get back to me",
        r"action required", r"click here", r"sign up",
    ]
    has_cta = any(re.search(p, body, re.IGNORECASE) for p in cta_patterns)

    formality = compute_formality_score(body)

    return {
        "subject_line_length": len(subject.split()),
        "subject_line_type": classify_subject_type(subject),
        "greeting_style": detect_greeting_style(body),
        "closing_style": detect_closing_style(body),
        "avg_sentence_length": avg_sentence_length,
        "paragraph_count": paragraph_count,
        "total_word_count": word_count,
        "formality_score": formality,
        "uses_bullet_points": uses_bullet_points,
        "has_explicit_cta": has_cta,
        "tone_label": classify_tone(formality, has_cta, uses_bullet_points),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract writing style features from Enron emails."
    )
    parser.add_argument(
        "--input_file",
        default="data/raw/Enrol/emails.csv",
        help="Path to the Enron emails CSV.",
    )
    parser.add_argument(
        "--output",
        default="data/enron_style_samples.json",
        help="Path to write the style features JSON.",
    )
    parser.add_argument(
        "--max_emails",
        type=int,
        default=10000,
        help="Max number of emails to process.",
    )
    parser.add_argument(
        "--min_word_count",
        type=int,
        default=30,
        help="Skip emails with fewer words than this.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    csv.field_size_limit(10**7)

    results = []
    processed = 0
    skipped = 0

    print(f"Reading emails from {input_path}...")
    with open(input_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if processed >= args.max_emails:
                break

            raw_message = row.get("message", "")
            if not raw_message:
                skipped += 1
                continue

            parsed = parse_raw_message(raw_message)
            if len(parsed["body"].split()) < args.min_word_count:
                skipped += 1
                continue

            features = extract_features(parsed)
            if features:
                results.append(features)
                processed += 1

            if processed % 2000 == 0:
                print(f"  Processed {processed} emails...")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone. Extracted {len(results)} style records.")
    print(f"Skipped {skipped} emails (too short or empty).")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
