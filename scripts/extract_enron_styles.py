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


def detect_greeting_style(body: str) -> str:
    """Detect the greeting style from the beginning of the email body."""
    first_line = body.split("\n")[0].strip().lower() if body else ""
    formal = ["dear ", "good morning", "good afternoon", "good evening"]
    casual = ["hi ", "hey ", "hello ", "howdy", "what's up", "sup "]
    if any(first_line.startswith(g) for g in formal):
        return "formal"
    if any(first_line.startswith(g) for g in casual):
        return "casual"
    return "none"


def detect_closing_style(body: str) -> str:
    """Detect the closing/sign-off from the end of the email body."""
    lines = [l.strip() for l in body.strip().split("\n") if l.strip()]
    if not lines:
        return "none"
    last_lines = " ".join(lines[-3:]).lower()
    if "regards" in last_lines:
        return "Regards"
    if "best" in last_lines:
        return "Best"
    if "thanks" in last_lines or "thank you" in last_lines:
        return "Thanks"
    if "sincerely" in last_lines:
        return "Sincerely"
    if "cheers" in last_lines:
        return "Cheers"
    return "none"


def compute_formality_score(body: str) -> float:
    """
    Estimate formality on a 0.0–1.0 scale.
    Based on: contractions (informal), long words (formal),
    punctuation density, greeting/closing presence.
    """
    if not body:
        return 0.5
    words = body.split()
    if not words:
        return 0.5

    score = 0.5
    # Contractions lower formality
    contractions = re.findall(r"\b\w+'\w+\b", body)
    contraction_ratio = len(contractions) / max(len(words), 1)
    score -= contraction_ratio * 2.0

    # Long words increase formality
    long_words = [w for w in words if len(w) > 8]
    long_ratio = len(long_words) / max(len(words), 1)
    score += long_ratio * 1.5

    # Exclamation marks lower formality
    excl_count = body.count("!")
    score -= min(excl_count * 0.05, 0.2)

    # Formal greeting/closing boost
    if detect_greeting_style(body) == "formal":
        score += 0.15
    if detect_closing_style(body) in ("Regards", "Sincerely"):
        score += 0.1

    return round(max(0.0, min(1.0, score)), 2)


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
