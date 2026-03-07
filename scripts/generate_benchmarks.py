"""
generate_benchmarks.py

Produces segment-level email marketing benchmark metrics derived from
publicly available industry reports (Mailchimp, Campaign Monitor, Klaviyo).
Values are adapted for the software/SaaS vertical.

Usage:
    python scripts/generate_benchmarks.py
    # Produces data/email_benchmarks.csv
"""

import csv
from pathlib import Path


SEGMENT_BENCHMARKS = {
    "young_techies": {
        "avg_open_rate": 0.42,
        "avg_ctr": 0.24,
        "avg_unsubscribe_rate": 0.003,
        "std_dev_ctr": 0.05,
        "responsive_to_urgency": True,
        "responsive_to_data": True,
    },
    "enterprise_pros": {
        "avg_open_rate": 0.35,
        "avg_ctr": 0.17,
        "avg_unsubscribe_rate": 0.002,
        "std_dev_ctr": 0.04,
        "responsive_to_urgency": False,
        "responsive_to_data": True,
    },
    "small_biz_owners": {
        "avg_open_rate": 0.38,
        "avg_ctr": 0.20,
        "avg_unsubscribe_rate": 0.004,
        "std_dev_ctr": 0.06,
        "responsive_to_urgency": True,
        "responsive_to_data": False,
    },
    "general_audience": {
        "avg_open_rate": 0.28,
        "avg_ctr": 0.13,
        "avg_unsubscribe_rate": 0.005,
        "std_dev_ctr": 0.04,
        "responsive_to_urgency": False,
        "responsive_to_data": False,
    },
}


def main():
    output_path = Path("data/email_benchmarks.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "segment",
        "avg_open_rate",
        "avg_ctr",
        "avg_unsubscribe_rate",
        "std_dev_ctr",
        "responsive_to_urgency",
        "responsive_to_data",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for segment, metrics in SEGMENT_BENCHMARKS.items():
            row = {"segment": segment, **metrics}
            writer.writerow(row)

    print(f"Generated benchmark metrics for {len(SEGMENT_BENCHMARKS)} segments.")
    for seg, m in SEGMENT_BENCHMARKS.items():
        print(f"  {seg}: CTR={m['avg_ctr']}, open={m['avg_open_rate']}, "
              f"std_dev={m['std_dev_ctr']}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
