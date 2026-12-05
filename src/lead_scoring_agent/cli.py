import argparse
import os
import sys

from .config import load_config
from .pipeline import load_leads, run


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify and score inbound leads with an LLM agent.")
    parser.add_argument("--input", default="data/sample_leads.csv", help="CSV with leads")
    parser.add_argument("--config", default="data/categories.yaml", help="Categories and scoring criteria")
    parser.add_argument("--output-dir", default="output", help="Where results.csv and decisions.jsonl go")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N leads")
    args = parser.parse_args()

    leads = load_leads(args.input)[: args.limit]
    if not leads:
        sys.exit("No leads found.")
    results = run(leads, load_config(args.config), args.output_dir)

    review = sum(r.needs_review for r in results)
    print(f"\nDone: {len(results)} leads, {review} flagged for review.")
    print(f"Results: {os.path.join(args.output_dir, 'results.csv')}")
    print(f"Decision log: {os.path.join(args.output_dir, 'decisions.jsonl')}")


if __name__ == "__main__":
    main()
