"""Stage schema-validated activity/metric candidates for human review.

This command does not produce analytical answers. It adds candidate records to the
latest immutable coverage run; ambiguous or low-confidence records remain in the
review queue and are excluded from exact aggregation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.activity_extract import extract_candidates_for_batch
from app.activity_store import get_latest_run
from app.config import ACTIVITY_DB_PATH, INDEX_PATH


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", action="append", help="Limit extraction to a state code; may be repeated.")
    parser.add_argument("--max-batches", type=int, default=0, help="Maximum batches to process; 0 means all.")
    parser.add_argument("--batch-size", type=int, default=4, help="Indexed chunks per LLM extraction request.")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")

    run = get_latest_run(ACTIVITY_DB_PATH)
    if not run:
        raise SystemExit("No coverage run found. Run scripts/ingest_pdfs.py first.")
    documents = json.loads(INDEX_PATH.read_text(encoding="utf-8")).get("documents", [])
    states = {state.upper() for state in args.state or []}
    if states:
        documents = [doc for doc in documents if str(doc.get("state", "")).upper() in states]

    totals = {"activities": 0, "metrics": 0, "invalid": 0, "batches": 0}
    for start in range(0, len(documents), args.batch_size):
        if args.max_batches and totals["batches"] >= args.max_batches:
            break
        result = extract_candidates_for_batch(run["run_id"], documents[start : start + args.batch_size])
        totals["batches"] += 1
        for key in ("activities", "metrics", "invalid"):
            totals[key] += int(result.get(key, 0))
        print(f"Batch {totals['batches']}: {result}")
    print({"run_id": run["run_id"], **totals})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
