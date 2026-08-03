"""List or resolve the human-review queue for an activity extraction run."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.activity_store import get_latest_run, list_open_review_items, resolve_review_item


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id")
    parser.add_argument("--accept", type=int, metavar="REVIEW_ID")
    parser.add_argument("--reject", type=int, metavar="REVIEW_ID")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    if args.accept and args.reject:
        raise SystemExit("Choose either --accept or --reject, not both.")
    if args.accept or args.reject:
        resolve_review_item(args.accept or args.reject, "accepted" if args.accept else "rejected", args.note)
        print("Review decision saved.")
        return 0
    run = get_latest_run()
    run_id = args.run_id or (run or {}).get("run_id")
    if not run_id:
        raise SystemExit("No extraction run found.")
    for item in list_open_review_items(run_id):
        print(f"{item['review_id']}: {item['record_kind']} {item['record_id'] or ''} - {item['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
