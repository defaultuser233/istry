import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

DECISIONS = {
    "accept": "accepted",
    "reject": "rejected",
    "needs_more_info": "needs_more_info",
}
EXTRA_FIELDS = ["reviewer", "reviewed_at_utc", "review_reason", "validation_queue"]


def read_queue(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader), list(reader.fieldnames or [])


def write_queue(path, rows, fieldnames):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def update_review(
    queue_path,
    query_index,
    product,
    decision,
    reviewer,
    reason,
    output_path=None,
    experiment_queue=None,
    override_low_confidence=False,
):
    if decision not in DECISIONS:
        raise ValueError(f"Unknown decision: {decision}")
    if not reviewer.strip():
        raise ValueError("Reviewer name is required")
    rows, fieldnames = read_queue(queue_path)
    for field in EXTRA_FIELDS:
        if field not in fieldnames:
            fieldnames.append(field)
    matched = 0
    timestamp = datetime.now(timezone.utc).isoformat()
    for row in rows:
        if str(row.get("query_index")) == str(query_index) and row.get("candidate_product") == product:
            low_confidence = str(row.get("low_confidence", "")).strip().lower() in ("true", "1", "yes")
            if decision == "accept" and low_confidence and not override_low_confidence:
                raise ValueError("Low-confidence candidate requires explicit override after manual chemistry review")
            row["review_status"] = DECISIONS[decision]
            row["reviewer"] = reviewer
            row["reviewed_at_utc"] = timestamp
            row["review_reason"] = reason
            row["validation_queue"] = "queued" if decision == "accept" else ""
            if decision == "accept":
                row["experiment_status"] = "queued_for_experiment"
            elif row.get("experiment_status") in ("", None, "not_tested"):
                row["experiment_status"] = "not_tested"
            matched += 1
    if matched == 0:
        raise ValueError(f"No candidate matched query={query_index}, product={product}")
    queue_path = Path(output_path or queue_path)
    write_queue(queue_path, rows, fieldnames)
    queued = [row for row in rows if row.get("validation_queue") == "queued"]
    if experiment_queue is not None:
        queue_file = Path(experiment_queue)
        if queued:
            write_queue(queue_file, queued, fieldnames)
        elif queue_file.exists():
            queue_file.unlink()
    return {"updated": matched, "decision": DECISIONS[decision], "queued_for_experiment": len(queued)}


def main():
    parser = argparse.ArgumentParser(description="Record human review decisions for discovery candidates")
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--query-index", type=int, required=True)
    parser.add_argument("--product", required=True)
    parser.add_argument("--decision", choices=tuple(DECISIONS), required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--reason", default="")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--experiment-queue", type=Path)
    parser.add_argument(
        "--override-low-confidence",
        action="store_true",
        help="Explicitly accept a candidate flagged low_confidence after manual review",
    )
    args = parser.parse_args()
    result = update_review(
        args.queue,
        args.query_index,
        args.product,
        args.decision,
        args.reviewer,
        args.reason,
        args.output,
        args.experiment_queue,
        override_low_confidence=args.override_low_confidence,
    )
    print(result)


if __name__ == "__main__":
    main()
