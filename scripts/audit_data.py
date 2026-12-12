"""Stream a JSONL dataset and write factual data quality statistics."""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ("gmap_id", "user_id", "rating", "text", "time")


def audit_file(input_path: Path, output_path: Path, min_reviews: int = 10) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="review-dna-audit-") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "audit.sqlite")
        connection.execute("CREATE TABLE counts (business_id TEXT PRIMARY KEY, review_count INTEGER NOT NULL)")
        total = valid_json = invalid_json = business_records = 0
        missing = Counter()
        invalid_ratings = invalid_timestamps = reviewer_ids = valid_timestamps = 0
        timestamp_min = timestamp_max = None
        business_batch = []
        with input_path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                total += 1
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("JSON record must be an object")
                except (json.JSONDecodeError, ValueError):
                    invalid_json += 1
                    continue
                valid_json += 1
                for field in FIELDS:
                    value = row.get(field)
                    if value is None or (isinstance(value, str) and not value.strip()):
                        missing[field] += 1
                business_id = row.get("gmap_id")
                if isinstance(business_id, str) and business_id.strip():
                    business_records += 1
                    business_batch.append((business_id.strip(),))
                user_id = row.get("user_id")
                if user_id is not None and str(user_id).strip():
                    reviewer_ids += 1
                try:
                    rating = float(row.get("rating"))
                    if not math.isfinite(rating) or rating not in {1, 2, 3, 4, 5}:
                        invalid_ratings += 1
                except (TypeError, ValueError):
                    invalid_ratings += 1
                try:
                    timestamp_ms = float(row.get("time"))
                    if not math.isfinite(timestamp_ms):
                        raise ValueError
                    time = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
                    valid_timestamps += 1
                    timestamp_min = time if timestamp_min is None or time < timestamp_min else timestamp_min
                    timestamp_max = time if timestamp_max is None or time > timestamp_max else timestamp_max
                except (TypeError, ValueError, OverflowError, OSError):
                    invalid_timestamps += 1
                if total % 100_000 == 0:
                    connection.executemany(
                        "INSERT INTO counts VALUES (?, 1) ON CONFLICT(business_id) DO UPDATE SET review_count=review_count+1",
                        business_batch,
                    )
                    business_batch.clear()
                    connection.commit()
                    print(f"Processed {total:,} lines...", flush=True)
        if business_batch:
            connection.executemany(
                "INSERT INTO counts VALUES (?, 1) ON CONFLICT(business_id) DO UPDATE SET review_count=review_count+1",
                business_batch,
            )
        connection.commit()
        connection.execute("CREATE INDEX IF NOT EXISTS counts_by_reviews ON counts(review_count)")
        businesses = connection.execute("SELECT COUNT(*) FROM counts").fetchone()[0]
        eligible = connection.execute("SELECT COUNT(*) FROM counts WHERE review_count >= ?", (min_reviews,)).fetchone()[0]
        def percentile(p: float):
            if not businesses:
                return None
            offset = min(businesses - 1, max(0, math.ceil(p * businesses) - 1))
            value = connection.execute("SELECT review_count FROM counts ORDER BY review_count LIMIT 1 OFFSET ?", (offset,)).fetchone()
            return int(value[0]) if value else None
        result = {
            "input_path": str(input_path), "min_reviews_per_business": min_reviews,
            "total_records_processed": total, "valid_json_records": valid_json,
            "invalid_json_records": invalid_json, "records_with_business_id": business_records,
            "unique_businesses": businesses,
            "missing_values": {field: {"count": missing[field], "percentage_of_valid_json": round(100 * missing[field] / valid_json, 4) if valid_json else 0.0} for field in FIELDS},
            "valid_rating_records": valid_json - invalid_ratings, "invalid_rating_records": invalid_ratings,
            "valid_timestamp_records": valid_timestamps, "invalid_timestamp_records": invalid_timestamps,
            "timestamp_coverage": round(valid_timestamps / valid_json, 6) if valid_json else 0.0,
            "timestamp_range_utc": {"start": timestamp_min.isoformat() if timestamp_min else None,
                                    "end": timestamp_max.isoformat() if timestamp_max else None},
            "reviewer_id_records": reviewer_ids,
            "reviewer_id_coverage": round(reviewer_ids / valid_json, 6) if valid_json else 0.0,
            "review_count_distribution_per_business": {"min": percentile(0), "median": percentile(.5), "p95": percentile(.95), "max": percentile(1)},
            "businesses_passing_minimum_review_threshold": eligible,
        }
        output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        connection.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/raw/review-California_10.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/data_audit.json"))
    parser.add_argument("--min-reviews", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(audit_file(args.input, args.output, args.min_reviews), indent=2))


if __name__ == "__main__":
    main()
