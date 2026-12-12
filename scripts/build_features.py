"""Build a deterministic complete-business sample from a JSONL review file."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd

from src.feature_engine import FEATURE_COLUMNS, MODEL_NAME, MIN_REVIEWS_FOR_BUSINESS, extract_business_features


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_feature_manifest(output_path: Path, input_path: Path, frame: pd.DataFrame,
                            max_businesses: int, min_reviews: int, seed: int,
                            source_sha256: str) -> None:
    manifest = {
        "manifest_version": 1,
        "feature_csv_sha256": _sha256_file(output_path),
        "source_sha256": source_sha256,
        "feature_seed": seed,
        "max_businesses": max_businesses,
        "min_reviews": min_reviews,
        "businesses_written": len(frame),
        "feature_columns": FEATURE_COLUMNS,
        "source_path": str(input_path),
    }
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def build_features(input_path: Path, output_path: Path, max_businesses: int = 5_000,
                   min_reviews: int = MIN_REVIEWS_FOR_BUSINESS, seed: int = 42,
                   model=None) -> pd.DataFrame:
    if max_businesses < 1 or min_reviews < 1:
        raise ValueError("max_businesses and min_reviews must be positive")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="review-dna-build-") as temp_dir:
        db = sqlite3.connect(Path(temp_dir) / "sample.sqlite")
        db.execute("CREATE TABLE counts (business_id TEXT PRIMARY KEY, review_count INTEGER NOT NULL)")
        # Pass 1: count complete histories. SQLite keeps the business index on disk.
        business_batch = []
        source_digest_first = hashlib.sha256()
        with input_path.open("rb") as source:
            for line_number, raw_line in enumerate(source, start=1):
                source_digest_first.update(raw_line)
                line = raw_line.decode("utf-8")
                try:
                    row = json.loads(line)
                    business_id = row.get("gmap_id") if isinstance(row, dict) else None
                    if isinstance(business_id, str) and business_id.strip():
                        business_batch.append((business_id.strip(),))
                except json.JSONDecodeError:
                    continue
                if line_number % 100_000 == 0:
                    db.executemany("INSERT INTO counts VALUES (?,1) ON CONFLICT(business_id) DO UPDATE SET review_count=review_count+1", business_batch)
                    business_batch.clear()
                    db.commit()
                    print(f"Counted {line_number:,} records...", flush=True)
        if business_batch:
            db.executemany("INSERT INTO counts VALUES (?,1) ON CONFLICT(business_id) DO UPDATE SET review_count=review_count+1", business_batch)
        db.commit()
        qualifying = db.execute("SELECT business_id FROM counts WHERE review_count >= ? ORDER BY business_id", (min_reviews,))
        rng = random.Random(seed)
        selected: list[str] = []
        for index, (business_id,) in enumerate(qualifying):
            if index < max_businesses:
                selected.append(business_id)
            else:
                replacement = rng.randrange(index + 1)
                if replacement < max_businesses:
                    selected[replacement] = business_id
        selected_set = set(selected)
        source_sha256 = source_digest_first.hexdigest()
        if not selected:
            frame = pd.DataFrame()
            frame.to_csv(output_path, index=False)
            _write_feature_manifest(output_path, input_path, frame, max_businesses, min_reviews, seed, source_sha256)
            return frame
        db.execute("CREATE TABLE selected_reviews (business_id TEXT, payload TEXT)")
        # Pass 2: retain every valid JSONL record belonging to selected businesses.
        review_batch = []
        source_digest_second = hashlib.sha256()
        with input_path.open("rb") as source:
            for line_number, raw_line in enumerate(source, start=1):
                source_digest_second.update(raw_line)
                line = raw_line.decode("utf-8")
                try:
                    row = json.loads(line)
                    business_id = row.get("gmap_id") if isinstance(row, dict) else None
                except json.JSONDecodeError:
                    continue
                if isinstance(business_id, str) and business_id.strip() in selected_set:
                    review_batch.append((business_id.strip(), line))
                    if len(review_batch) >= 5_000:
                        db.executemany("INSERT INTO selected_reviews VALUES (?, ?)", review_batch)
                        review_batch.clear()
                if line_number % 100_000 == 0:
                    if review_batch:
                        db.executemany("INSERT INTO selected_reviews VALUES (?, ?)", review_batch)
                        review_batch.clear()
                    db.commit()
                    print(f"Collected selected reviews from {line_number:,} records...", flush=True)
        if source_digest_second.hexdigest() != source_sha256:
            raise ValueError("Raw JSONL changed between the two feature-building passes")
        if review_batch:
            db.executemany("INSERT INTO selected_reviews VALUES (?, ?)", review_batch)
        db.commit()
        db.execute("CREATE INDEX selected_reviews_by_business ON selected_reviews(business_id)")
        db.commit()
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(MODEL_NAME)
        features = []
        cursor = db.execute("SELECT DISTINCT business_id FROM selected_reviews ORDER BY business_id")
        for (business_id,) in cursor:
            rows = [json.loads(payload) for (payload,) in db.execute(
                "SELECT payload FROM selected_reviews WHERE business_id=?", (business_id,))]
            if len(rows) >= min_reviews:
                features.append(extract_business_features(business_id, rows, model, seed=seed))
        frame = pd.DataFrame(features)
        frame.to_csv(output_path, index=False)
        _write_feature_manifest(output_path, input_path, frame, max_businesses, min_reviews, seed, source_sha256)
        db.close()
        return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/raw/review-California_10.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/business_features.csv"))
    parser.add_argument("--max-businesses", type=int, default=5_000)
    parser.add_argument("--min-reviews", type=int, default=MIN_REVIEWS_FOR_BUSINESS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    frame = build_features(args.input, args.output, args.max_businesses, args.min_reviews, args.seed)
    print(f"Wrote {len(frame):,} business feature rows to {args.output}")


if __name__ == "__main__":
    main()
