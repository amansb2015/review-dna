"""Business-level feature calculations for Review DNA."""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timezone
from hashlib import blake2b
from itertools import combinations
from typing import Any, Iterable

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
MIN_REVIEWS_FOR_BUSINESS = 10
MAX_TEXTS_PER_BUSINESS = 100
MAX_PAIRS_PER_BUSINESS = 1_000
HIGH_SIMILARITY_THRESHOLD = 0.80
RANDOM_SEED = 42

FEATURE_COLUMNS = [
    "review_count", "unique_reviewers", "reviewer_diversity",
    "average_rating", "rating_std", "five_star_ratio", "four_star_ratio",
    "three_star_ratio", "two_star_ratio", "text_review_count",
    "average_text_length", "semantic_similarity", "high_similarity_ratio",
    "texts_embedded", "similarity_pairs_evaluated", "max_daily_ratio",
    "timestamp_coverage", "reviewer_id_coverage", "text_coverage",
]


def _valid_rating(value: Any) -> float | None:
    try:
        rating = float(value)
    except (TypeError, ValueError):
        return None
    return rating if np.isfinite(rating) and rating in {1, 2, 3, 4, 5} else None


def _valid_timestamp(value: Any) -> datetime | None:
    try:
        # Google Local Reviews stores epoch milliseconds.
        timestamp_ms = float(value)
        if not math.isfinite(timestamp_ms):
            return None
        return datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def sample_business_ids(business_ids: Iterable[str], max_businesses: int, seed: int = RANDOM_SEED) -> list[str]:
    """Sample a pre-deduplicated ID stream with O(max_businesses) memory."""
    import random

    if max_businesses < 1:
        raise ValueError("max_businesses must be positive")
    rng = random.Random(seed)
    reservoir: list[str] = []
    seen_count = 0
    for item in business_ids:
        business_id = str(item)
        if seen_count < max_businesses:
            reservoir.append(business_id)
        else:
            # Input IDs are expected to be distinct (as in the SQLite query).
            index = rng.randrange(seen_count + 1)
            if index < max_businesses:
                reservoir[index] = business_id
        seen_count += 1
    return reservoir


def _sample_pair_indices(n: int, max_pairs: int, seed: int) -> list[tuple[int, int]]:
    total = n * (n - 1) // 2
    if total == 0:
        return []
    if total <= max_pairs:
        return list(combinations(range(n), 2))
    rng = np.random.default_rng(seed)
    flat = np.sort(rng.choice(total, size=max_pairs, replace=False))
    # Map lexicographic upper-triangle offsets to (i, j), without building n² arrays.
    starts = np.array([i * (2 * n - i - 1) // 2 for i in range(n - 1)])
    i_values = np.searchsorted(starts, flat, side="right") - 1
    return [(int(i), int(i + (k - starts[i]) + 1)) for k, i in zip(flat, i_values)]


def semantic_features(texts: list[str], model: Any | None, seed: int = RANDOM_SEED,
                      max_texts: int = MAX_TEXTS_PER_BUSINESS,
                      max_pairs: int = MAX_PAIRS_PER_BUSINESS) -> dict[str, float | int]:
    """Compute sampled cosine similarity over normalized sentence embeddings."""
    clean = [str(text).strip() for text in texts if text is not None and str(text).strip()]
    if len(clean) > max_texts:
        rng = np.random.default_rng(seed)
        selected = np.sort(rng.choice(len(clean), max_texts, replace=False))
        clean = [clean[int(i)] for i in selected]
    pairs = _sample_pair_indices(len(clean), max_pairs, seed)
    if model is None or not clean:
        return {"semantic_similarity": 0.0, "high_similarity_ratio": 0.0,
                "texts_embedded": 0, "similarity_pairs_evaluated": 0}
    embeddings = model.encode(clean, batch_size=32, convert_to_numpy=True,
                              normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if not pairs:
        return {"semantic_similarity": 0.0, "high_similarity_ratio": 0.0,
                "texts_embedded": len(clean), "similarity_pairs_evaluated": 0}
    similarities = np.fromiter((float(np.dot(embeddings[i], embeddings[j])) for i, j in pairs),
                               dtype=np.float32, count=len(pairs))
    return {"semantic_similarity": float(np.mean(similarities)),
            "high_similarity_ratio": float(np.mean(similarities >= HIGH_SIMILARITY_THRESHOLD)),
            "texts_embedded": len(clean), "similarity_pairs_evaluated": len(pairs)}


def extract_business_features(business_id: str, reviews: Iterable[dict[str, Any]],
                              model: Any | None = None, seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Calculate valid-observation features and explicit coverage values."""
    rows = list(reviews)
    count = len(rows)
    ratings = [r for row in rows if (r := _valid_rating(row.get("rating"))) is not None]
    reviewers = [str(row.get("user_id")).strip() for row in rows
                 if row.get("user_id") is not None and str(row.get("user_id")).strip()]
    texts = [str(row.get("text")).strip() for row in rows
             if row.get("text") is not None and str(row.get("text")).strip()]
    timestamps = [t for row in rows if (t := _valid_timestamp(row.get("time"))) is not None]
    rating_counts = {rating: sum(value == rating for value in ratings) for rating in range(1, 6)}
    id_seed = int.from_bytes(blake2b(str(business_id).encode("utf-8"), digest_size=4).digest(), "big")
    semantic = semantic_features(texts, model, seed=(seed + id_seed) % (2 ** 32))
    max_daily_ratio = 0.0
    if timestamps:
        days = Counter(t.date() for t in timestamps)
        max_daily_ratio = max(days.values()) / len(timestamps)
    return {
        "business_id": str(business_id), "review_count": count,
        "unique_reviewers": len(set(reviewers)),
        "reviewer_diversity": len(set(reviewers)) / len(reviewers) if reviewers else 0.0,
        "average_rating": float(np.mean(ratings)) if ratings else 0.0,
        "rating_std": float(np.std(ratings, ddof=0)) if ratings else 0.0,
        **{f"{name}_star_ratio": rating_counts[value] / len(ratings) if ratings else 0.0
           for value, name in ((5, "five"), (4, "four"), (3, "three"), (2, "two"))},
        "text_review_count": len(texts),
        "average_text_length": float(np.mean([len(text) for text in texts])) if texts else 0.0,
        **semantic, "max_daily_ratio": max_daily_ratio,
        "timestamp_coverage": len(timestamps) / count if count else 0.0,
        "reviewer_id_coverage": len(reviewers) / count if count else 0.0,
        "text_coverage": len(texts) / count if count else 0.0,
    }
