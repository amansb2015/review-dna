import json

import numpy as np

from scripts.build_features import build_features
from src.feature_engine import extract_business_features, sample_business_ids, semantic_features


class StubEncoder:
    def encode(self, texts, **kwargs):
        # Identical strings share an identical unit vector.
        return np.array([[1.0, 0.0] if "same" in text else [0.0, 1.0] for text in texts], dtype=np.float32)


def test_valid_denominators_and_coverage():
    rows = [
        {"rating": 5, "user_id": "u1", "text": "hello", "time": 86_400_000},
        {"rating": 6, "user_id": None, "text": "  ", "time": None},
        {"rating": "bad", "user_id": "u1", "text": None, "time": "bad"},
        {"rating": 3, "user_id": "u2", "text": "world", "time": 172_800_000},
    ]
    result = extract_business_features("b", rows, StubEncoder())
    assert result["review_count"] == 4
    assert result["average_rating"] == 4
    assert result["five_star_ratio"] == .5
    assert result["reviewer_diversity"] == 2 / 3
    assert result["max_daily_ratio"] == .5
    assert result["timestamp_coverage"] == .5
    assert result["reviewer_id_coverage"] == .75
    assert result["text_coverage"] == .5


def test_missing_and_invalid_observations_are_safe():
    result = extract_business_features("b", [{"rating": 8, "time": 1e100}], None)
    assert result["average_rating"] == 0
    assert result["text_review_count"] == 0
    assert result["timestamp_coverage"] == 0


def test_business_sampling_is_deterministic_and_unique_input_is_sampled():
    ids = [f"b{i}" for i in range(100)]
    assert sample_business_ids(ids, 10, seed=7) == sample_business_ids(ids, 10, seed=7)
    assert len(set(sample_business_ids(ids, 10, seed=7))) == 10


def test_whole_business_sampling_retains_complete_history(tmp_path):
    raw = tmp_path / "reviews.jsonl"
    rows = ([{"gmap_id": "a", "rating": 5}] * 3 +
            [{"gmap_id": "b", "rating": 4}] * 4 +
            [{"gmap_id": "small", "rating": 5}])
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    output = tmp_path / "features.csv"
    frame = build_features(raw, output, max_businesses=1, min_reviews=2, seed=2, model=StubEncoder())
    assert len(frame) == 1
    assert int(frame.iloc[0]["review_count"]) in (3, 4)
    assert frame.iloc[0]["business_id"] in ("a", "b")
    manifest = json.loads(output.with_suffix(".csv.manifest.json").read_text(encoding="utf-8"))
    assert manifest["feature_seed"] == 2
    assert manifest["feature_csv_sha256"]
    assert manifest["source_sha256"]


def test_similarity_identical_text_and_single_text():
    identical = semantic_features(["same", "same", "same"], StubEncoder())
    assert identical["semantic_similarity"] == 1
    assert identical["high_similarity_ratio"] == 1
    assert identical["similarity_pairs_evaluated"] == 3
    single = semantic_features(["one"], StubEncoder())
    assert single["semantic_similarity"] == 0
    assert single["similarity_pairs_evaluated"] == 0


def test_pair_sampling_is_reproducible_and_bounded():
    from src.feature_engine import _sample_pair_indices
    first = _sample_pair_indices(100, 20, 4)
    assert first == _sample_pair_indices(100, 20, 4)
    assert len(first) == 20
    assert all(i < j for i, j in first)
