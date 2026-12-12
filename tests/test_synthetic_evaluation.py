import json
import hashlib

import joblib
import numpy as np
import pandas as pd
import pytest

from src.feature_engine import FEATURE_COLUMNS, extract_business_features
from src.synthetic_evaluation import (
    _embedded_text_row_positions,
    evaluate_review_level_scenarios,
    inject_reviewer_concentration,
    inject_similar_text_reviews,
    inject_sudden_review_burst,
    _write_csv_atomically,
)
from src.modeling import model_matrix, split_businesses


class StubEncoder:
    def __init__(self):
        self.encoded_texts = []

    def encode(self, texts, **kwargs):
        self.encoded_texts.extend(texts)
        vectors = []
        for text in texts:
            if text.startswith(("My visit", "The visit", "My overall", "The overall", "My time", "The time", "Coming", "The experience")):
                vectors.append([1.0, 0.0])
            elif text.endswith("-east"):
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


class SemanticScoreModel:
    def decision_function(self, matrix):
        return 1.0 - matrix["semantic_similarity"].to_numpy()


def review_rows(business_id="business-1", count=20, text_count=4):
    return [
        {
            "gmap_id": business_id,
            "user_id": f"reviewer-{index}",
            "rating": 5 if index % 2 else 4,
            "text": ("control-east" if index % 2 else "control-west") if index < text_count else None,
            "time": 1_600_000_000_000 + index * 86_400_000,
        }
        for index in range(count)
    ]


def test_burst_injects_clustered_events_and_recomputes_related_features():
    original = review_rows(count=20, text_count=4)
    untouched = [dict(row) for row in original]
    injected, parameters = inject_sudden_review_burst(original, "business-1")
    repeated, _ = inject_sudden_review_burst(original, "business-1")
    assert len(injected) == 25
    assert injected == repeated
    assert original == untouched
    added = injected[len(original):]
    assert len({row["time"] // 86_400_000 for row in added}) == 1
    assert all(row["text"] is None and row["user_id"].startswith("synthetic-burst-") for row in added)
    control_features = extract_business_features("business-1", original, StubEncoder())
    injected_features = extract_business_features("business-1", injected, StubEncoder())
    assert injected_features["review_count"] == control_features["review_count"] + 5
    assert injected_features["max_daily_ratio"] > control_features["max_daily_ratio"]
    assert parameters["injected_reviews"] == 5


def test_reviewer_concentration_is_seeded_and_recalculates_reviewer_features():
    original = review_rows(count=20, text_count=4)
    injected, parameters = inject_reviewer_concentration(original, "business-1", seed=17)
    repeated, _ = inject_reviewer_concentration(original, "business-1", seed=17)
    assert injected == repeated
    assert original != injected
    assert len(injected) == len(original)
    assert sum(str(row["user_id"]).startswith("synthetic-concentrated-") for row in injected) == 4
    control_features = extract_business_features("business-1", original, StubEncoder())
    injected_features = extract_business_features("business-1", injected, StubEncoder())
    assert injected_features["unique_reviewers"] < control_features["unique_reviewers"]
    assert injected_features["reviewer_diversity"] < control_features["reviewer_diversity"]
    assert parameters["existing_reviews_reassigned"] == 4


def test_reviewer_concentration_preserves_missing_ids_and_recalculates_coverage():
    original = review_rows(count=10, text_count=4)
    original[1]["user_id"] = None
    original[8]["user_id"] = "   "
    injected, _ = inject_reviewer_concentration(original, "business-1", seed=17, fraction=0.3)
    assert injected[1]["user_id"] is None
    assert injected[8]["user_id"] == "   "
    before = extract_business_features("business-1", original, StubEncoder())
    after = extract_business_features("business-1", injected, StubEncoder())
    assert after["reviewer_id_coverage"] == before["reviewer_id_coverage"]
    assert after["unique_reviewers"] < before["unique_reviewers"]


def test_semantic_scenario_replaces_the_exact_embedded_sample_with_unique_texts():
    original = review_rows(count=150, text_count=120)
    injected, parameters = inject_similar_text_reviews(
        original, "business-1", feature_seed=42, scenario_seed=42,
    )
    positions = set(_embedded_text_row_positions(original, "business-1", 42))
    assert len(injected) == len(original)
    assert original == review_rows(count=150, text_count=120)
    assert len(positions) == 100
    assert all(injected[index]["text"] != original[index]["text"] for index in positions)
    assert all(injected[index] == original[index] for index in range(len(original)) if index not in positions)
    variants = [injected[index]["text"] for index in positions]
    assert len(set(variants)) == len(variants)
    assert parameters["reviews_with_text_replaced"] == 100

    encoder = StubEncoder()
    features = extract_business_features("business-1", injected, encoder, seed=42)
    assert features["texts_embedded"] == 100
    assert features["similarity_pairs_evaluated"] == 1_000
    assert features["semantic_similarity"] == 1.0
    assert features["high_similarity_ratio"] == 1.0
    assert len(encoder.encoded_texts) == 100


def test_end_to_end_synthetic_evaluation_reuses_controls_and_stored_threshold(tmp_path):
    raw_path = tmp_path / "reviews.jsonl"
    feature_path = tmp_path / "business_features.csv"
    split_path = tmp_path / "model_results.csv"
    model_path = tmp_path / "model_bundle.joblib"
    output_path = tmp_path / "synthetic_eval.csv"
    rows = []
    for business_index in range(4):
        rows.extend(review_rows(f"business-{business_index}", count=20, text_count=4))
    raw_bytes = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
    raw_path.write_bytes(raw_bytes)
    encoder = StubEncoder()
    original_features = pd.DataFrame([
        extract_business_features(f"business-{index}", review_rows(f"business-{index}", 20, 4), encoder)
        for index in range(4)
    ])
    original_features.to_csv(feature_path, index=False)
    train, test = split_businesses(original_features, seed=42)
    split_by_id = {
        **{business_id: "train" for business_id in train["business_id"].astype(str)},
        **{business_id: "test" for business_id in test["business_id"].astype(str)},
    }
    pd.DataFrame({"business_id": list(split_by_id), "split": list(split_by_id.values())}).to_csv(split_path, index=False)
    feature_hash = hashlib.sha256(feature_path.read_bytes()).hexdigest()
    manifest_path = feature_path.with_suffix(feature_path.suffix + ".manifest.json")
    manifest_data = {
        "manifest_version": 1,
        "feature_csv_sha256": feature_hash,
        "source_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "feature_seed": 42,
        "feature_columns": FEATURE_COLUMNS,
    }
    manifest_path.write_text(json.dumps(manifest_data, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    fixed_threshold = float(np.quantile(
        SemanticScoreModel().decision_function(model_matrix(train)), 0.05,
    ))
    joblib.dump({
        "model": SemanticScoreModel(),
        "feature_columns": FEATURE_COLUMNS,
        "threshold": fixed_threshold,
        "seed": 42,
        "training_reference": model_matrix(train).to_dict(orient="list"),
        "provenance": {
            "feature_csv_sha256": feature_hash,
            "feature_manifest_sha256": manifest_hash,
            "feature_build_manifest": manifest_data,
            "train_business_ids": sorted(train["business_id"].astype(str).tolist()),
            "test_business_ids": sorted(test["business_id"].astype(str).tolist()),
            "split_seed": 42,
        },
    }, model_path)

    before = pd.read_csv(feature_path)
    result = evaluate_review_level_scenarios(
        raw_path, feature_path, split_path, model_path, output_path,
        feature_seed=42, scenario_seed=42, sentence_model=StubEncoder(),
    )
    after = pd.read_csv(feature_path)
    pd.testing.assert_frame_equal(before, after)
    assert len(result) == 3
    assert set(result["businesses_evaluated"]) == {len(test)}
    assert set(result["training_derived_threshold"]) == {fixed_threshold}
    assert result["artifact_provenance_status"].str.contains("raw source hash verified").all()
    semantic = result.loc[result["scenario"] == "review_level_synthetic_semantic_similarity"].iloc[0]
    assert semantic["control_flag_rate_percent"] == 0
    assert semantic["injected_flag_rate_percent"] == 100
    assert semantic["flag_rate_change_percentage_points"] == 100
    assert output_path.is_file()
    with pytest.raises(FileExistsError):
        evaluate_review_level_scenarios(
            raw_path, feature_path, split_path, model_path, output_path,
            feature_seed=42, scenario_seed=42, sentence_model=StubEncoder(),
        )
    with pytest.raises(ValueError, match="Feature seed"):
        evaluate_review_level_scenarios(
            raw_path, feature_path, split_path, model_path, tmp_path / "wrong-seed.csv",
            feature_seed=43, scenario_seed=42, sentence_model=StubEncoder(),
        )
    raw_path.write_bytes(raw_bytes + b"\n")
    with pytest.raises(ValueError, match="Raw JSONL hash"):
        evaluate_review_level_scenarios(
            raw_path, feature_path, split_path, model_path, tmp_path / "mismatched.csv",
            feature_seed=42, scenario_seed=42, sentence_model=StubEncoder(),
        )


def test_artifact_checks_reject_split_and_provenance_mismatches(tmp_path):
    raw_path = tmp_path / "reviews.jsonl"
    feature_path = tmp_path / "business_features.csv"
    split_path = tmp_path / "model_results.csv"
    model_path = tmp_path / "model_bundle.joblib"
    output_path = tmp_path / "synthetic_eval.csv"
    rows = []
    for business_index in range(4):
        rows.extend(review_rows(f"business-{business_index}", count=20, text_count=4))
    raw_bytes = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
    raw_path.write_bytes(raw_bytes)
    feature_rows = [
        extract_business_features(f"business-{index}", review_rows(f"business-{index}", 20, 4), StubEncoder())
        for index in range(4)
    ]
    features = pd.DataFrame(feature_rows)
    features.to_csv(feature_path, index=False)
    train, test = split_businesses(features, seed=42)
    split_map = {
        **{business_id: "train" for business_id in train["business_id"].astype(str)},
        **{business_id: "test" for business_id in test["business_id"].astype(str)},
    }
    split_frame = pd.DataFrame({"business_id": list(split_map), "split": list(split_map.values())})
    split_frame.to_csv(split_path, index=False)
    feature_hash = hashlib.sha256(feature_path.read_bytes()).hexdigest()
    bundle = {
        "model": SemanticScoreModel(), "feature_columns": FEATURE_COLUMNS,
        "threshold": float(np.quantile(
            SemanticScoreModel().decision_function(model_matrix(train)), 0.05,
        )), "seed": 42,
        "training_reference": model_matrix(train).to_dict(orient="list"),
        "provenance": {
            "feature_csv_sha256": feature_hash,
            "feature_manifest_sha256": None,
            "train_business_ids": sorted(train["business_id"].astype(str).tolist()),
            "test_business_ids": sorted(test["business_id"].astype(str).tolist()),
            "split_seed": 42,
        },
    }
    joblib.dump(bundle, model_path)

    wrong_split = split_frame.copy()
    wrong_split.loc[wrong_split.index[0], "split"] = "test" if wrong_split.loc[wrong_split.index[0], "split"] == "train" else "train"
    wrong_split.to_csv(split_path, index=False)
    with pytest.raises(ValueError, match="deterministic split"):
        evaluate_review_level_scenarios(raw_path, feature_path, split_path, model_path, output_path)

    split_frame.to_csv(split_path, index=False)
    bundle["provenance"]["feature_csv_sha256"] = "0" * 64
    joblib.dump(bundle, model_path)
    with pytest.raises(ValueError, match="hash does not match"):
        evaluate_review_level_scenarios(raw_path, feature_path, split_path, model_path, output_path)

    bundle["provenance"]["feature_csv_sha256"] = feature_hash
    joblib.dump(bundle, model_path)
    unknown_id_split = split_frame.copy()
    unknown_id_split.loc[unknown_id_split.index[0], "business_id"] = "not-in-features"
    unknown_id_split.to_csv(split_path, index=False)
    with pytest.raises(ValueError, match="ID sets do not match"):
        evaluate_review_level_scenarios(raw_path, feature_path, split_path, model_path, output_path)


def test_atomic_csv_publish_and_preserves_existing_output(tmp_path):
    output_path = tmp_path / "results.csv"
    frame = pd.DataFrame({"scenario": ["control"], "rate": [1.5]})
    _write_csv_atomically(frame, output_path)
    pd.testing.assert_frame_equal(pd.read_csv(output_path), frame)

    original_bytes = output_path.read_bytes()
    with pytest.raises(FileExistsError):
        _write_csv_atomically(pd.DataFrame({"scenario": ["overwrite"]}), output_path)
    assert output_path.read_bytes() == original_bytes


def test_atomic_csv_write_failure_leaves_no_partial_final_or_temp_file(tmp_path, monkeypatch):
    output_path = tmp_path / "failed.csv"

    def fail_after_partial_write(self, destination, index=False):
        destination.write("partial")
        raise OSError("simulated disk write failure")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_after_partial_write)
    with pytest.raises(OSError, match="simulated disk write failure"):
        _write_csv_atomically(pd.DataFrame({"x": [1]}), output_path)
    assert not output_path.exists()
    assert list(tmp_path.glob(".failed.csv.*.tmp")) == []
