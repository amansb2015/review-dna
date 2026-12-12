"""Review-level controlled scenarios evaluated with the trained model bundle."""
from __future__ import annotations

import json
import hashlib
import math
import os
import random
import sqlite3
import tempfile
import warnings
from datetime import datetime, time as day_time, timedelta, timezone
from hashlib import blake2b
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import load

from src.feature_engine import (
    FEATURE_COLUMNS,
    MAX_TEXTS_PER_BUSINESS,
    MODEL_NAME,
    _valid_rating,
    _valid_timestamp,
    extract_business_features,
)
from src.modeling import model_matrix, split_businesses

DEFAULT_OUTPUT = Path("data/processed/review_level_synthetic_eval_results.csv")
BURST_RATE = 0.05
MIN_BURST_REVIEWS = 5
CONCENTRATED_REVIEWER_FRACTION = 0.20

_PARAPHRASE_BANK = tuple(
    f"{subject} was {quality}, with {detail}; {ending}."
    for subject, quality, detail, ending in product(
        (
            "My visit", "The visit", "My overall experience", "The overall experience",
            "My time here", "The time here", "Coming here", "The experience",
        ),
        ("pleasant", "enjoyable", "great", "lovely", "positive", "wonderful", "satisfying", "very nice"),
        (
            "friendly staff", "a welcoming team", "helpful employees", "attentive service",
            "kind people", "courteous staff", "a warm atmosphere", "thoughtful service",
        ),
        (
            "and I would gladly return", "and I would happily recommend this place",
            "which left a positive impression", "and I would visit again",
            "which made the visit more enjoyable", "and I would recommend the experience",
            "which made the experience feel special", "and I would be happy to come back",
        ),
    )
)


def _business_seed(business_id: str, seed: int) -> int:
    digest = int.from_bytes(blake2b(str(business_id).encode("utf-8"), digest_size=4).digest(), "big")
    return (int(seed) + digest) % (2**32)


def _fresh_synthetic_reviewer(existing: set[str], business_id: str, scenario: str) -> str:
    digest = blake2b(f"{scenario}:{business_id}".encode("utf-8"), digest_size=8).hexdigest()
    candidate = f"synthetic-{scenario}-{digest}"
    suffix = 0
    while candidate in existing:
        suffix += 1
        candidate = f"synthetic-{scenario}-{digest}-{suffix}"
    return candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _feature_manifest_path(feature_path: Path) -> Path:
    return feature_path.with_suffix(feature_path.suffix + ".manifest.json")


def _validate_artifacts(
    features: pd.DataFrame,
    split_results: pd.DataFrame,
    model_bundle: dict[str, Any],
    feature_path: Path,
    feature_seed: int,
) -> tuple[pd.DataFrame, list[str], str | None, str]:
    """Validate schema, cohort, deterministic split, and available provenance."""
    if model_bundle.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError("Model feature schema does not match the current feature extractor")
    required_split_columns = {"business_id", "split"}
    if not required_split_columns.issubset(split_results.columns):
        raise ValueError("Model results must contain business_id and split columns")
    if "business_id" not in features.columns or features["business_id"].isna().any():
        raise ValueError("Feature file must contain non-missing business_id values")
    if features["business_id"].astype(str).duplicated().any():
        raise ValueError("Feature file contains duplicate business IDs")
    if split_results["business_id"].isna().any() or split_results["business_id"].astype(str).duplicated().any():
        raise ValueError("Model results contain missing or duplicate business IDs")

    feature_index = features.assign(business_id=features["business_id"].astype(str)).set_index("business_id")
    split_ids = split_results["business_id"].astype(str)
    split_labels = split_results["split"].astype(str).str.strip().str.lower()
    if not set(split_labels).issubset({"train", "test"}):
        raise ValueError("Model results split values must be train or test")
    if set(feature_index.index) != set(split_ids):
        missing_features = sorted(set(split_ids) - set(feature_index.index))
        missing_splits = sorted(set(feature_index.index) - set(split_ids))
        raise ValueError(
            "Feature and model-result business ID sets do not match "
            f"(missing features: {missing_features[:3]}, missing split rows: {missing_splits[:3]})"
        )
    test_ids = split_results.loc[split_labels == "test", "business_id"].astype(str).tolist()
    if not test_ids:
        raise ValueError("Model results contain no held-out test businesses")

    model_seed = int(model_bundle.get("seed", 42))
    expected_train, expected_test = split_businesses(features, seed=model_seed)
    expected_labels = {
        **{business_id: "train" for business_id in expected_train["business_id"].astype(str)},
        **{business_id: "test" for business_id in expected_test["business_id"].astype(str)},
    }
    actual_labels = dict(zip(split_ids, split_labels))
    if actual_labels != expected_labels:
        raise ValueError("Model results split does not match the deterministic split of the feature file and model seed")

    reference = model_bundle.get("training_reference")
    if not isinstance(reference, dict):
        raise ValueError("Model bundle is missing its stored training reference features")
    expected_matrix = model_matrix(expected_train)
    for column in FEATURE_COLUMNS:
        if column not in reference or not np.array_equal(
            np.asarray(reference[column], dtype=float), expected_matrix[column].to_numpy(dtype=float),
        ):
            raise ValueError(f"Model training reference does not match feature data for {column}")
    reference_matrix = model_matrix(pd.DataFrame(reference))
    reference_scores = model_bundle["model"].decision_function(reference_matrix)
    expected_threshold = float(np.quantile(reference_scores, 0.05))
    if not np.isclose(float(model_bundle["threshold"]), expected_threshold, rtol=0.0, atol=1e-12):
        raise ValueError("Stored threshold does not match the 5th percentile of stored training scores")

    # Legacy bundles did not include run provenance. Their stored training matrix
    # lets us verify the fitted feature rows, but not the original CSV/build bytes.
    provenance = model_bundle.get("provenance")
    expected_source_hash = None
    provenance_status = "legacy: deterministic split and training reference checked; exact CSV/build/source identity unavailable"
    if provenance is None:
        warnings.warn(
            "Legacy model bundle: deterministic split, training features, and threshold match, but exact feature-file/build provenance cannot be verified.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        if not isinstance(provenance, dict) or not provenance.get("feature_csv_sha256"):
            raise ValueError("Model bundle provenance is incomplete; feature_csv_sha256 is required")
        current_feature_hash = _sha256_file(feature_path)
        if current_feature_hash != provenance["feature_csv_sha256"]:
            raise ValueError("Feature CSV hash does not match the model bundle provenance")
        if set(map(str, provenance.get("train_business_ids", []))) != set(expected_train["business_id"].astype(str)):
            raise ValueError("Training business IDs do not match model bundle provenance")
        if set(map(str, provenance.get("test_business_ids", []))) != set(expected_test["business_id"].astype(str)):
            raise ValueError("Held-out business IDs do not match model bundle provenance")

        manifest_path = _feature_manifest_path(feature_path)
        expected_manifest_hash = provenance.get("feature_manifest_sha256")
        if expected_manifest_hash:
            if not manifest_path.is_file() or _sha256_file(manifest_path) != expected_manifest_hash:
                raise ValueError("Feature build manifest is missing or does not match model bundle provenance")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("feature_csv_sha256") != current_feature_hash:
                raise ValueError("Feature build manifest does not match the current feature CSV")
            if provenance.get("feature_build_manifest") != manifest:
                raise ValueError("Feature build manifest contents do not match model bundle provenance")
            if manifest.get("feature_columns") != FEATURE_COLUMNS:
                raise ValueError("Feature build manifest schema does not match the current feature extractor")
            if int(manifest.get("feature_seed", -1)) != feature_seed:
                raise ValueError("Feature seed does not match the feature build manifest")
            expected_source_hash = manifest.get("source_sha256")
            provenance_status = "feature CSV, model split, build manifest, and feature seed verified"
            if not expected_source_hash:
                provenance_status += "; raw source identity unverified"
                warnings.warn(
                    "Feature build manifest has no raw-source digest; raw dataset identity cannot be verified.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            provenance_status = "feature CSV, model split, and training IDs verified; build seed/source identity unavailable"
            warnings.warn(
                "Model bundle matches this feature CSV, but no feature-build manifest is available to verify the feature seed or source dataset.",
                RuntimeWarning,
                stacklevel=2,
            )

    if provenance is not None and int(provenance.get("split_seed", -1)) != model_seed:
        raise ValueError("Model split seed does not match bundle provenance")
    return feature_index, test_ids, expected_source_hash, provenance_status


def _write_csv_atomically(frame: pd.DataFrame, output_path: Path) -> None:
    """Publish a fully flushed CSV atomically without replacing an existing file."""
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation output: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="") as destination:
            frame.to_csv(destination, index=False)
            destination.flush()
            os.fsync(destination.fileno())
        # Windows rename is atomic on the same volume and refuses an existing
        # destination. POSIX rename replaces files, so use create-only linking.
        if os.name == "nt":
            os.rename(temporary_path, output_path)
        else:
            os.link(temporary_path, output_path)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
        except OSError as cleanup_error:
            warnings.warn(f"Could not remove temporary evaluation file {temporary_path}: {cleanup_error}", RuntimeWarning)


def inject_sudden_review_burst(
    reviews: list[dict[str, Any]], business_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Append valid, textless events on one synthetic UTC day; leave input rows intact."""
    if not reviews:
        raise ValueError("Cannot inject a review burst into an empty business history")
    result = [dict(row) for row in reviews]
    burst_count = max(MIN_BURST_REVIEWS, math.ceil(len(result) * BURST_RATE))
    valid_times = [value for row in result if (value := _valid_timestamp(row.get("time"))) is not None]
    latest_day = max((value.date() for value in valid_times), default=datetime(2020, 1, 1).date())
    event_start = datetime.combine(latest_day + timedelta(days=1), day_time.min, tzinfo=timezone.utc)
    valid_ratings = [value for row in result if (value := _valid_rating(row.get("rating"))) is not None]
    ratings = valid_ratings or [5.0]
    existing_reviewers = {str(row.get("user_id")) for row in result if row.get("user_id") is not None}
    reviewer_prefix = _fresh_synthetic_reviewer(existing_reviewers, business_id, "burst")
    while any(f"{reviewer_prefix}-{index}" in existing_reviewers for index in range(burst_count)):
        reviewer_prefix += "-x"
    for index in range(burst_count):
        timestamp = event_start + timedelta(seconds=index)
        result.append({
            "gmap_id": business_id,
            "user_id": f"{reviewer_prefix}-{index}",
            "rating": ratings[index % len(ratings)],
            "text": None,
            "time": int(timestamp.timestamp() * 1000),
        })
    return result, {
        "injected_reviews": burst_count,
        "burst_rate": BURST_RATE,
        "minimum_injected_reviews": MIN_BURST_REVIEWS,
        "timestamp_cluster": "one UTC calendar day, consecutive seconds, beginning at 00:00 after the latest observed date",
        "ratings": "cycle through valid ratings already observed for the business (fallback 5 if none)",
        "reviewer_ids": "one unique deterministic synthetic reviewer per injected event",
        "text": "empty; event volume and text coverage are recomputed from review rows",
        "determinism": "derived from the original timestamps and business ID; no random seed is used",
    }


def inject_reviewer_concentration(
    reviews: list[dict[str, Any]], business_id: str, seed: int = 42,
    fraction: float = CONCENTRATED_REVIEWER_FRACTION,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reassign a seeded share of existing reviewer IDs to one synthetic account."""
    if not reviews:
        raise ValueError("Cannot concentrate reviewers in an empty business history")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    result = [dict(row) for row in reviews]
    valid_positions = [
        index for index, row in enumerate(result)
        if row.get("user_id") is not None and str(row.get("user_id")).strip()
    ]
    if len(valid_positions) < 2:
        return result, {
            "existing_reviews_reassigned": 0,
            "fraction_of_all_reviews_target": fraction,
            "fraction_of_valid_reviewer_rows_reassigned": 0.0,
            "shared_synthetic_reviewer_ids": 0,
            "selection": "unchanged because fewer than two valid reviewer IDs were available",
            "seed": seed,
        }
    reassigned = min(len(valid_positions), max(2, math.ceil(len(result) * fraction)))
    rng = random.Random(_business_seed(business_id, seed))
    positions = rng.sample(valid_positions, reassigned)
    existing = {str(row.get("user_id")) for row in result if row.get("user_id") is not None}
    reviewer_id = _fresh_synthetic_reviewer(existing, business_id, "concentrated")
    for position in positions:
        result[position]["user_id"] = reviewer_id
    return result, {
        "existing_reviews_reassigned": reassigned,
        "fraction_of_all_reviews_target": fraction,
        "fraction_of_valid_reviewer_rows_reassigned": reassigned / len(valid_positions),
        "shared_synthetic_reviewer_ids": 1,
        "selection": "deterministic sample without replacement within each business",
        "seed": seed,
    }


def _embedded_text_row_positions(
    reviews: list[dict[str, Any]], business_id: str, feature_seed: int,
) -> list[int]:
    """Mirror the existing deterministic text cap so injected text is guaranteed embedded."""
    text_rows = [
        index for index, row in enumerate(reviews)
        if row.get("text") is not None and str(row.get("text")).strip()
    ]
    if len(text_rows) > MAX_TEXTS_PER_BUSINESS:
        sample_seed = _business_seed(business_id, feature_seed)
        selected = np.sort(np.random.default_rng(sample_seed).choice(
            len(text_rows), MAX_TEXTS_PER_BUSINESS, replace=False,
        ))
        return [text_rows[int(position)] for position in selected]
    return text_rows


def inject_similar_text_reviews(
    reviews: list[dict[str, Any]], business_id: str, feature_seed: int = 42,
    scenario_seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replace only the texts selected by the production embedding cap with distinct paraphrases."""
    result = [dict(row) for row in reviews]
    positions = _embedded_text_row_positions(result, business_id, feature_seed)
    if len(positions) < 2:
        raise ValueError("Semantic similarity scenario requires at least two non-empty review texts")
    if len(positions) > len(_PARAPHRASE_BANK):
        raise ValueError("Paraphrase bank is smaller than the selected text sample")
    rng = random.Random(_business_seed(business_id, scenario_seed))
    variants = rng.sample(_PARAPHRASE_BANK, len(positions))
    if len(set(variants)) != len(variants):
        raise RuntimeError("Paraphrase generator produced duplicate texts")
    for position, variant in zip(positions, variants):
        result[position]["text"] = variant
    return result, {
        "reviews_with_text_replaced": len(positions),
        "text_selection": "the same deterministic sample of up to 100 texts used by production feature extraction",
        "paraphrases": "distinct variants from a fixed generic positive-experience template bank",
        "record_count_and_other_review_fields": "preserved",
        "feature_seed": feature_seed,
        "scenario_seed": scenario_seed,
    }


def _flag_rate(model: Any, threshold: float, rows: list[dict[str, Any]]) -> tuple[int, float]:
    scores = model.decision_function(model_matrix(pd.DataFrame(rows)))
    flagged = int(np.count_nonzero(scores < threshold))
    return flagged, (100.0 * flagged / len(rows) if rows else 0.0)


def evaluate_review_level_scenarios(
    raw_path: Path,
    feature_path: Path,
    split_results_path: Path,
    model_path: Path,
    output_path: Path = DEFAULT_OUTPUT,
    feature_seed: int = 42,
    scenario_seed: int = 42,
    sentence_model: Any | None = None,
) -> pd.DataFrame:
    """Evaluate review-record scenarios against unchanged held-out controls.

    The source JSONL is streamed once. Only text-eligible held-out businesses are
    staged in a temporary SQLite database, and each business is transformed and
    embedded one at a time. Existing evaluation outputs are never overwritten.
    """
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation output: {output_path}")
    if feature_seed < 0 or scenario_seed < 0:
        raise ValueError("Seeds must be non-negative")

    features = pd.read_csv(feature_path, dtype={"business_id": str})
    split_results = pd.read_csv(split_results_path, dtype={"business_id": str})
    model_bundle = load(model_path)
    model = model_bundle["model"]
    threshold = float(model_bundle["threshold"])
    model_seed = int(model_bundle.get("seed", 42))
    if not np.isfinite(threshold):
        raise ValueError("Stored model threshold is not finite")

    feature_index, test_ids, expected_source_hash, provenance_status = _validate_artifacts(
        features, split_results, model_bundle, feature_path, feature_seed,
    )
    candidates = [
        business_id for business_id in test_ids
        if pd.to_numeric(pd.Series([feature_index.loc[business_id, "text_review_count"]]), errors="coerce").fillna(0).iloc[0] >= 2
    ]
    if not candidates:
        raise ValueError("No held-out businesses have at least two non-empty review texts")

    if sentence_model is None:
        from sentence_transformers import SentenceTransformer
        sentence_model = SentenceTransformer(MODEL_NAME)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    control_rows: list[dict[str, Any]] = []
    scenario_rows: dict[str, list[dict[str, Any]]] = {
        "review_level_synthetic_sudden_review_burst": [],
        "review_level_synthetic_semantic_similarity": [],
        "review_level_synthetic_reviewer_concentration": [],
    }
    evaluated_ids: list[str] = []

    with tempfile.TemporaryDirectory(prefix="review-dna-synthetic-eval-") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "heldout.sqlite")
        try:
            connection.execute("CREATE TABLE reviews (business_id TEXT NOT NULL, payload TEXT NOT NULL)")
            candidate_set = set(candidates)
            batch: list[tuple[str, str]] = []
            raw_digest = hashlib.sha256()
            with raw_path.open("rb") as source:
                for line_number, raw_line in enumerate(source, start=1):
                    raw_digest.update(raw_line)
                    line = raw_line.decode("utf-8")
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    business_id = record.get("gmap_id") if isinstance(record, dict) else None
                    if isinstance(business_id, str) and business_id.strip() in candidate_set:
                        business_id = business_id.strip()
                        batch.append((business_id, line))
                        if len(batch) >= 5_000:
                            connection.executemany("INSERT INTO reviews VALUES (?, ?)", batch)
                            batch.clear()
                    if line_number % 1_000_000 == 0:
                        if batch:
                            connection.executemany("INSERT INTO reviews VALUES (?, ?)", batch)
                            batch.clear()
                        connection.commit()
                        print(f"Scanned {line_number:,} raw review records...", flush=True)
            if expected_source_hash and raw_digest.hexdigest() != expected_source_hash:
                raise ValueError("Raw JSONL hash does not match the feature build manifest")
            if expected_source_hash:
                provenance_status += "; raw source hash verified"
            if batch:
                connection.executemany("INSERT INTO reviews VALUES (?, ?)", batch)
            connection.commit()
            connection.execute("CREATE INDEX reviews_by_business ON reviews(business_id)")
            connection.commit()

            for business_id in candidates:
                original_reviews = [
                    json.loads(payload) for (payload,) in connection.execute(
                        "SELECT payload FROM reviews WHERE business_id=?", (business_id,),
                    )
                ]
                if sum(
                    1 for row in original_reviews
                    if row.get("text") is not None and str(row.get("text")).strip()
                ) < 2:
                    continue

                control = feature_index.loc[business_id]
                control_rows.append({"business_id": business_id, **control.to_dict()})
                evaluated_ids.append(business_id)

                burst_reviews, _ = inject_sudden_review_burst(original_reviews, business_id)
                scenario_rows["review_level_synthetic_sudden_review_burst"].append(
                    extract_business_features(business_id, burst_reviews, sentence_model, seed=feature_seed)
                )

                semantic_reviews, _ = inject_similar_text_reviews(
                    original_reviews, business_id, feature_seed=feature_seed, scenario_seed=scenario_seed,
                )
                scenario_rows["review_level_synthetic_semantic_similarity"].append(
                    extract_business_features(business_id, semantic_reviews, sentence_model, seed=feature_seed)
                )

                concentrated_reviews, _ = inject_reviewer_concentration(
                    original_reviews, business_id, seed=scenario_seed,
                )
                scenario_rows["review_level_synthetic_reviewer_concentration"].append(
                    extract_business_features(business_id, concentrated_reviews, sentence_model, seed=feature_seed)
                )
        finally:
            connection.close()

    if not evaluated_ids:
        raise ValueError("No held-out businesses had at least two non-empty texts in the raw dataset")

    controls = pd.DataFrame(control_rows)
    control_flagged, control_rate = _flag_rate(model, threshold, controls.to_dict(orient="records"))
    output_rows = []
    parameter_descriptions = {
        "review_level_synthetic_sudden_review_burst": {
            "injected_review_rule": "max(5, ceil(5% of current business review_count))",
            "timestamp_rule": "all events on the following UTC date starting at midnight, one second apart",
            "text_rule": "empty text; ratings cycle observed valid values; each event receives a unique synthetic reviewer ID",
            "determinism": "derived from each business's original timestamps; no seed is used",
        },
        "review_level_synthetic_semantic_similarity": {
            "text_rule": "replace the exact production-embedded sample with distinct fixed-bank paraphrases; do not add or remove review records",
            "max_texts_embedded_per_business": MAX_TEXTS_PER_BUSINESS,
            "feature_seed": feature_seed,
            "scenario_seed": scenario_seed,
        },
        "review_level_synthetic_reviewer_concentration": {
            "fraction_of_all_reviews_target": CONCENTRATED_REVIEWER_FRACTION,
            "minimum_reassigned_reviews": 2,
            "selection_rule": "deterministically reassign valid reviewer-ID rows only; preserve missing IDs; businesses with fewer than two valid IDs remain unchanged",
            "seed": scenario_seed,
        },
    }
    for scenario, frame_rows in scenario_rows.items():
        injected = pd.DataFrame(frame_rows)
        if len(injected) != len(evaluated_ids):
            raise RuntimeError(f"{scenario} did not produce a feature row for every control business")
        scenario_ids = [str(row.get("business_id")) for row in frame_rows]
        if scenario_ids != evaluated_ids:
            raise RuntimeError(f"{scenario} business IDs do not match the unchanged control cohort")
        injected_flagged, injected_rate = _flag_rate(model, threshold, frame_rows)
        output_rows.append({
            "evaluation_type": "review_level_synthetic",
            "scenario": scenario,
            "businesses_evaluated": len(evaluated_ids),
            "control_flagged": control_flagged,
            "control_flag_rate_percent": round(control_rate, 4),
            "injected_flagged": injected_flagged,
            "injected_flag_rate_percent": round(injected_rate, 4),
            "flag_rate_change_percentage_points": round(injected_rate - control_rate, 4),
            "training_derived_threshold": threshold,
            "threshold_source": "model bundle; training score 5th percentile",
            "artifact_provenance_status": provenance_status,
            "model_seed": model_seed,
            "scenario_seed": scenario_seed,
            "feature_seed": feature_seed,
            "scenario_parameters": json.dumps(parameter_descriptions[scenario], sort_keys=True),
        })

    _write_csv_atomically(pd.DataFrame(output_rows), output_path)
    return pd.DataFrame(output_rows)
