import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from src.feature_engine import FEATURE_COLUMNS
from src.modeling import (
    evaluate_feature_space_sensitivity,
    fit_model,
    model_matrix,
    split_businesses,
    summarize_predictions,
    train_and_save,
)


def frame(n=40):
    values = {column: np.linspace(0, 1, n) for column in FEATURE_COLUMNS}
    values["business_id"] = [f"business-{i}" for i in range(n)]
    values["review_count"] = np.arange(n) + 10
    return pd.DataFrame(values)


def test_business_level_split_is_disjoint_and_reproducible():
    data = frame()
    train, test = split_businesses(data, seed=9)
    train2, test2 = split_businesses(data, seed=9)
    assert set(train.business_id).isdisjoint(test.business_id)
    assert train.business_id.tolist() == train2.business_id.tolist()
    assert test.business_id.tolist() == test2.business_id.tolist()


def test_training_and_inference_share_missing_value_transformation():
    data = frame()
    data.loc[0, "average_rating"] = np.nan
    matrix = model_matrix(data)
    assert matrix.iloc[0]["average_rating"] == 0
    model, threshold = fit_model(data, seed=5)
    summary = summarize_predictions(model, threshold, data)
    assert summary["businesses"] == len(data)
    assert threshold == float(np.quantile(model.decision_function(matrix), .05))


def test_fixed_seed_training_reproduces_scores_and_threshold():
    data = frame()
    first, first_threshold = fit_model(data, seed=12)
    second, second_threshold = fit_model(data, seed=12)
    assert first_threshold == second_threshold
    np.testing.assert_allclose(first.decision_function(model_matrix(data)), second.decision_function(model_matrix(data)))


def test_feature_space_sensitivity_is_explicitly_named_and_keeps_test_controls():
    class FixedScoreModel:
        def decision_function(self, matrix):
            return np.zeros(len(matrix))

    test = frame(4)
    original = test.copy(deep=True)
    result = evaluate_feature_space_sensitivity(FixedScoreModel(), 0.0, test)
    assert result["evaluation_type"] == "feature_space_sensitivity"
    assert set(result["scenarios"]) == {
        "feature_space_sensitivity_sudden_review_burst",
        "feature_space_sensitivity_similar_text_pattern",
        "feature_space_sensitivity_reviewer_concentration",
    }
    pd.testing.assert_frame_equal(test, original)


def test_training_bundle_records_feature_file_and_split_provenance(tmp_path):
    features_path = tmp_path / "features.csv"
    frame().to_csv(features_path, index=False)
    feature_hash = hashlib.sha256(features_path.read_bytes()).hexdigest()
    manifest_path = features_path.with_suffix(".csv.manifest.json")
    manifest = {
        "manifest_version": 1,
        "feature_csv_sha256": feature_hash,
        "source_sha256": "source-digest",
        "feature_seed": 42,
        "feature_columns": FEATURE_COLUMNS,
    }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    model_path = tmp_path / "model.joblib"
    results_path = tmp_path / "model_results.csv"
    train_and_save(
        features_path, model_path, results_path,
        tmp_path / "stability.json", tmp_path / "feature_eval.csv", seed=42,
    )
    bundle = joblib.load(model_path)
    provenance = bundle["provenance"]
    assert provenance["feature_csv_sha256"] == feature_hash
    assert provenance["feature_manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert set(provenance["train_business_ids"]).isdisjoint(provenance["test_business_ids"])
    assert provenance["split_seed"] == bundle["seed"] == 42
