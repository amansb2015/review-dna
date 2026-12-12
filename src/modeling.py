"""Small, reproducible Isolation Forest training and evaluation helpers."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr

from src.feature_engine import FEATURE_COLUMNS

RANDOM_SEED = 42
TEST_SIZE = 0.20
FLAGGING_RATE = 0.05
MODEL_CONFIG = {"n_estimators": 200, "max_samples": "auto", "contamination": "auto"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _feature_manifest_path(features_path: Path) -> Path:
    return features_path.with_suffix(features_path.suffix + ".manifest.json")


def model_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Missing required feature columns: " + ", ".join(missing))
    matrix = frame[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return matrix.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def split_businesses(frame: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = RANDOM_SEED):
    if "business_id" not in frame or frame["business_id"].astype(str).duplicated().any():
        raise ValueError("Feature rows must have one unique business_id each")
    train, test = train_test_split(frame, test_size=test_size, random_state=seed)
    return train.copy(), test.copy()


def fit_model(train: pd.DataFrame, seed: int = RANDOM_SEED):
    matrix = model_matrix(train)
    model = IsolationForest(**MODEL_CONFIG, random_state=seed, n_jobs=1)
    model.fit(matrix)
    scores = model.decision_function(matrix)
    threshold = float(np.quantile(scores, FLAGGING_RATE))
    return model, threshold


def summarize_predictions(model, threshold: float, frame: pd.DataFrame) -> dict:
    scores = model.decision_function(model_matrix(frame))
    flags = scores < threshold
    return {"businesses": len(frame), "flagged": int(flags.sum()),
            "flagged_percentage": round(float(flags.mean() * 100), 4) if len(frame) else 0.0}


def evaluate_feature_space_sensitivity(model, threshold: float, test: pd.DataFrame) -> dict:
    if test.empty:
        return {"threshold": threshold, "controls": summarize_predictions(model, threshold, test), "scenarios": {}}
    scenarios = {
        "feature_space_sensitivity_sudden_review_burst": {"review_count": lambda x: x * 3, "max_daily_ratio": lambda x: np.maximum(x, .6)},
        "feature_space_sensitivity_similar_text_pattern": {"semantic_similarity": lambda x: np.maximum(x, .95), "high_similarity_ratio": lambda x: np.maximum(x, .8)},
        "feature_space_sensitivity_reviewer_concentration": {"reviewer_diversity": lambda x: np.minimum(x, .1), "unique_reviewers": lambda x: np.maximum(1, x * .1)},
    }
    results = {}
    for name, changes in scenarios.items():
        injected = test.copy()
        for column, transform in changes.items():
            injected[column] = transform(pd.to_numeric(injected[column], errors="coerce").fillna(0).to_numpy())
        results[name] = summarize_predictions(model, threshold, injected)
    return {"evaluation_type": "feature_space_sensitivity", "threshold": threshold,
            "threshold_source": "5th percentile of training decision_function scores",
            "controls": summarize_predictions(model, threshold, test), "scenarios": results,
            "interpretation": "Feature-space sensitivity experiment; no review records were injected. The control flag rate is not a verified real-world false-positive rate."}


def stability_check(train: pd.DataFrame, seeds=(42, 43, 44), top_fraction: float = .05) -> dict:
    matrix = model_matrix(train)
    n_top = max(1, int(np.ceil(len(train) * top_fraction)))
    rankings, thresholds, top_ids = [], [], []
    for seed in seeds:
        model = IsolationForest(**MODEL_CONFIG, random_state=seed, n_jobs=1).fit(matrix)
        scores = model.decision_function(matrix)
        thresholds.append(float(np.quantile(scores, FLAGGING_RATE)))
        rankings.append(pd.Series(scores, index=train.index).rank(method="average", ascending=True).to_numpy())
        order = np.argsort(scores)[:n_top]
        top_ids.append(set(train.iloc[order]["business_id"].astype(str)))
    correlations = []
    for item in rankings[1:]:
        correlation = float(spearmanr(rankings[0], item).statistic)
        correlations.append(correlation if np.isfinite(correlation) else 0.0)
    overlaps = [len(top_ids[0] & item) / len(top_ids[0] | item) if top_ids[0] | item else 1.0 for item in top_ids[1:]]
    return {"seeds": list(seeds), "top_fraction": top_fraction, "top_businesses_per_run": n_top,
            "rank_spearman_vs_first_seed": correlations,
            "mean_rank_spearman": float(np.mean(correlations)) if correlations else 1.0,
            "top_k_jaccard_vs_first_seed": overlaps,
            "mean_top_k_jaccard": float(np.mean(overlaps)) if overlaps else 1.0,
            "thresholds_by_seed": thresholds,
            "note": "Ranking stability and threshold movement are reported separately; this is not fraud-detection accuracy."}


def train_and_save(features_path: Path, model_path: Path, results_path: Path,
                   stability_path: Path, feature_space_eval_path: Path, seed: int = RANDOM_SEED) -> dict:
    feature_csv_sha256 = _sha256_file(features_path)
    manifest_path = _feature_manifest_path(features_path)
    feature_manifest = None
    feature_manifest_sha256 = None
    if manifest_path.is_file():
        manifest_bytes = manifest_path.read_bytes()
        feature_manifest = json.loads(manifest_bytes.decode("utf-8"))
        feature_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        if feature_manifest.get("feature_csv_sha256") != feature_csv_sha256:
            raise ValueError("Feature build manifest does not match the feature CSV")
    frame = pd.read_csv(features_path)
    train, test = split_businesses(frame, seed=seed)
    model, threshold = fit_model(train, seed)
    train_summary = summarize_predictions(model, threshold, train)
    test_summary = summarize_predictions(model, threshold, test)
    if _sha256_file(features_path) != feature_csv_sha256:
        raise ValueError("Feature CSV changed during model training")
    bundle = {"model": model, "feature_columns": FEATURE_COLUMNS, "threshold": threshold,
              "seed": seed, "flagging_rate_policy": FLAGGING_RATE,
              "training_reference": model_matrix(train).to_dict(orient="list"),
              "provenance": {
                  "feature_csv_sha256": feature_csv_sha256,
                  "feature_manifest_sha256": feature_manifest_sha256,
                  "feature_build_manifest": feature_manifest,
                  "train_business_ids": sorted(train["business_id"].astype(str).tolist()),
                  "test_business_ids": sorted(test["business_id"].astype(str).tolist()),
                  "split_seed": seed,
              }}
    model_path.parent.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(bundle, model_path)
    stability = stability_check(train)
    stability_path.parent.mkdir(parents=True, exist_ok=True)
    stability_path.write_text(json.dumps(stability, indent=2) + "\n", encoding="utf-8")
    feature_space_sensitivity = evaluate_feature_space_sensitivity(model, threshold, test)
    feature_space_eval_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"evaluation_type": "feature_space_sensitivity", "scenario": "untouched_controls", **feature_space_sensitivity["controls"]}] +
                 [{"evaluation_type": "feature_space_sensitivity", "scenario": name, **stats}
                  for name, stats in feature_space_sensitivity["scenarios"].items()]).to_csv(feature_space_eval_path, index=False)
    predictions = frame.copy()
    scores = model.decision_function(model_matrix(frame))
    predictions["anomaly_score"] = scores
    predictions["flagged"] = scores < threshold
    predictions["split"] = ["train" if idx in train.index else "test" for idx in frame.index]
    predictions.to_csv(results_path, index=False)
    summary = {"training": train_summary, "testing": test_summary,
               "model": {**MODEL_CONFIG, "random_state": seed},
               "threshold": threshold, "threshold_definition": "Training score 5th percentile; review-budget policy, not fraud prevalence.",
               "feature_space_sensitivity": feature_space_sensitivity}
    summary_path = results_path.with_name("training_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
