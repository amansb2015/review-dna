"""Artifact loading and neutral, training-reference explanations."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.feature_engine import FEATURE_COLUMNS
from src.modeling import model_matrix

DISCLAIMER = "Unusual review activity is a signal to look closer, not evidence of fake reviews."
DISPLAY_FEATURES = ["review_count", "unique_reviewers", "reviewer_diversity", "average_rating",
                    "rating_std", "five_star_ratio", "four_star_ratio", "three_star_ratio",
                    "two_star_ratio", "text_review_count", "average_text_length",
                    "semantic_similarity", "high_similarity_ratio", "texts_embedded",
                    "similarity_pairs_evaluated", "max_daily_ratio", "timestamp_coverage",
                    "reviewer_id_coverage", "text_coverage"]


class Analyzer:
    def __init__(self, features_path: Path, model_path: Path):
        if not features_path.is_file() or not model_path.is_file():
            raise FileNotFoundError("Required feature or model artifact is missing")
        self.frame = pd.read_csv(features_path, dtype={"business_id": str})
        if "business_id" not in self.frame:
            raise ValueError("Feature file is missing business_id")
        self.frame["business_id"] = self.frame["business_id"].astype(str).str.strip()
        self.bundle = joblib.load(model_path)
        if self.bundle.get("feature_columns") != FEATURE_COLUMNS:
            raise ValueError("Model feature schema does not match the feature dataset")
        missing = [c for c in FEATURE_COLUMNS if c not in self.frame]
        if missing:
            raise ValueError("Feature file is missing: " + ", ".join(missing))
        self.reference = pd.DataFrame(self.bundle["training_reference"])

    def _score_frame(self, frame: pd.DataFrame):
        matrix = model_matrix(frame)
        model = self.bundle["model"]
        return model.decision_function(matrix)

    def analyze_business(self, business_id: str):
        business_id = str(business_id).strip()
        matches = self.frame[self.frame["business_id"] == business_id]
        if not business_id or matches.empty:
            return None
        row = matches.iloc[0]
        scores = self._score_frame(matches)
        deviations = []
        for name in DISPLAY_FEATURES:
            value = float(row[name]) if pd.notna(row[name]) else 0.0
            ref = pd.to_numeric(self.reference.get(name, pd.Series(dtype=float)), errors="coerce").dropna()
            percentile = float((ref <= value).mean() * 100) if len(ref) else None
            if percentile is not None and (percentile <= 5 or percentile >= 95):
                direction = "higher" if percentile >= 95 else "lower"
                deviations.append({"feature": name, "value": value, "training_percentile": round(percentile, 1),
                                   "description": f"{name.replace('_', ' ').capitalize()} is {direction} than most businesses in the training reference population."})
        profile = {name: (int(row[name]) if name in ("review_count", "unique_reviewers", "text_review_count", "texts_embedded", "similarity_pairs_evaluated") else float(row[name]) if pd.notna(row[name]) else 0.0)
                   for name in DISPLAY_FEATURES if name in row.index}
        return {"business_id": business_id, "flagged": bool(scores[0] < self.bundle["threshold"]),
                "anomaly_score": float(scores[0]), "threshold": float(self.bundle["threshold"]),
                "features": profile, "statistical_deviations": deviations, "disclaimer": DISCLAIMER}

    def top_businesses(self, limit: int = 20):
        limit = max(1, min(int(limit), 100))
        scores = self._score_frame(self.frame)
        result = self.frame[["business_id"]].copy()
        result["anomaly_score"] = scores
        result["flagged"] = scores < self.bundle["threshold"]
        result = result.sort_values("anomaly_score").head(limit)
        return [{"business_id": str(r.business_id), "anomaly_score": float(r.anomaly_score), "flagged": bool(r.flagged)}
                for r in result.itertuples(index=False)]
