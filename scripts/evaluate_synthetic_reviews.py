"""Run controlled review-level synthetic evaluation (not model training)."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.synthetic_evaluation import DEFAULT_OUTPUT, evaluate_review_level_scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/review-California_10.json"))
    parser.add_argument("--features", type=Path, default=Path("data/processed/business_features.csv"))
    parser.add_argument("--split-results", type=Path, default=Path("data/processed/model_results.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/model_bundle.joblib"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--feature-seed", type=int, default=42,
        help="Seed used by scripts/build_features.py; must match the seed used to create the feature CSV.",
    )
    parser.add_argument("--scenario-seed", type=int, default=42)
    args = parser.parse_args()
    result = evaluate_review_level_scenarios(
        raw_path=args.raw,
        feature_path=args.features,
        split_results_path=args.split_results,
        model_path=args.model,
        output_path=args.output,
        feature_seed=args.feature_seed,
        scenario_seed=args.scenario_seed,
    )
    print(result.to_string(index=False))
    print(f"\nSaved synthetic review evaluation to {args.output}")


if __name__ == "__main__":
    main()
