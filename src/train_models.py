"""Train the Isolation Forest and write reproducible evaluation artifacts."""
import argparse
import json
from pathlib import Path

from src.modeling import train_and_save


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=Path("data/processed/business_features.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/model_bundle.joblib"))
    parser.add_argument("--results", type=Path, default=Path("data/processed/model_results.csv"))
    parser.add_argument("--stability", type=Path, default=Path("data/processed/stability.json"))
    parser.add_argument("--feature-space-evaluation", type=Path,
                        default=Path("data/processed/feature_space_sensitivity_results.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = train_and_save(args.features, args.model, args.results, args.stability,
                             args.feature_space_evaluation, args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
