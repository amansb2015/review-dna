import os

import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

FEATURE_PATH = "data/processed/business_features.csv"

MODEL_PATH = "models/anomaly_model.joblib"

SCALER_PATH = "models/scaler.joblib"

TEST_SIZE = 0.20

RANDOM_STATE = 42


# ============================================================
# FEATURES USED BY THE MODEL
# ============================================================

FEATURE_COLUMNS = [
    "review_count",
    "unique_reviewers",
    "reviewer_diversity",
    "average_rating",
    "five_star_ratio",
    "four_star_ratio",
    "three_star_ratio",
    "two_star_ratio",
    "one_star_ratio",
    "text_review_count",
    "average_text_length",
    "semantic_similarity",
    "high_similarity_ratio",
    "max_daily_ratio"
]


# ============================================================
# LOAD FEATURE DATA
# ============================================================

print("\n" + "=" * 60)
print("             REVIEW DNA MODEL TRAINING")
print("=" * 60)

print("\nLoading feature dataset...")

df = pd.read_csv(FEATURE_PATH)

print(f"Total businesses: {len(df):,}")


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

missing_columns = [
    column
    for column in FEATURE_COLUMNS
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        "Missing required feature columns: "
        + ", ".join(missing_columns)
    )


# ============================================================
# HANDLE MISSING VALUES
# ============================================================

X = df[FEATURE_COLUMNS].copy()

X = X.fillna(0)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print("\nSplitting businesses...")

X_train, X_test = train_test_split(
    X,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

print(
    f"Training businesses: {len(X_train):,}"
)

print(
    f"Unseen test businesses: {len(X_test):,}"
)


# ============================================================
# SCALE FEATURES
# ============================================================

print("\nFitting feature scaler on training data...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

# IMPORTANT:
# We only use transform() on test data.
# The test data must not influence the scaler.

X_test_scaled = scaler.transform(X_test)


# ============================================================
# TRAIN ISOLATION FOREST
# ============================================================

print("\nTraining Isolation Forest...")

model = IsolationForest(
    n_estimators=200,
    contamination="auto",
    random_state=RANDOM_STATE,
    n_jobs=-1
)

model.fit(X_train_scaled)


print("Model training complete.")


# ============================================================
# SCORE TRAINING BUSINESSES
# ============================================================

train_scores = model.decision_function(
    X_train_scaled
)

train_predictions = model.predict(
    X_train_scaled
)


# ============================================================
# SCORE UNSEEN TEST BUSINESSES
# ============================================================

test_scores = model.decision_function(
    X_test_scaled
)

test_predictions = model.predict(
    X_test_scaled
)


# ============================================================
# CREATE TRAINING RESULTS
# ============================================================

train_results = df.loc[
    X_train.index
].copy()

train_results["anomaly_score"] = train_scores

train_results["anomaly_prediction"] = train_predictions

train_results["dataset_split"] = "train"


# ============================================================
# CREATE TEST RESULTS
# ============================================================

test_results = df.loc[
    X_test.index
].copy()

test_results["anomaly_score"] = test_scores

test_results["anomaly_prediction"] = test_predictions

test_results["dataset_split"] = "test"


# ============================================================
# COMBINE RESULTS
# ============================================================

results = pd.concat(
    [
        train_results,
        test_results
    ]
)


# ============================================================
# SORT RESULTS
# ============================================================

results = results.sort_values(
    "anomaly_score"
)


# ============================================================
# SAVE RESULTS
# ============================================================

os.makedirs(
    "models",
    exist_ok=True
)

results.to_csv(
    "data/processed/model_results.csv",
    index=False
)


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_PATH
)

joblib.dump(
    scaler,
    SCALER_PATH
)


# ============================================================
# TRAINING SUMMARY
# ============================================================

train_anomalies = (
    train_predictions == -1
).sum()

test_anomalies = (
    test_predictions == -1
).sum()


print("\n" + "=" * 60)
print("                 MODEL SUMMARY")
print("=" * 60)

print(
    f"\nTraining businesses: "
    f"{len(X_train):,}"
)

print(
    f"Test businesses: "
    f"{len(X_test):,}"
)

print(
    f"\nTraining anomalies detected: "
    f"{train_anomalies:,}"
)

print(
    f"Test anomalies detected: "
    f"{test_anomalies:,}"
)

print(
    f"\nTraining anomaly rate: "
    f"{train_anomalies / len(X_train) * 100:.2f}%"
)

print(
    f"Test anomaly rate: "
    f"{test_anomalies / len(X_test) * 100:.2f}%"
)


# ============================================================
# SHOW MOST UNUSUAL TEST BUSINESSES
# ============================================================

print("\n" + "=" * 60)
print("       MOST UNUSUAL UNSEEN BUSINESSES")
print("=" * 60)

top_test_anomalies = (
    test_results
    .sort_values("anomaly_score")
    .head(20)
)


for _, row in top_test_anomalies.iterrows():

    print("\nBusiness ID:")
    print(row["business_id"])

    print(
        f"Anomaly score: "
        f"{row['anomaly_score']:.4f}"
    )

    print(
        f"Prediction: "
        f"{'ANOMALY' if row['anomaly_prediction'] == -1 else 'NORMAL'}"
    )

    print(
        f"Reviews: "
        f"{int(row['review_count'])}"
    )

    print(
        f"Average rating: "
        f"{row['average_rating']:.2f}"
    )

    print(
        f"5★ ratio: "
        f"{row['five_star_ratio']:.2%}"
    )

    print(
        f"Reviewer diversity: "
        f"{row['reviewer_diversity']:.2%}"
    )

    print(
        f"Semantic similarity: "
        f"{row['semantic_similarity']:.3f}"
    )

    print(
        f"High similarity ratio: "
        f"{row['high_similarity_ratio']:.2%}"
    )

    print(
        f"Maximum daily ratio: "
        f"{row['max_daily_ratio']:.2%}"
    )

    print("-" * 60)


# ============================================================
# FINAL FILES
# ============================================================

print("\nSaved files:")

print(
    "  • data/processed/model_results.csv"
)

print(
    f"  • {MODEL_PATH}"
)

print(
    f"  • {SCALER_PATH}"
)

print("\n" + "=" * 60)
print("              TRAINING COMPLETE")
print("=" * 60)