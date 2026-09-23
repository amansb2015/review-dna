import joblib
import pandas as pd


FEATURE_PATH = "data/processed/business_features.csv"
MODEL_PATH = "models/anomaly_model.joblib"
SCALER_PATH = "models/scaler.joblib"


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
# LOAD DATA AND MODELS
# ============================================================

df = pd.read_csv(FEATURE_PATH)

# Make sure business IDs are always treated as strings
df["business_id"] = df["business_id"].astype(str).str.strip()

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


# ============================================================
# ANALYZE BUSINESS
# ============================================================

def analyze_business(business_id):

    # Convert API input to a clean string
    business_id = str(business_id).strip()

    business = df[
        df["business_id"] == business_id
    ]

    if business.empty:
        return None

    row = business.iloc[0]

    X = business[FEATURE_COLUMNS].fillna(0)

    X_scaled = scaler.transform(X)

    anomaly_score = model.decision_function(
        X_scaled
    )[0]

    prediction = model.predict(
        X_scaled
    )[0]

    return {

        "business_id": business_id,

        "review_count": int(
            row["review_count"]
        ),

        "unique_reviewers": int(
            row["unique_reviewers"]
        ),

        "reviewer_diversity": round(
            row["reviewer_diversity"],
            3
        ),

        "average_rating": round(
            row["average_rating"],
            2
        ),

        "five_star_ratio": round(
            row["five_star_ratio"],
            3
        ),

        "average_text_length": round(
            row["average_text_length"],
            2
        ),

        "semantic_similarity": round(
            row["semantic_similarity"],
            3
        ),

        "high_similarity_ratio": round(
            row["high_similarity_ratio"],
            3
        ),

        "max_daily_ratio": round(
            row["max_daily_ratio"],
            3
        ),

        "anomaly_score": round(
            float(anomaly_score),
            4
        ),

        "anomaly": bool(prediction == -1)
    }