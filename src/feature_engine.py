import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

FILE_PATH = "data/raw/review-California_10.json"

OUTPUT_PATH = "data/processed/business_features.csv"

MAX_REVIEWS = 250_000

MIN_REVIEWS_FOR_BUSINESS = 10

MODEL_NAME = "all-MiniLM-L6-v2"

HIGH_SIMILARITY_THRESHOLD = 0.80


# ============================================================
# STORAGE
# ============================================================

business_data = defaultdict(
    lambda: {
        "ratings": [],
        "texts": [],
        "reviewers": [],
        "timestamps": []
    }
)


# ============================================================
# READ DATASET
# ============================================================

print("\n==========================================")
print("        REVIEW DNA FEATURE ENGINE")
print("==========================================\n")

print("Reading review dataset...")

with open(FILE_PATH, "r", encoding="utf-8") as file:

    for i, line in enumerate(file):

        if i >= MAX_REVIEWS:
            break

        review = json.loads(line)

        business_id = review.get("gmap_id")

        if not business_id:
            continue

        data = business_data[business_id]

        # Rating
        rating = review.get("rating")

        if rating is not None:
            data["ratings"].append(rating)

        # Text
        text = review.get("text")

        if text:
            text = text.strip()

            if text:
                data["texts"].append(text)

        # Reviewer
        user_id = review.get("user_id")

        if user_id:
            data["reviewers"].append(user_id)

        # Timestamp
        timestamp = review.get("time")

        if timestamp:
            data["timestamps"].append(timestamp)

        if (i + 1) % 10_000 == 0:
            print(f"Processed {i + 1:,} reviews...")


print(f"\nTotal businesses found: {len(business_data):,}")


# ============================================================
# LOAD SENTENCE TRANSFORMER
# ============================================================

print("\nLoading Sentence Transformer...")

model = SentenceTransformer(MODEL_NAME)

print("Model loaded.")


# ============================================================
# BUSINESS FEATURE EXTRACTION
# ============================================================

features = []

business_count = len(business_data)

print("\nBuilding business features...\n")


for index, (business_id, data) in enumerate(
    business_data.items(),
    start=1
):

    ratings = data["ratings"]
    texts = data["texts"]
    reviewers = data["reviewers"]
    timestamps = data["timestamps"]

    review_count = len(ratings)

    # Ignore businesses with too few reviews
    if review_count < MIN_REVIEWS_FOR_BUSINESS:
        continue


    # ========================================================
    # RATING FEATURES
    # ========================================================

    average_rating = (
        np.mean(ratings)
        if ratings
        else 0
    )

    five_star_ratio = (
        sum(r == 5 for r in ratings) / len(ratings)
        if ratings
        else 0
    )

    four_star_ratio = (
        sum(r == 4 for r in ratings) / len(ratings)
        if ratings
        else 0
    )

    three_star_ratio = (
        sum(r == 3 for r in ratings) / len(ratings)
        if ratings
        else 0
    )

    two_star_ratio = (
        sum(r == 2 for r in ratings) / len(ratings)
        if ratings
        else 0
    )

    one_star_ratio = (
        sum(r == 1 for r in ratings) / len(ratings)
        if ratings
        else 0
    )


    # ========================================================
    # REVIEWER FEATURES
    # ========================================================

    unique_reviewers = len(set(reviewers))

    reviewer_diversity = (
        unique_reviewers / review_count
        if review_count
        else 0
    )


    # ========================================================
    # TEXT FEATURES
    # ========================================================

    text_review_count = len(texts)

    average_text_length = (
        np.mean([len(text) for text in texts])
        if texts
        else 0
    )

    semantic_similarity = 0

    high_similarity_ratio = 0

    if len(texts) >= 2:

        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        similarity_matrix = np.matmul(
            embeddings,
            embeddings.T
        )

        pairwise_similarities = similarity_matrix[
            np.triu_indices(
                len(texts),
                k=1
            )
        ]

        if len(pairwise_similarities) > 0:

            semantic_similarity = float(
                np.mean(pairwise_similarities)
            )

            high_similarity_ratio = float(
                np.mean(
                    pairwise_similarities
                    >= HIGH_SIMILARITY_THRESHOLD
                )
            )


    # ========================================================
    # TEMPORAL FEATURES
    # ========================================================

    max_daily_ratio = 0

    if timestamps:

        dates = pd.to_datetime(
            timestamps,
            unit="ms"
        ).date

        daily_counts = pd.Series(dates).value_counts()

        if len(daily_counts) > 0:

            max_daily_reviews = daily_counts.max()

            max_daily_ratio = (
                max_daily_reviews / review_count
            )


    # ========================================================
    # STORE FEATURES
    # ========================================================

    features.append(
        {
            "business_id": business_id,

            "review_count": review_count,

            "unique_reviewers": unique_reviewers,

            "reviewer_diversity": reviewer_diversity,

            "average_rating": average_rating,

            "five_star_ratio": five_star_ratio,

            "four_star_ratio": four_star_ratio,

            "three_star_ratio": three_star_ratio,

            "two_star_ratio": two_star_ratio,

            "one_star_ratio": one_star_ratio,

            "text_review_count": text_review_count,

            "average_text_length": average_text_length,

            "semantic_similarity": semantic_similarity,

            "high_similarity_ratio": high_similarity_ratio,

            "max_daily_ratio": max_daily_ratio
        }
    )


    if index % 100 == 0:

        print(
            f"\rBusinesses processed: "
            f"{index:,}/{business_count:,}",
            end=""
        )


# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(features)


print("\n\nFeature extraction complete.")

print(
    f"Businesses with sufficient reviews: "
    f"{len(df):,}"
)


# ============================================================
# SAVE FEATURES
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True
)

df.to_csv(
    OUTPUT_PATH,
    index=False
)


print(
    f"\nFeature dataset saved to:\n"
    f"{OUTPUT_PATH}"
)


# ============================================================
# PREVIEW
# ============================================================

print("\nFeature columns:")

for column in df.columns:

    print(f"  • {column}")


print("\nFirst 5 businesses:\n")

print(
    df.head().to_string(index=False)
)


print("\n==========================================")
print("          FEATURE ENGINE COMPLETE")
print("==========================================")