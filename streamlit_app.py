
"""Review DNA — Streamlit analytics dashboard."""

import os
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv(
    "REVIEW_DNA_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

DISCLAIMER = (
    "Unusual review activity is a signal to look closer, "
    "not evidence of fake reviews."
)

st.set_page_config(
    page_title="Review DNA | Analytics",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- Styling --------------------

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    [data-testid="stMetric"] {
        background: #202b3a;
        border: 1px solid #344256;
        padding: 18px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #b8c5d6 !important;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }

    [data-testid="stMetricDelta"] {
        color: #a7f3d0 !important;
    }

    .result-card {
        padding: 22px;
        border-radius: 12px;
        border: 1px solid #dce3ed;
        background: #f7f9fc;
        margin-bottom: 18px;
    }

    .result-label {
        font-size: 13px;
        color: #64748b;
        margin-bottom: 6px;
    }

    .result-value {
        font-size: 27px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .muted {
        color: #64748b;
        font-size: 13px;
    }

    div[data-testid="stExpander"] {
        border: 1px solid #e6eaf0;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------- Helpers --------------------

def fetch_business(business_id):
    url = f"{API_BASE_URL}/analyze/{quote(business_id, safe='')}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def fetch_top_businesses():
    response = requests.get(f"{API_BASE_URL}/top", timeout=10)
    response.raise_for_status()
    return response.json()


def show_metric(label, value, help_text=None):
    st.metric(label, value, help=help_text)


def show_feature_group(title, description, features):
    with st.expander(title, expanded=True):
        st.caption(description)

        if not features:
            st.caption("No features available.")
            return

        columns = st.columns(2)

        for index, (label, value) in enumerate(features.items()):
            with columns[index % 2]:
                if isinstance(value, float):
                    display_value = f"{value:.4f}"
                else:
                    display_value = str(value)

                st.metric(label.replace("_", " ").title(), display_value)


# -------------------- Sidebar --------------------

with st.sidebar:
    st.title("🔬 Review DNA")
    st.caption("Business review intelligence")

    st.divider()

    st.subheader("Analyze a business")

    business_id = st.text_input(
        "Google Maps Business ID",
        placeholder="0x80c2c778e3b73d33:0xbdc58662a4a97d49",
        key="business_id",
    )

    analyze = st.button(
        "Analyze business",
        type="primary",
        use_container_width=True,
    )

    st.divider()

    st.caption("PROJECT")
    st.markdown("**Review DNA**")
    st.caption("Unsupervised anomaly detection")
    st.caption("Google Local Reviews dataset")

    st.divider()

    st.caption("DATA SOURCE")
    st.caption("Precomputed review activity")
    st.caption("No live Google Maps fetching")

    st.divider()

    st.caption("MODEL")
    st.caption("Isolation Forest")


# -------------------- Main Header --------------------

st.title("Review Intelligence Dashboard")
st.caption(
    "Analyze unusual business-level review patterns using "
    "behavioural, temporal and NLP features."
)

st.info(DISCLAIMER)


# -------------------- Business Analysis --------------------

if analyze:
    if not business_id.strip():
        st.warning("Enter a Google Maps Business ID in the sidebar.")
        st.session_state.pop("analysis_result", None)

    else:
        with st.spinner("Analyzing business review activity..."):
            try:
                st.session_state.analysis_result = fetch_business(
                    business_id.strip()
                )
                st.session_state.analysis_error = None

            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response else None

                if status == 404:
                    st.session_state.analysis_error = (
                        "Business not found in the precomputed dataset."
                    )
                elif status == 503:
                    st.session_state.analysis_error = (
                        "Model artifacts are unavailable. "
                        "Generate features and train the model first."
                    )
                else:
                    st.session_state.analysis_error = str(exc)

                st.session_state.pop("analysis_result", None)

            except requests.RequestException as exc:
                st.session_state.analysis_error = (
                    f"Could not connect to the Review DNA API: {exc}"
                )
                st.session_state.pop("analysis_result", None)


if st.session_state.get("analysis_error"):
    st.error(st.session_state.analysis_error)


data = st.session_state.get("analysis_result")

if data:
    features = data.get("features", {})

    st.divider()
    st.subheader("Business analysis")
    st.caption(f"Business ID: {data.get('business_id', '')}")

    # Result panel
    if data["flagged"]:
        result_title = "Unusual activity flagged"
        result_color = "#b45309"
        result_background = "#fff7ed"
    else:
        result_title = "No unusual activity flagged"
        result_color = "#15803d"
        result_background = "#f0fdf4"

    st.markdown(
        f"""
        <div class="result-card"
             style="background:{result_background};">
            <div class="result-label">MODEL ASSESSMENT</div>
            <div class="result-value" style="color:{result_color};">
                {result_title}
            </div>
            <div class="muted">
                {DISCLAIMER}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Main KPIs
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric(
            "Anomaly score",
            f"{data['anomaly_score']:.4f}",
            "Relative unusualness score, not a fraud probability.",
        )

    with col2:
        show_metric(
            "Total reviews",
            features.get("review_count", "—"),
        )

    with col3:
        show_metric(
            "Unique reviewers",
            features.get("unique_reviewers", "—"),
        )

    with col4:
        show_metric(
            "Average rating",
            (
                f"{features['average_rating']:.2f} / 5"
                if features.get("average_rating") is not None
                else "—"
            ),
        )

    st.caption(
        f"Model threshold: {data.get('threshold', 0):.6f} "
        "| A score below the threshold is flagged."
    )

    # Categorized features
    st.divider()
    st.subheader("Business feature analysis")

    review_features = {
        key: features[key]
        for key in [
            "review_count",
            "unique_reviewers",
            "reviewer_diversity",
            "max_daily_ratio",
        ]
        if key in features
    }

    rating_features = {
        key: features[key]
        for key in [
            "average_rating",
            "rating_std",
            "five_star_ratio",
            "four_star_ratio",
            "three_star_ratio",
            "two_star_ratio",
            "one_star_ratio",
        ]
        if key in features
    }

    nlp_features = {
        key: features[key]
        for key in [
            "text_review_count",
            "average_text_length",
            "semantic_similarity",
            "high_similarity_ratio",
            "texts_embedded",
            "similarity_pairs_evaluated",
        ]
        if key in features
    }

    coverage_features = {
        key: features[key]
        for key in [
            "timestamp_coverage",
            "reviewer_id_coverage",
            "text_coverage",
        ]
        if key in features
    }

    left, right = st.columns(2)

    with left:
        show_feature_group(
            "Review behaviour",
            "Review volume, reviewer diversity and activity concentration.",
            review_features,
        )

        show_feature_group(
            "Text and NLP",
            "Text availability and semantic similarity signals.",
            nlp_features,
        )

    with right:
        show_feature_group(
            "Rating patterns",
            "Rating distribution and variation across reviews.",
            rating_features,
        )

        show_feature_group(
            "Data coverage",
            "Completeness of reviewer, timestamp and text information.",
            coverage_features,
        )

    # Rating distribution
    rating_keys = [
        "one_star_ratio",
        "two_star_ratio",
        "three_star_ratio",
        "four_star_ratio",
        "five_star_ratio",
    ]

    if all(key in features for key in rating_keys):
        st.divider()
        st.subheader("Rating distribution")

        rating_data = pd.DataFrame(
            {
                "Rating": ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"],
                "Review share": [
                    features[key] * 100 for key in rating_keys
                ],
            }
        ).set_index("Rating")

        st.bar_chart(rating_data, y="Review share")
        st.caption(
            "Rating proportions are calculated from the available "
            "business-level features."
        )

    # Statistical comparisons
    st.divider()
    st.subheader("Statistical comparisons")

    deviations = data.get("statistical_deviations", [])

    if deviations:
        for item in deviations:
            percentile = item.get("training_percentile")

            with st.container(border=True):
                st.markdown(f"**{item.get('feature', '').replace('_', ' ').title()}**")

                if percentile is not None:
                    st.progress(
                        max(0.0, min(1.0, percentile / 100))
                    )
                    st.caption(
                        f"Training reference percentile: {percentile:.1f}%"
                    )

                st.write(item.get("description", ""))

    else:
        st.success(
            "No displayed feature fell outside the 5th–95th "
            "percentile of the training reference population."
        )

    with st.expander("View complete feature data"):
        st.json(features)


# -------------------- Highest Ranked Businesses --------------------

st.divider()
st.subheader("Highest ranked unusual businesses")
st.caption(
    "Businesses ranked by anomaly score. Higher-ranked results "
    "are more unusual relative to the model's reference population."
)

try:
    top_businesses = fetch_top_businesses()

    if top_businesses:
        st.dataframe(
            pd.DataFrame(top_businesses),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No ranked businesses are currently available.")

except requests.RequestException:
    st.caption(
        "Ranked businesses are unavailable because the API could not be reached."
    )


# -------------------- Footer --------------------

st.divider()

st.caption(
    "Review DNA | Unsupervised review activity analysis"
)

st.caption(
    "The API analyzes precomputed businesses. "
    "It does not fetch live Google reviews."
)
