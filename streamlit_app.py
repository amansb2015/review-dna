import requests
import streamlit as st


# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------

st.set_page_config(
    page_title="Review DNA",
    page_icon="🔬",
    layout="centered"
)


# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------

st.title("Review DNA")

st.caption(
    "Review activity anomaly detection using NLP and machine learning"
)


# ------------------------------------------------------------
# INPUT
# ------------------------------------------------------------

business_id = st.text_input(
    "Google Maps Business ID",
    placeholder="0x80c2c778e3b73d33:0xbdc58662a4a97d49"
)

analyze_button = st.button(
    "Analyze Business",
    type="primary",
    use_container_width=True
)


# ------------------------------------------------------------
# ANALYSIS
# ------------------------------------------------------------

if analyze_button:

    if not business_id.strip():

        st.warning("Please enter a business ID.")

    else:

        url = (
            "http://127.0.0.1:8000/analyze/"
            + business_id.strip()
        )

        try:

            with st.spinner("Analyzing review activity..."):

                response = requests.get(
                    url,
                    timeout=30
                )

            # ------------------------------------------------
            # ERROR HANDLING
            # ------------------------------------------------

            if response.status_code == 404:

                st.error(
                    "Business not found in the dataset."
                )

            elif response.status_code != 200:

                st.error(
                    f"API error: {response.status_code}"
                )

            else:

                data = response.json()

                # ------------------------------------------------
                # RESULT
                # ------------------------------------------------

                st.divider()

                if data["anomaly"]:

                    st.error(
                        "⚠️ Unusual Review Pattern Detected"
                    )

                else:

                    st.success(
                        "✓ No Unusual Review Pattern Detected"
                    )


                # ------------------------------------------------
                # EXPLANATION
                # ------------------------------------------------

                st.subheader("Analysis")

                if data["anomaly"]:

                    st.write(
                        "The business shows a combination of "
                        "review behavior that is unusual compared "
                        "with other businesses in the dataset."
                    )

                    st.write(
                        "This does not prove that the reviews are "
                        "fake; it means the overall review pattern "
                        "was identified as unusual by the model."
                    )

                else:

                    st.write(
                        "The business does not show an unusually "
                        "strong combination of behavioral signals."
                    )

                    st.write(
                        "Its review activity is relatively "
                        "consistent with patterns observed in "
                        "the dataset."
                    )


                # ------------------------------------------------
                # REVIEW PROFILE
                # ------------------------------------------------

                st.subheader("Review Profile")

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "Reviews",
                        data["review_count"]
                    )

                with col2:

                    st.metric(
                        "Unique Reviewers",
                        data["unique_reviewers"]
                    )

                with col3:

                    st.metric(
                        "Average Rating",
                        f'{data["average_rating"]:.2f}'
                    )


                # ------------------------------------------------
                # BEHAVIORAL SIGNALS
                # ------------------------------------------------

                st.subheader("Behavioral Signals")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Reviewer Diversity",
                        f'{data["reviewer_diversity"]:.1%}'
                    )

                    st.caption(
                        "Percentage of reviews coming from "
                        "unique reviewers. Lower values mean "
                        "fewer reviewers account for more reviews."
                    )


                    st.metric(
                        "Semantic Similarity",
                        f'{data["semantic_similarity"]:.3f}'
                    )

                    st.caption(
                        "Measures how similar the meaning of "
                        "reviews is to each other. Higher values "
                        "mean reviews are more semantically similar."
                    )


                with col2:

                    st.metric(
                        "High Similarity Ratio",
                        f'{data["high_similarity_ratio"]:.1%}'
                    )

                    st.caption(
                        "Percentage of review pairs that crossed "
                        "the high-similarity threshold used by "
                        "the project."
                    )


                    st.metric(
                        "Maximum Daily Concentration",
                        f'{data["max_daily_ratio"]:.1%}'
                    )

                    st.caption(
                        "Largest percentage of reviews that "
                        "occurred on the same day."
                    )


                # ------------------------------------------------
                # MODEL OUTPUT
                # ------------------------------------------------

                st.subheader("Model Output")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Anomaly Score",
                        f'{data["anomaly_score"]:.4f}'
                    )

                with col2:

                    st.metric(
                        "Prediction",
                        "ANOMALY"
                        if data["anomaly"]
                        else "NORMAL"
                    )

                st.caption(
                    "The anomaly score measures how unusual the "
                    "business is relative to the model's learned "
                    "data distribution. It is not a probability "
                    "of fake reviews."
                )


                # ------------------------------------------------
                # RAW RESPONSE
                # ------------------------------------------------

                with st.expander("Technical Details"):

                    st.json(data)


        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to FastAPI. "
                "Make sure the FastAPI server is running."
            )

        except requests.exceptions.Timeout:

            st.error(
                "The request timed out."
            )

        except Exception as e:

            st.error(
                f"Something went wrong: {e}"
            )