# Review DNA 🔬
### Unsupervised Anomaly Detection for Google Local Review Activity

**Review DNA** is an end-to-end machine learning project that analyzes business-level review activity to identify unusual patterns in online reviews.

Instead of looking at individual reviews in isolation, the system builds a behavioural profile for each business using review volume, reviewer activity, rating patterns, review timing and natural language processing (NLP) features.

An Isolation Forest model then identifies businesses whose review patterns differ from the broader dataset.

The project also includes a FastAPI backend and an interactive Streamlit dashboard for exploring model results and understanding the signals behind them.

> **Important:** Unusual review activity is a signal to look closer, not evidence of fake reviews. Review DNA is an anomaly-screening system, not a fake-review classifier.

---

## Table of Contents

1. [Why I Built This Project](#-why-i-built-this-project)
2. [Project Overview](#-project-overview)
3. [Dataset and Data Audit](#-dataset-and-data-audit)
4. [System Architecture](#-system-architecture)
5. [Feature Engineering — Building a Business's Review DNA](#-feature-engineering--building-a-businesss-review-dna)
6. [NLP and Semantic Similarity](#-nlp-and-semantic-similarity)
7. [Anomaly Detection with Isolation Forest](#-anomaly-detection-with-isolation-forest)
8. [Model Evaluation](#-model-evaluation)
9. [Backend API](#-backend-api)
10. [Interactive Dashboard](#-interactive-dashboard)
11. [Project Structure](#-project-structure)
12. [Tech Stack](#-tech-stack)
13. [Getting Started](#-getting-started)
14. [Automated Tests](#-automated-tests)
15. [Limitations and Future Improvements](#-limitations-and-future-improvements)
16. [Key Learnings](#-key-learnings)

---

## 🔍 Why I Built This Project

Online reviews play an important role in how people choose restaurants, hotels, shops and other businesses.

But review activity can sometimes exhibit unusual patterns:

- A business suddenly receives an unusually large number of reviews.
- Many reviews come from a small group of reviewers.
- Different reviews contain remarkably similar language.
- Review activity is concentrated within a short period.
- A business has an unusual combination of ratings and reviewer behaviour.

Looking at a single review may not reveal these patterns. They become more meaningful when review activity is examined at the business level.

I wanted to explore whether machine learning, behavioural analysis and NLP could be combined to identify such unusual activity without relying on a pre-labelled dataset of fake and genuine reviews.

This led to Review DNA.

The central idea is simple:

**Every business has a review activity pattern. By examining that pattern across multiple dimensions, we can identify businesses that behave differently from the rest of the dataset.**

---

## 🧠 Project Overview

Review DNA follows an end-to-end data and machine learning pipeline.

1. Read and audit a large Google Local Reviews dataset.
2. Group review activity by business.
3. Extract behavioural, rating, temporal and text-based features.
4. Generate sentence embeddings for review text.
5. Calculate semantic similarity between reviews belonging to the same business.
6. Train an Isolation Forest model on business-level feature vectors.
7. Establish an anomaly threshold using the training reference population.
8. Evaluate model sensitivity using controlled synthetic review-level scenarios.
9. Expose the trained model through FastAPI.
10. Build an interactive Streamlit dashboard for business-level analysis.

The system works with precomputed review data. It does not fetch live reviews from Google Maps.

---

## 📊 Dataset and Data Audit

The project uses the California subset of the Google Local Reviews dataset from UCSD.

The raw dataset is provided as JSONL (JSON Lines), with each line representing a review record.

The dataset is large, so I started by examining its structure and quality before building the feature extraction pipeline.

### Dataset audit

The full raw-data audit processed approximately **44.48 million valid JSON records**.

| Audit measurement | Result |
|---|---:|
| Valid JSON records processed | 44,476,890 |
| Unique businesses | 307,625 |
| Missing review text | 20,719,209 |
| Missing text percentage | 46.58% |
| Reviewer ID coverage | 100% |
| Timestamp coverage | 100% |

Reviewer ID and timestamp coverage represent the proportion of valid JSON records with usable reviewer IDs and timestamps, respectively.

The business review-count distribution also showed considerable variation:

| Measurement | Review count |
|---|---:|
| Median | 45 |
| 95th percentile | 579 |
| Maximum | 8,547 |

### Why the audit mattered

The audit revealed several practical data challenges:

- A substantial proportion of reviews did not contain text.
- Businesses had very different review volumes.
- Reviewer IDs and timestamps needed to be handled consistently.
- NLP features could not be calculated for businesses without sufficient review text.

Rather than treating missing text as suspicious activity, I treated text availability as a data-quality consideration.

The feature extraction pipeline also applies a minimum review-count requirement so that businesses with very little activity do not dominate the analysis.

### Working experiment dataset

For the model development and evaluation workflow, I generated a reproducible sample of **5,000 businesses**, using a fixed random seed.

This made it possible to develop, train and evaluate the system without repeatedly processing the entire raw dataset.

The 5,000-business experiment was divided into:

- Training set: 4,000 businesses
- Held-out test set: 1,000 businesses

The raw dataset audit and the model-development sample are separate stages of the project.

---

## 🏗️ System Architecture

The project is divided into data processing, feature engineering, model training, evaluation, API and frontend components.

```text
              Google Local Reviews
                       |
                       v
                 JSONL Dataset
                       |
                       v
                  Data Audit
                       |
                       v
              Business-Level Grouping
                       |
                       v
                Feature Engineering
                       |
          +------------+-------------+
          |            |             |
          v            v             v
      Behavioural   Temporal       NLP
       Features     Features     Features
          |            |             |
          +------------+-------------+
                       |
                       v
              Business Feature Matrix
                       |
                       v
                Train / Test Split
                       |
                       v
                 Isolation Forest
                       |
                       v
                Anomaly Scores
                       |
                       v
                 FastAPI Backend
                       |
                       v
                Streamlit Dashboard
```

The pipeline separates feature generation, model training and inference. This allows the trained model to analyze precomputed business features without repeating the entire raw-data processing operation for every API request.

---

## 🧬 Feature Engineering — Building a Business's Review DNA

This is one of the most important parts of the project.

Instead of representing a business using only its average rating or total review count, I created a collection of features describing different dimensions of its review activity.

The features are grouped into four categories.

### 1. Behavioural features

These describe the relationship between businesses, reviews and reviewers.

| Feature | What it measures |
|---|---|
| `review_count` | Total number of reviews |
| `unique_reviewers` | Number of distinct reviewers |
| `reviewer_diversity` | Diversity of reviewers relative to review volume |

For example, two businesses might each have 100 reviews. One may have reviews from 95 different people, while another may have reviews from only 15 people.

Their review counts are identical, but their reviewer patterns are very different.

### 2. Rating features

These describe the distribution and variation of ratings.

| Feature | What it measures |
|---|---|
| `average_rating` | Average business rating |
| `rating_std` | Variation in ratings |
| `five_star_ratio` | Proportion of five-star reviews |
| `four_star_ratio` | Proportion of four-star reviews |
| `three_star_ratio` | Proportion of three-star reviews |
| `two_star_ratio` | Proportion of two-star reviews |
| `one_star_ratio` | Proportion of one-star reviews |

Using rating proportions instead of only the average rating helps preserve information about the underlying rating distribution.

For example, two businesses can have the same average rating but very different distributions of positive and negative reviews.

### 3. Temporal features

These describe when reviews were submitted.

| Feature | What it measures |
|---|---|
| `max_daily_ratio` | Largest proportion of a business's reviews submitted on a single day |

This feature helps identify unusually concentrated review activity.

A high daily concentration may warrant further investigation, although it does not automatically imply manipulation.

### 4. NLP and text features

These describe the textual characteristics of reviews.

| Feature | What it measures |
|---|---|
| `text_review_count` | Number of reviews containing text |
| `average_text_length` | Average length of review text |
| `semantic_similarity` | Average semantic similarity between sampled reviews |
| `high_similarity_ratio` | Proportion of evaluated pairs with high similarity |

The semantic features are explained in more detail in the next section.

### Data coverage features

I also included coverage measurements:

- `timestamp_coverage`
- `reviewer_id_coverage`
- `text_coverage`

These describe how much information is available for a business.

They are useful because incomplete data can affect the interpretation of other features.

---

## 📝 NLP and Semantic Similarity

One of the main goals of Review DNA was to incorporate NLP rather than relying exclusively on numerical review statistics.

A simple keyword or exact-text comparison would miss reviews that express similar ideas using different words.

For example:

- "The food was excellent and the staff were very friendly."
- "Amazing food, with really helpful and welcoming employees."

The wording is different, but the meaning is similar.

### Sentence Transformers

For semantic analysis, I used:

`sentence-transformers/all-MiniLM-L6-v2`

The model converts each review into a numerical sentence embedding with 384 dimensions.

These embeddings represent semantic information about the text.

### Semantic similarity pipeline

```text
             Review Text
                  |
                  v
          Text Preprocessing
                  |
                  v
         Sentence Transformer
                  |
                  v
          384-D Embeddings
                  |
                  v
          L2 Normalization
                  |
                  v
          Cosine Similarity
                  |
                  v
       Business-Level NLP Features
```

After generating embeddings, I used cosine similarity to compare review representations.

The embeddings are normalized, allowing cosine similarity to be calculated efficiently using dot products.

The resulting similarity measurements are aggregated into business-level features.

### Managing computational cost

Comparing every review against every other review can become expensive as the number of reviews increases.

To keep the process manageable, the implementation:

- Limits text embedding to a maximum of 100 reviews per business.
- Limits similarity evaluation to 1,000 pairs per business.
- Uses normalized embeddings for efficient similarity calculations.

These limits make the NLP pipeline more practical for a large dataset.

### Why semantic similarity matters

Consider a business receiving several reviews with different wording but very similar meaning.

A traditional exact-text matching approach might not recognize the relationship.

Sentence embeddings help capture this semantic relationship, providing an additional signal for the anomaly detection model.

However, similar reviews are not necessarily fake. Businesses can naturally receive similar descriptions because customers discuss the same products, services or experiences.

Semantic similarity should therefore be interpreted alongside the other features.

---

## 🌲 Anomaly Detection with Isolation Forest

Since the dataset does not provide reliable labels identifying fake and genuine reviews, I approached the problem as **unsupervised anomaly detection**.

I selected Isolation Forest from Scikit-learn.

### Why Isolation Forest?

Isolation Forest is designed to identify observations that are different from the majority of a dataset.

Instead of learning what a fraudulent business looks like from labelled examples, it isolates observations through randomly selected feature splits.

Unusual observations tend to be isolated with fewer splits than typical observations.

This makes it suitable for exploring unusual business-level review patterns when ground-truth labels are unavailable.

### Model configuration

| Parameter | Value |
|---|---|
| Algorithm | Isolation Forest |
| Number of estimators | 200 |
| Maximum samples | `auto` |
| Contamination | `auto` |
| Random seed | 42 |

### Anomaly scoring

The model produces an anomaly score for each business.

The project uses a threshold derived from the fifth percentile of the training-set scores.

Businesses with scores below this threshold are flagged for further investigation.

This is a review-budget threshold: it controls how much of the training reference population is selected for inspection.

**It is not an estimate of fraud prevalence.**

A higher or lower anomaly score should not be interpreted as a probability that a business has fake reviews.

---

## 🧪 Model Evaluation

Evaluating an unsupervised anomaly detection system is challenging when reliable ground-truth labels are unavailable.

Without verified fake-review labels, conventional supervised metrics such as accuracy, precision, recall and F1-score cannot establish real-world fraud detection performance.

I therefore used two complementary evaluation approaches.

### 1. Ranking stability

I examined whether the model produced reasonably consistent business rankings when trained with different random seeds.

The experiment used three seeds:

`42, 43, 44`

The top 5% of the 4,000-business training reference population were compared across runs. This corresponds to the top 200 businesses per run.

| Stability measurement | Result |
|---|---:|
| Mean Spearman rank correlation | 0.9656 |
| Mean top-200 Jaccard similarity | 0.8101 |

**Interpretation**

- A mean Spearman correlation of approximately 0.966 indicates strong consistency in the relative ranking of businesses across the tested runs.
- A mean Jaccard similarity of approximately 0.810 indicates substantial overlap among the top 200 selected businesses.

These results describe ranking stability, not fraud-detection accuracy.

The experiment used the same dataset and feature representation with different random seeds. It does not establish generalization to entirely new datasets.

### 2. Review-level synthetic sensitivity evaluation

I also wanted to test whether the complete feature extraction and anomaly detection pipeline would respond when unusual patterns were introduced into actual review records.

Rather than modifying only the final numerical feature vectors, I created controlled synthetic scenarios at the review-record level.

The same held-out set of 1,000 businesses was evaluated before and after each manipulation.

The model, training reference and threshold were kept fixed.

Three scenarios were tested.

#### Scenario A — Sudden review burst

Synthetic reviews were added to selected businesses using timestamps immediately after their existing latest review dates.

This increased review counts and daily review concentration, affecting `review_count`, `max_daily_ratio` and other derived features.

#### Scenario B — Semantic similarity

Review text was replaced with distinct paraphrases from controlled phrase groups.

The number of reviews, ratings, reviewer IDs and timestamps were preserved. Text length could change as a result of the replacement.

This tested whether the NLP pipeline could detect an increase in semantic similarity even when the exact wording differed.

Because the scenario deliberately introduces semantically related text, the result demonstrates sensitivity to that constructed signal. It is not independent validation of real-world suspicious-review detection.

#### Scenario C — Reviewer concentration

Twenty percent of valid reviewer IDs were reassigned to a shared synthetic reviewer ID.

This increased reviewer concentration while preserving the original number of review records.

The experiment preserved missing reviewer IDs rather than treating them as valid identities.

### Results

| Synthetic scenario | Control flagged | After manipulation | Increase |
|---|---:|---:|---:|
| Sudden review burst | 5.4% | 13.3% | +7.9 percentage points |
| Semantic similarity | 5.4% | 41.0% | +35.6 percentage points |
| Reviewer concentration | 5.4% | 23.9% | +18.5 percentage points |

### What these results tell us

The model responded to all three constructed scenarios.

- The sudden review burst increased the proportion of flagged businesses.
- The semantic similarity scenario produced the largest change, indicating that the model was sensitive to the manipulated text-similarity signal.
- The reviewer concentration scenario also increased the flagged proportion.

The semantic similarity result is particularly interesting, but it also raises an important question: could the model be overly sensitive to similar review language?

That is something that would require further testing against independently labelled data.

### Important evaluation limitations

These are controlled synthetic sensitivity experiments, not real-world fraud detection results.

The baseline flagged percentage is determined by the model's training-derived threshold and is not a known false-positive rate.

The experiments demonstrate that the system responds to selected patterns. They do not prove that the system can reliably identify actual fake reviews.

The evaluation used a legacy model bundle. The training split, feature configuration and threshold were checked for consistency, but exact feature-file and source-build provenance could not be independently verified for that bundle. This is a reproducibility limitation to address in future runs using the newer feature-build and provenance records.

I consider these distinctions important when interpreting unsupervised model performance.

---

## ⚙️ Backend API

The trained model is exposed through a FastAPI application.

The API loads the model artifacts and analyzes precomputed business-level features.

### Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API root |
| GET | `/health` | Health check |
| GET | `/analyze/{business_id}` | Analyze an individual business |
| GET | `/top` | Retrieve the highest-ranked unusual businesses |

### Example request

```http
GET /analyze/0x15326b9a3693c32b:0x30f0b8a8410e4b88
```

### Example response

```json
{
  "business_id": "0x15326b9a3693c32b:0x30f0b8a8410e4b88",
  "flagged": false,
  "anomaly_score": 0.072856,
  "threshold": -0.015079,
  "features": {
    "review_count": 22,
    "unique_reviewers": 22,
    "reviewer_diversity": 1.0,
    "average_rating": 3.545,
    "semantic_similarity": 0.2126,
    "max_daily_ratio": 0.04545
  },
  "disclaimer": "Unusual review activity is a signal to look closer, not evidence of fake reviews."
}
```

The example is abbreviated for readability.

The API also returns statistical comparisons that describe how selected business features compare with the training reference population.

These comparisons help explain unusual characteristics without presenting them as proof of fraudulent activity.

---

## 📈 Interactive Dashboard

### Dashboard Preview

**Business Analysis**

The dashboard presents the business-level anomaly assessment, including the anomaly score, review statistics and model decision.

![Review DNA Dashboard](assets/review-dna-dashboard.webp)

**Feature Analysis**

Detailed feature breakdown across review behaviour, rating patterns, text similarity and data coverage.

![Review DNA Feature Analysis](assets/review-dna-feature-analysis.webp)

### Dashboard Capabilities

- Search for a business using its Google Maps Business ID.
- View the model's flagged or not-flagged assessment.
- Inspect the anomaly score and threshold.
- Explore behavioural, rating, NLP and data-coverage features.
- View rating distribution.
- Examine statistical comparisons against the training reference population.
- Explore the highest-ranked unusual businesses.

The dashboard is designed to make the output of an unsupervised machine learning model easier to understand, rather than presenting an anomaly score without context.

---

## 📁 Project Structure

```text
review-dna/
│
├── assets/
│   ├── review-dna-dashboard.webp
│   └── review-dna-feature-analysis.webp
│
├── data/
│   ├── raw/
│   │   └── review-California_10.json
│   │
│   └── processed/
│       ├── business_features.csv
│       ├── model_results.csv
│       ├── eval_results.csv
│       ├── stability.json
│       └── review_level_synthetic_eval_results.csv
│
├── models/
│   └── model_bundle.joblib
│
├── scripts/
│   ├── build_features.py
│   └── evaluate_synthetic_reviews.py
│
├── src/
│   ├── __init__.py
│   ├── analyzer.py
│   ├── app.py
│   ├── feature_engine.py
│   ├── modeling.py
│   ├── synthetic_evaluation.py
│   └── train_models.py
│
├── tests/
│
├── streamlit_app.py
├── pyproject.toml
├── requirements.txt
├── requirements-test.txt
├── pytest.ini
├── README.md
└── CHANGELOG.md
```

The raw dataset, generated feature files and trained model artifacts are produced locally and should not be committed to GitHub unless intentionally required.

---

## 🛠️ Tech Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| NLP | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Anomaly detection | Isolation Forest |
| Backend | FastAPI |
| Frontend | Streamlit |
| API communication | Requests |
| Testing | Pytest |
| Model persistence | Joblib |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or later
- Git
- The Google Local Reviews California dataset
- Sufficient disk space for the raw dataset and generated artifacts

### 1. Clone the repository

```bash
git clone https://github.com/amansb2015/review-dna.git
cd review-dna
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

The project uses `pyproject.toml` for dependency configuration.

```bash
pip install uv
uv sync
```

`uv sync` resolves the dependencies defined in the project configuration and creates or updates the environment.

### 4. Place the dataset

Place the California review JSONL file at:

```text
data/raw/review-California_10.json
```

### 5. Build business-level features

```bash
python -m scripts.build_features --input data/raw/review-California_10.json --output data/processed/business_features.csv --max-businesses 5000 --min-reviews 10 --seed 42
```

This processes the raw review records and generates the business-level feature dataset.

### 6. Train the anomaly detection model

```bash
python -m src.train_models --features data/processed/business_features.csv --model models/model_bundle.joblib --results data/processed/model_results.csv --stability data/processed/stability.json --evaluation data/processed/eval_results.csv
```

This trains the Isolation Forest model and generates the evaluation artifacts.

### 7. Run synthetic review-level evaluation

```bash
python -m scripts.evaluate_synthetic_reviews --raw data/raw/review-California_10.json --features data/processed/business_features.csv --split-results data/processed/model_results.csv --model models/model_bundle.joblib --output data/processed/review_level_synthetic_eval_results.csv --feature-seed 42 --scenario-seed 42
```

This evaluates the model's response to controlled review-level manipulations.

### 8. Start the FastAPI backend

```bash
python -m uvicorn src.app:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### 9. Start the Streamlit dashboard

Open a second terminal, activate the virtual environment and run:

```bash
python -m streamlit run streamlit_app.py
```

The dashboard will be available at:

```text
http://localhost:8501
```

**Note:** Keep the FastAPI server running while using the Streamlit dashboard.

---

## 🧪 Automated Tests

The project includes automated tests for important components of the application.

Run the test suite from the repository root:

```bash
pytest
```

**Verified test result**

| Measurement | Result |
|---|---:|
| Tests collected | 21 |
| Tests passed | 21 |
| Tests failed | 0 |
| Execution time | 8.73 seconds |

The test suite was successfully executed using Python 3.14.4 and pytest 8.4.2.

---

## ⚠️ Limitations and Future Improvements

Review DNA is an experimental anomaly-screening system. There are several areas where it can be improved.

### Current limitations

**1. No ground-truth fraud labels**

The dataset does not provide reliable fake/genuine review labels. Therefore, real-world precision, recall and fraud-detection accuracy have not been established.

**2. Synthetic evaluation**

The controlled scenarios test sensitivity to selected manipulations. They cannot fully reproduce the complexity of real review manipulation.

**3. Semantic similarity is not proof**

Customers can naturally use similar language when describing the same products, services or experiences.

**4. Precomputed data**

The current API analyzes precomputed businesses. It does not retrieve live reviews from Google Maps.

**5. Sampling and computational limits**

The current development experiment uses 5,000 businesses, with limits on the number of texts and similarity pairs processed per business.

**6. Model artifact provenance**

The reported synthetic evaluation used a legacy model bundle whose exact feature-file and source-build provenance could not be independently verified. Future model releases should use fully traceable feature builds and model manifests.

### Potential future improvements

- Evaluate against an independently labelled review dataset.
- Expand evaluation to additional regions and datasets.
- Investigate feature importance and model explanations.
- Explore alternative anomaly detection algorithms.
- Improve temporal analysis using more detailed review activity windows.
- Introduce a data ingestion pipeline for regularly updated review data.
- Investigate methods for distinguishing natural semantic similarity from coordinated review patterns.
- Strengthen experiment reproducibility with versioned feature datasets and model provenance metadata.

---

## 💡 Key Learnings

Building Review DNA involved more than training an anomaly detection algorithm.

Some of the most important engineering and machine learning lessons from the project were:

- Working with large JSONL datasets and designing a manageable processing pipeline.
- Understanding how missing data affects feature engineering.
- Converting raw review records into meaningful business-level representations.
- Using sentence embeddings to capture semantic relationships between text.
- Combining numerical and NLP features in an unsupervised machine learning workflow.
- Understanding the limitations of Isolation Forest and threshold selection.
- Evaluating an unsupervised model when ground-truth labels are unavailable.
- Designing controlled synthetic experiments at the review-record level.
- Separating feature generation, model training, inference and API serving.
- Building a frontend that makes model outputs interpretable.
- Writing automated tests and considering reproducibility when managing model artifacts.

---

## 👨‍💻 Author

**Aman Singh Bhadouria**

Data Science | Machine Learning | NLP

- GitHub: [@amansb2015](https://github.com/amansb2015)

---

*Review DNA is an independent machine learning project developed for experimentation with behavioural analysis, NLP and unsupervised anomaly detection.*