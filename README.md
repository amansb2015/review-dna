# Review DNA — Review Anomaly Detection System

Review DNA is an unsupervised machine learning system that analyzes Google Local review activity and identifies businesses whose overall review patterns are unusual compared with other businesses in the dataset.

The system combines behavioral, rating, reviewer, temporal, and NLP-based features to create a business-level review profile and uses Isolation Forest for anomaly detection.

> **Important:** An anomaly does not mean that a business has fake reviews. The system identifies unusual review activity patterns that may warrant further investigation.

---

## Project Overview

Online review platforms can contain unusual patterns of review activity, such as:

- unusually concentrated review activity
- low reviewer diversity
- highly similar review text
- unusual rating distributions
- unusually high review volumes
- temporal concentration of reviews

Detecting these patterns can be useful as an initial screening mechanism.

Review DNA approaches this problem as **unsupervised anomaly detection** because the dataset does not provide reliable labels identifying individual reviews as fake or genuine.

---

## How It Works

```text
Google Local Reviews Dataset
            │
            ▼
      Feature Engineering
            │
            ▼
   Business-Level Review DNA
            │
            ▼
   Standardized Feature Vectors
            │
            ▼
      Isolation Forest
            │
            ▼
     Anomaly Score
            │
            ▼
         FastAPI
            │
            ▼
       Streamlit UI