from fastapi import FastAPI, HTTPException

from src.analyzer import analyze_business


# ============================================================
# CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Review DNA",
    description=(
        "NLP-based review anomaly analysis system"
    ),
    version="1.0.0"
)


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():

    return {
        "project": "Review DNA",
        "status": "running"
    }


# ============================================================
# ANALYZE BUSINESS
# ============================================================

@app.get("/analyze/{business_id}")
def analyze(business_id: str):

    result = analyze_business(
        business_id
    )

    if result is None:

        raise HTTPException(
            status_code=404,
            detail="Business not found"
        )

    return result