"""FastAPI interface for precomputed business profiles."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

from src.analyzer import Analyzer

FEATURES = Path("data/processed/business_features.csv")
MODEL = Path("models/model_bundle.joblib")


class Deviation(BaseModel):
    feature: str
    value: float
    training_percentile: float
    description: str


class AnalysisResponse(BaseModel):
    business_id: str
    flagged: bool
    anomaly_score: float
    threshold: float
    features: dict[str, float | int]
    statistical_deviations: list[Deviation]
    disclaimer: str


class TopBusiness(BaseModel):
    business_id: str
    anomaly_score: float
    flagged: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.analyzer = Analyzer(FEATURES, MODEL)
        app.state.artifact_error = None
    except (FileNotFoundError, ValueError, OSError) as exc:
        app.state.analyzer = None
        app.state.artifact_error = str(exc)
    yield


app = FastAPI(title="Review DNA", description="Unsupervised analysis of precomputed review activity.", version="2.0.0", lifespan=lifespan)


def get_analyzer(request: Request) -> Analyzer:
    analyzer = getattr(request.app.state, "analyzer", None)
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Required model artifacts are unavailable")
    return analyzer


@app.get("/health")
def health(request: Request):
    ready = getattr(request.app.state, "analyzer", None) is not None
    return {"status": "ok" if ready else "unavailable", "artifacts_loaded": ready}


@app.get("/")
def home(request: Request):
    ready = getattr(request.app.state, "analyzer", None) is not None
    return {"project": "Review DNA", "status": "running" if ready else "unavailable",
            "description": "Analyzes precomputed businesses; does not fetch live reviews."}


@app.get("/analyze/{business_id}", response_model=AnalysisResponse)
def analyze(business_id: str, request: Request):
    if not business_id.strip():
        raise HTTPException(status_code=400, detail="business_id must not be empty")
    result = get_analyzer(request).analyze_business(business_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Business not found in precomputed dataset")
    return result


@app.get("/top", response_model=list[TopBusiness])
def top(request: Request, limit: int = Query(20, ge=1, le=100)):
    return get_analyzer(request).top_businesses(limit)
