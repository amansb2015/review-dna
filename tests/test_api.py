from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import src.app as api


class FakeAnalyzer:
    def analyze_business(self, business_id):
        if business_id == "known:id":
            return {"business_id": business_id, "flagged": False, "anomaly_score": .1, "threshold": 0,
                    "features": {"review_count": 12}, "statistical_deviations": [], "disclaimer": "Signal only."}
        return None

    def top_businesses(self, limit):
        return [{"business_id": "known:id", "anomaly_score": .1, "flagged": False}][:limit]


def request_with(analyzer):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(analyzer=analyzer)))


def test_health_known_unknown_and_response_structure():
    request = request_with(FakeAnalyzer())
    assert api.health(request) == {"status": "ok", "artifacts_loaded": True}
    assert api.home(request)["project"] == "Review DNA"
    response = api.analyze("known:id", request)
    validated = api.AnalysisResponse.model_validate(response)
    assert validated.business_id == "known:id"
    assert validated.flagged is False
    assert api.top(request, 1)[0]["business_id"] == "known:id"
    paths = {route.path for route in api.app.routes}
    assert {"/health", "/", "/analyze/{business_id}", "/top"} <= paths
    with pytest.raises(HTTPException) as exc:
        api.analyze("unknown", request)
    assert exc.value.status_code == 404


def test_malformed_id_and_missing_artifacts():
    with pytest.raises(HTTPException) as malformed:
        api.analyze("   ", request_with(FakeAnalyzer()))
    assert malformed.value.status_code == 400
    request = request_with(None)
    assert api.health(request)["status"] == "unavailable"
    with pytest.raises(HTTPException) as missing:
        api.analyze("id", request)
    assert missing.value.status_code == 503
