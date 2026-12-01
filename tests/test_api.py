from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}

def test_analyze_review_schema():
    payload = {
        "business_name": "Koregaon Brew & Bites",
        "reviewer_name": "Rohan",
        "rating": 1,
        "review_text": "Waited 45 minutes and the staff was rude."
    }
    res = client.post("/analyze-review", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "service_speed" in data["aspects"]
    assert "staff_behavior" in data["aspects"]
    assert data["urgency"] == "High"
    assert len(data["public_reply"]) > 10
