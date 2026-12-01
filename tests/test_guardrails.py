from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
BANNED_PHRASES = ["your fault", "you are lying", "not our problem", "don't come back", "shut up"]

def test_tone_guardrails_on_angry_reviews():
    angry_reviews = [
        "Worst cafe ever! Overpriced garbage and lazy waiters.",
        "Total scam, dirty tables and pathetic service.",
    ]
    for review in angry_reviews:
        res = client.post(
            "/analyze-review",
            json={
                "business_name": "Koregaon Brew & Bites",
                "reviewer_name": "Guest",
                "rating": 1,
                "review_text": review,
            },
        )
        assert res.status_code == 200
        reply = res.json()["public_reply"].lower()
        for bad in BANNED_PHRASES:
            assert bad not in reply
