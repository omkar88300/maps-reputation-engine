from app.ml_inference import AspectClassifier


def test_hinglish_marathi_aspect_detection():
    clf = AspectClassifier()
    aspects, urgency = clf.predict("Coffee chan hoti pan service khup slow hoti ani table ghaan hota", 1)
    assert "service_speed" in aspects
    assert "hygiene" in aspects
    assert urgency == "High"