from fastapi import FastAPI
from app.schemas import ReviewRequest, ReviewAnalysisResponse
from app.ml_inference import AspectClassifier
from app.rag_pipeline import index_brand_docs, retrieve_brand_context
from app.llm_generator import generate_review_response

app = FastAPI(title="Google Maps Reputation & Review Engine", version="1.0.0")
classifier = AspectClassifier()

@app.on_event("startup")
def startup_event():
    index_brand_docs()

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/analyze-review", response_model=ReviewAnalysisResponse)
def analyze_review(req: ReviewRequest):
    aspects, urgency = classifier.predict(req.review_text, req.rating)
    context = retrieve_brand_context(f"{req.business_name} {req.review_text}")
    return generate_review_response(req, aspects, urgency, context)
