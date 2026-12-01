import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from app.schemas import ReviewRequest, ReviewAnalysisResponse

load_dotenv(override=True)

CANDIDATE_MODELS = ["gemini-3.8-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]

def _fallback_response(req: ReviewRequest, aspects: list[str], urgency: str) -> ReviewAnalysisResponse:
    if req.rating >= 4:
        return ReviewAnalysisResponse(
            aspects=aspects,
            urgency=urgency,
            public_reply=f"Thank you so much for the {req.rating}-star review, {req.reviewer_name}! We are thrilled you enjoyed your experience at {req.business_name} and look forward to welcoming you back soon.",
            owner_whatsapp_alert=f"[{urgency} Urgency] {req.rating}★ positive review from {req.reviewer_name} ({', '.join(aspects)}). No immediate recovery needed.",
        )
    return ReviewAnalysisResponse(
        aspects=aspects,
        urgency=urgency,
        public_reply=f"Hi {req.reviewer_name}, we sincerely apologize for falling short during your visit to {req.business_name}. We take {', '.join(aspects)} seriously and would love to make this right on your next visit.",
        owner_whatsapp_alert=f"[{urgency} Urgency] {req.rating}★ review from {req.reviewer_name} regarding {', '.join(aspects)}. Follow up immediately.",
    )

def generate_review_response(
    req: ReviewRequest,
    aspects: list[str],
    urgency: str,
    brand_context: str,
) -> ReviewAnalysisResponse:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key.startswith("PASTE_"):
        return _fallback_response(req, aspects, urgency)

    client = genai.Client(api_key=api_key)
    prompt = f"""
You are a customer reputation manager for {req.business_name}.
Follow these brand guidelines strictly:
{brand_context}

Customer Name: {req.reviewer_name}
Rating: {req.rating}/5
Detected Issues: {', '.join(aspects)} (Urgency: {urgency})
Review: "{req.review_text}"

Return ONLY valid JSON with two keys:
1. "public_reply": If rating is 4 or 5 stars, write a warm, appreciative thank-you reply (do NOT apologize or offer compensation). If rating is 1-3 stars, write a polite, empathetic recovery reply following the brand guidelines.
2. "owner_whatsapp_alert": A crisp 1-2 sentence WhatsApp alert for the business owner summarizing the review and whether any action is needed.
"""
    for model_name in CANDIDATE_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.3,
                ),
            )
            parsed = json.loads(response.text)
            return ReviewAnalysisResponse(
                aspects=aspects,
                urgency=urgency,
                public_reply=parsed["public_reply"],
                owner_whatsapp_alert=parsed["owner_whatsapp_alert"],
            )
        except Exception:
            continue

    return _fallback_response(req, aspects, urgency)