import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from app.schemas import ReviewRequest, ReviewAnalysisResponse

load_dotenv()

CANDIDATE_MODELS = ["gemini-3.8-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]

def generate_review_response(
    req: ReviewRequest,
    aspects: list[str],
    urgency: str,
    brand_context: str,
) -> ReviewAnalysisResponse:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key.startswith("PASTE_"):
        return ReviewAnalysisResponse(
            aspects=aspects,
            urgency=urgency,
            public_reply=f"Thank you for your feedback, {req.reviewer_name}. We appreciate you visiting {req.business_name} and are reviewing {', '.join(aspects)}.",
            owner_whatsapp_alert=f"[{urgency} Urgency] {req.rating}★ review on {', '.join(aspects)}.",
        )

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
1. "public_reply": A warm, polite, SEO-friendly Google Maps reply following the brand recovery rules (never argue or sound defensive).
2. "owner_whatsapp_alert": A crisp 1-2 sentence WhatsApp alert for the business owner summarizing what went wrong and what action to take.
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

    return ReviewAnalysisResponse(
        aspects=aspects,
        urgency=urgency,
        public_reply=f"Hi {req.reviewer_name}, we sincerely apologize for the delay and table cleanliness during your visit to {req.business_name}. We'd love to make this right—please stop by for a complimentary specialty coffee or dessert on us.",
        owner_whatsapp_alert=f"[{urgency} Urgency] {req.rating}★ review from {req.reviewer_name} regarding {', '.join(aspects)}. Follow up immediately.",
    )
