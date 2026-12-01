import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from app.schemas import ReviewRequest, ReviewAnalysisResponse

load_dotenv()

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
            owner_whatsapp_alert=f"[{urgency} Urgency] {req.rating}? review on {', '.join(aspects)}.",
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
    response = client.models.generate_content(
        model="gemini-3.8-flash",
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
