import os
import time
from dotenv import load_dotenv
from google import genai
from app.schemas import ReviewRequest, ReviewResponse

load_dotenv(override=True)

CANDIDATE_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


def _call_gemini(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing in .env")

    client = genai.Client(api_key=api_key)
    last_err = None
    for model_name in CANDIDATE_MODELS:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                if resp and resp.text:
                    return resp.text.strip()
            except Exception as err:
                last_err = err
                time.sleep(0.6)
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def generate_review_response(
    req: ReviewRequest,
    aspects: list[str],
    urgency: str,
    brand_context: str,
) -> ReviewResponse:
    aspect_str = ", ".join(aspects) if aspects else "general_feedback"

    if req.rating >= 4:
        goal_instruction = (
            "The customer left a positive 4 or 5-star review. Write a warm, enthusiastic, "
            "personalized thank-you reply referencing what they liked and inviting them back soon. "
            "Do NOT apologize unless they mentioned a minor issue."
        )
    else:
        goal_instruction = (
            "The customer left a negative/mixed 1 to 3-star review. Apologize sincerely without making excuses, "
            "acknowledge their specific complaint aspects, and apply the exact recovery offer from the Brand Policy below."
        )

    prompt = f"""You are the Customer Experience Manager for "{req.business_name}".
Write a concise, natural, human-sounding public Google Maps reply (2-4 sentences, under 75 words) to the customer review below.

Customer Name: {req.reviewer_name}
Star Rating: {req.rating}/5
Detected Issue Aspects: {aspect_str}
Customer Review: "{req.review_text}"

Brand & Recovery Policy Context:
{brand_context}

Instructions:
- {goal_instruction}
- Address {req.reviewer_name} by first name.
- Never sound robotic, never use placeholders like [Owner Name], and do not repeat the prompt.
- Output ONLY the final public reply text."""

    try:
        public_reply = _call_gemini(prompt)
    except Exception:
        if req.rating >= 4:
            public_reply = (
                f"Thank you so much, {req.reviewer_name}! We are thrilled you had a great experience at "
                f"{req.business_name} and look forward to welcoming you back soon."
            )
        else:
            public_reply = (
                f"Hi {req.reviewer_name}, we sincerely apologize for falling short during your visit to "
                f"{req.business_name}. We take {aspect_str} seriously and would love to make this right on your next visit."
            )

    if req.rating <= 2 or urgency == "High":
        owner_alert = (
            f"🚨 URGENT ({req.rating}★) at {req.business_name} | Reviewer: {req.reviewer_name} | "
            f"Issues: {aspect_str} | Review: \"{req.review_text}\""
        )
    elif req.rating == 3 or urgency == "Medium":
        owner_alert = (
            f"⚠️ Attention ({req.rating}★) at {req.business_name} | Reviewer: {req.reviewer_name} | "
            f"Issues: {aspect_str} | Review: \"{req.review_text}\""
        )
    else:
        owner_alert = (
            f"🌟 Positive ({req.rating}★) at {req.business_name} | Reviewer: {req.reviewer_name} | "
            f"Highlights: {aspect_str}"
        )

    return ReviewResponse(
        business_name=req.business_name,
        reviewer_name=req.reviewer_name,
        rating=req.rating,
        aspects=aspects,
        urgency=urgency,
        public_reply=public_reply,
        owner_whatsapp_alert=owner_alert,
    )