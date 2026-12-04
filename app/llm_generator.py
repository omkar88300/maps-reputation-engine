import os
import time
from dotenv import load_dotenv
from google import genai
from app.schemas import ReviewRequest, ReviewAnalysisResponse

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
                time.sleep(0.5)
    raise RuntimeError(f"Gemini call failed: {last_err}")


def generate_review_response(
    req: ReviewRequest,
    aspects: list[str],
    urgency: str,
    brand_context: str,
) -> ReviewAnalysisResponse:
    aspect_str = ", ".join(aspects) if aspects else "general_feedback"

    if req.rating >= 4:
        goal_instruction = (
            "The customer left a positive 4 or 5-star review. Write a warm, enthusiastic, "
            "personalized thank-you reply referencing the exact detail they praised and inviting them back soon. "
            "Do NOT apologize unless they mentioned a minor issue."
        )
    else:
        goal_instruction = (
            "The customer left a negative/mixed 1 to 3-star review. Apologize sincerely without excuses, "
            "explicitly reference the exact issue from their review text, and apply the recovery offer from the Brand Policy."
        )

    prompt = f"""You are the Customer Experience Manager for 
STRICT LANGUAGE MIRRORING:
- Detect the exact language of the customer review (English, Marathi, Hindi, or Hinglish/Romanized Marathi-Hindi).
- If the customer wrote in Hinglish or Marathi (e.g., "Biryani ekdam kadak hoti pan service khup slow hoti"), you MUST write public_reply in natural, polite Hinglish/Marathi (e.g., "Namaskar! Biryani avadlyabaddal khup dhanyavad, pan slow service ani cleanliness sathi aamhi manapasun maafi magto...").
- Only reply in English if the customer review is written in English.
- Keep owner_whatsapp_alert in concise English."{req.business_name}".
Write a unique, natural, human-sounding public Google Maps reply (2-4 sentences, under 75 words) tailored specifically to this customer's review.

Customer Name: {req.reviewer_name}
Star Rating: {req.rating}/5
Detected Issue Aspects: {aspect_str}
Exact Customer Review: "{req.review_text}"

Brand & Recovery Policy Context:
{brand_context}

Rules:
- {goal_instruction}
- Directly mention a specific detail from "{req.review_text}" so every reply is unique.
- Address {req.reviewer_name} by first name.
- Never use generic boilerplate or placeholders like [Owner Name].
- Output ONLY the final public reply text."""

    try:
        public_reply = _call_gemini(prompt)
    except Exception as exc:
        print(f"[LLM WARNING] Falling back because: {exc}")
        if req.rating >= 4:
            public_reply = (
                f"Thank you so much, {req.reviewer_name}! We are thrilled you enjoyed your visit to "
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

    return ReviewAnalysisResponse(
        aspects=aspects,
        urgency=urgency,
        public_reply=public_reply,
        owner_whatsapp_alert=owner_alert,
    )