from typing import List, Literal
from pydantic import BaseModel, Field

class ReviewRequest(BaseModel):
    business_name: str = Field(..., example="Koregaon Brew & Bites")
    reviewer_name: str = Field(default="Customer", example="Aarav")
    rating: int = Field(..., ge=1, le=5, example=2)
    review_text: str = Field(..., min_length=3, example="Waited 40 minutes for cold coffee and the table was sticky.")

class ReviewAnalysisResponse(BaseModel):
    aspects: List[str]
    urgency: Literal["High", "Medium", "Low"]
    public_reply: str
    owner_whatsapp_alert: str
