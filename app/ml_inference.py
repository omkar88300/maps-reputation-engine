import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABELS = ["service_speed", "staff_behavior", "product_quality", "pricing", "hygiene"]
MODEL_DIR = "./models/aspect_distilbert"

class AspectClassifier:
    def __init__(self):
        self.loaded = os.path.exists(MODEL_DIR)
        if self.loaded:
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
            self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
            self.model.eval()

    def predict(self, text: str, rating: int) -> tuple[list[str], str]:
        if self.loaded:
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.sigmoid(logits).squeeze().tolist()
            aspects = [LABELS[i] for i, p in enumerate(probs) if p >= 0.5]
        else:
            t = text.lower()
            aspects = []
            if any(w in t for w in ["wait", "slow", "late", "khup slow", "vel lagla", "deri", "minutes", "forever"]): aspects.append("service_speed")
            if any(w in t for w in ["rude", "staff", "reception", "manager"]): aspects.append("staff_behavior")
            if any(w in t for w in ["cold", "stale", "taste", "quality", "bad"]): aspects.append("product_quality")
            if any(w in t for w in ["price", "expensive", "mahag", "mehenga", "overcharged", "cost"]): aspects.append("pricing")
            if any(w in t for w in ["dirty", "ghaan", "ganda", "स्वच्छ", "sticky", "washroom", "hygiene", "clean"]): aspects.append("hygiene")

        if not aspects:
            aspects = ["general_feedback"]

        urgency = "High" if rating <= 2 or len(aspects) >= 2 else ("Medium" if rating == 3 else "Low")
        return aspects, urgency
