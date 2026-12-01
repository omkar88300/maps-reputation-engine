import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "distilbert-base-uncased"
LABELS = ["service_speed", "staff_behavior", "product_quality", "pricing", "hygiene"]
SAVE_DIR = "./models/aspect_distilbert"

data = [
    ("Waited 45 minutes for cold coffee and the table was sticky.", [1, 0, 1, 0, 1]),
    ("Rude receptionist at the desk, overcharged for basic consultation.", [0, 1, 0, 1, 0]),
    ("Amazing pasta, super friendly staff, and reasonable prices!", [0, 0, 0, 0, 0]),
    ("Washroom was dirty and plates had grease marks.", [0, 0, 0, 0, 1]),
    ("Delivery took forever and food arrived stale.", [1, 0, 1, 0, 0]),
    ("Great doctor, explained everything patiently, worth every rupee.", [0, 0, 0, 0, 0]),
] * 40

df = pd.DataFrame(data, columns=["text", "labels"])
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class ReviewDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(list(texts), truncation=True, padding=True, max_length=128)
        self.labels = [torch.tensor(l, dtype=torch.float) for l in labels]

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = ReviewDataset(train_df["text"], train_df["labels"])
val_dataset = ReviewDataset(val_df["text"], val_df["labels"])

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    problem_type="multi_label_classification",
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)
    return {"macro_f1": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4)}

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=10,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

if __name__ == "__main__":
    trainer.train()
    print("Evaluation:", trainer.evaluate())
    os.makedirs(SAVE_DIR, exist_ok=True)
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
