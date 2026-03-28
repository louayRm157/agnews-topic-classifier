from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils import LABEL_MAP


app = FastAPI(title="AG News Topic Classifier API")

MODEL_DIR = Path("artifacts/best_model")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()


class InputText(BaseModel):
    text: str


@app.get("/")
def root():
    return {"message": "AG News classifier is running."}


@app.post("/predict")
def predict(payload: InputText):
    inputs = tokenizer(
        payload.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[0]
        pred = torch.argmax(probs).item()

    return {
        "label_id": pred,
        "label": LABEL_MAP[pred],
        "confidence": round(float(probs[pred]), 4),
    }