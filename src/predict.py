import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils import LABEL_MAP


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.eval()

    inputs = tokenizer(args.text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[0]
        pred = torch.argmax(probs).item()

    print({
        "label_id": pred,
        "label": LABEL_MAP[pred],
        "confidence": round(float(probs[pred]), 4),
    })


if __name__ == "__main__":
    main()