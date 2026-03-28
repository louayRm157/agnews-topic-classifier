import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer

from src.data import load_agnews_with_validation


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=128)
    return parser.parse_args()


def main():
    args = parse_args()

    dataset = load_agnews_with_validation(seed=42)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)

    def preprocess(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=args.max_length,
        )

    encoded = dataset.map(preprocess, batched=True)
    encoded = encoded.rename_column("label", "labels")
    encoded.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    trainer = Trainer(model=model)

    predictions = trainer.predict(encoded["test"])
    preds = np.argmax(predictions.predictions, axis=1)
    labels = predictions.label_ids

    report = classification_report(labels, preds, digits=4)
    cm = confusion_matrix(labels, preds)

    print("Classification report:\n")
    print(report)
    print("\nConfusion matrix:\n", cm)

    metrics_path = Path(args.model_dir) / "test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"confusion_matrix": cm.tolist()}, f, indent=2)


if __name__ == "__main__":
    main()