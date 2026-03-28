import argparse
from pathlib import Path

import numpy as np
import torch

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from src.data import load_agnews_with_validation
from src.utils import ensure_dir, save_json, set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--output_dir", type=str, default="artifacts/best_model")
    return parser.parse_args()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def main():
    args = parse_args()
    set_seed(args.seed)

    raw_dataset = load_agnews_with_validation(seed=args.seed)
    raw_dataset["train"] = raw_dataset["train"].select(range(4000))
    raw_dataset["validation"] = raw_dataset["validation"].select(range(1000))
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def preprocess(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=args.max_length,
        )

    encoded = raw_dataset.map(preprocess, batched=True)
    encoded = encoded.rename_column("label", "labels")
    encoded.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=4
    )
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    output_dir = ensure_dir(args.output_dir)
    logs_dir = ensure_dir(Path(output_dir) / "logs")

    training_args = TrainingArguments(
    output_dir=str(output_dir),
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=args.lr,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    num_train_epochs=args.epochs,
    weight_decay=args.weight_decay,
    logging_dir=str(logs_dir),
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    save_total_limit=2,
    report_to="none",
    seed=args.seed,
    )

    trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded["train"],
    eval_dataset=encoded["validation"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

    trainer.train()
    eval_metrics = trainer.evaluate(encoded["validation"])

    predictions = trainer.predict(encoded["validation"])
    preds = np.argmax(predictions.predictions, axis=1)
    labels = predictions.label_ids
    cm = confusion_matrix(labels, preds).tolist()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    save_json(eval_metrics, Path(output_dir) / "eval_metrics.json")
    save_json({"confusion_matrix": cm}, Path(output_dir) / "confusion_matrix.json")

    print("Final validation metrics:", eval_metrics)
    print("Model saved to:", output_dir)
    print("CUDA available:", torch.cuda.is_available())


if __name__ == "__main__":
    main()