from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer


def clean_text(text: str) -> str:
    if text is None:
        return ""
    return " ".join(str(text).replace("\x00", " ").split()).strip()


def normalize_text(example):
    example["text"] = clean_text(example["text"])
    return example


def load_agnews_with_validation(seed: int = 42) -> DatasetDict:
    dataset = load_dataset("ag_news")

    train_valid = dataset["train"].train_test_split(
        test_size=0.1,
        seed=seed,
        stratify_by_column="label"
    )

    processed = DatasetDict(
        {
            "train": train_valid["train"],
            "validation": train_valid["test"],
            "test": dataset["test"],
        }
    )

    processed = processed.map(normalize_text)
    return processed


def tokenize_dataset(dataset: DatasetDict, tokenizer_name: str, max_length: int = 128) -> DatasetDict:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def preprocess(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    encoded = dataset.map(preprocess, batched=True)
    encoded = encoded.rename_column("label", "labels")
    encoded.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return encoded