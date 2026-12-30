"""Offline Cross-Encoder fine-tuning utilities for visit-boundary prediction."""

from __future__ import annotations

import csv
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RANDOM_SEED = 42
MAX_LENGTH = 512
BATCH_SIZE = 4
EPOCHS = 2
LEARNING_RATE = 1e-5
FEATURE_INPUT_COLUMNS = ("text_a", "text_b")
IDENTITY_COLUMNS = ("document_id", "pdf_file", "pair_id", "page_a", "page_b")
TARGET_COLUMN = "actual_boundary_label"
PREDICTION_COLUMNS = IDENTITY_COLUMNS + (TARGET_COLUMN, "predicted_boundary_label", "predicted_boundary_probability")


@dataclass(frozen=True)
class PairExample:
    document_id: str
    pdf_file: str
    pair_id: str
    page_a: int
    page_b: int
    text_a: str
    text_b: str
    label: int


def set_reproducible_seed(seed: int = RANDOM_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_page_text(path: Path) -> dict[tuple[str, int], str]:
    pages: dict[tuple[str, int], str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["document_id"], int(row["page_number"]))
        if key in pages:
            raise ValueError(f"Duplicate page text identity: {key}")
        pages[key] = row["page_text"]
    return pages


def load_pair_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = (*IDENTITY_COLUMNS, TARGET_COLUMN)
    if not rows or any(column not in rows[0] for column in required):
        raise ValueError(f"Unexpected pair columns in {path}")
    return rows


def build_pair_examples(rows: Iterable[dict[str, str]], pages: dict[tuple[str, int], str]) -> list[PairExample]:
    examples: list[PairExample] = []
    seen_pairs: set[tuple[str, int, int]] = set()
    for row in rows:
        document_id = row["document_id"]
        page_a = int(row["page_a"])
        page_b = int(row["page_b"])
        identity = (document_id, page_a, page_b)
        if identity in seen_pairs:
            raise ValueError(f"Duplicate page pair: {identity}")
        seen_pairs.add(identity)
        key_a = (document_id, page_a)
        key_b = (document_id, page_b)
        if key_a not in pages or key_b not in pages:
            raise ValueError(f"Missing page text for {identity}")
        label = int(row[TARGET_COLUMN])
        if label not in (0, 1):
            raise ValueError(f"Non-binary label for {identity}")
        examples.append(
            PairExample(
                document_id=document_id,
                pdf_file=row["pdf_file"],
                pair_id=row["pair_id"],
                page_a=page_a,
                page_b=page_b,
                text_a=pages[key_a],
                text_b=pages[key_b],
                label=label,
            )
        )
    return examples


def to_input_examples(examples: Iterable[PairExample]) -> list[InputExample]:
    return [InputExample(texts=[example.text_a, example.text_b], label=float(example.label)) for example in examples]


def load_offline_cross_encoder(model_name: str = MODEL_NAME, model_path: Path | None = None) -> CrossEncoder:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    checkpoint = str(model_path) if model_path is not None else model_name
    return CrossEncoder(checkpoint, device="cpu", local_files_only=True, backend="torch", max_length=MAX_LENGTH)


def train_cross_encoder(
    model: CrossEncoder,
    train_examples: list[PairExample],
    validation_examples: list[PairExample],
    output_path: Path,
) -> dict[str, Any]:
    """Fine-tune with a deterministic PyTorch loop over the Cross-Encoder.

    The installed ``CrossEncoder.fit`` API requires the optional ``datasets``
    package. This project keeps dependencies minimal, so training uses the
    installed tokenizer and sequence-classification model directly.
    """

    set_reproducible_seed()
    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE, generator=generator, collate_fn=lambda batch: batch)
    validation_loader = DataLoader(validation_examples, shuffle=False, batch_size=BATCH_SIZE, collate_fn=lambda batch: batch)
    output_path.mkdir(parents=True, exist_ok=True)

    def encode(batch: list[PairExample]) -> dict[str, torch.Tensor]:
        tokenized = model.tokenizer(
            [example.text_a for example in batch],
            [example.text_b for example in batch],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        return {key: value.to(model.device) for key, value in tokenized.items()}

    loss_function = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    best_validation_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    train_losses: list[float] = []
    validation_losses: list[float] = []
    for _epoch in range(EPOCHS):
        model.model.train()
        epoch_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model.model(**encode(batch)).logits.reshape(-1)
            labels = torch.tensor([example.label for example in batch], dtype=torch.float32, device=model.device)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu().item()))
        train_losses.append(float(sum(epoch_losses) / len(epoch_losses)))

        model.model.eval()
        validation_epoch_losses = []
        with torch.no_grad():
            for batch in validation_loader:
                logits = model.model(**encode(batch)).logits.reshape(-1)
                labels = torch.tensor([example.label for example in batch], dtype=torch.float32, device=model.device)
                validation_epoch_losses.append(float(loss_function(logits, labels).cpu().item()))
        epoch_validation_loss = float(sum(validation_epoch_losses) / len(validation_epoch_losses))
        validation_losses.append(epoch_validation_loss)
        if epoch_validation_loss < best_validation_loss:
            best_validation_loss = epoch_validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("No best model state was produced")
    model.model.load_state_dict(best_state)
    model.save(str(output_path))
    return {
        "steps_per_epoch": len(train_loader),
        "train_losses": train_losses,
        "validation_losses": validation_losses,
        "best_validation_loss": best_validation_loss,
    }


def predict_probabilities(model: CrossEncoder, examples: list[PairExample]) -> np.ndarray:
    pairs = [[example.text_a, example.text_b] for example in examples]
    raw = np.asarray(model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False), dtype=np.float64).reshape(-1)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(raw, -60, 60)))
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0).all() and (probabilities <= 1).all()):
        raise ValueError("Cross-Encoder probabilities are invalid")
    return probabilities


def prediction_rows(examples: list[PairExample], probabilities: np.ndarray) -> list[dict[str, object]]:
    if len(examples) != len(probabilities):
        raise ValueError("Prediction count does not match example count")
    rows = []
    for example, probability in zip(examples, probabilities, strict=True):
        rows.append(
            {
                "document_id": example.document_id,
                "pdf_file": example.pdf_file,
                "pair_id": example.pair_id,
                "page_a": example.page_a,
                "page_b": example.page_b,
                TARGET_COLUMN: example.label,
                "predicted_boundary_label": int(probability >= 0.5),
                "predicted_boundary_probability": float(probability),
            }
        )
    return rows
