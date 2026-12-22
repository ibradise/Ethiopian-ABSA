from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import sys
import time
import tomllib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "t012_absa_heads.toml"
NEG_INF_LABEL = -100


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(config_arg: str | None = None) -> dict[str, Any]:
    path = Path(config_arg) if config_arg else DEFAULT_CONFIG
    if not path.is_absolute():
        path = ROOT / path
    with path.open("rb") as handle:
        cfg = tomllib.load(handle)
    cfg["_config_path"] = str(path.resolve())
    return cfg


def cfg_path(cfg: dict[str, Any], *keys: str) -> Path:
    value: Any = cfg
    for key in keys:
        value = value[key]
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path


def rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_lines(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in sorted(values):
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": rel_path(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def directory_records(directory: Path, exclude: set[str] | None = None) -> list[dict[str, Any]]:
    exclude = exclude or set()
    records = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(directory).as_posix()
        if relative in exclude:
            continue
        records.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return records


def directory_record(directory: Path) -> dict[str, Any]:
    files = directory_records(directory)
    digest = hashlib.sha256()
    for item in files:
        digest.update(f"{item['path']}:{item['bytes']}:{item['sha256']}\n".encode("utf-8"))
    return {
        "path": rel_path(directory),
        "files": files,
        "total_bytes": sum(item["bytes"] for item in files),
        "tree_sha256": digest.hexdigest(),
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_info(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": package_version("transformers"),
        "tokenizers": package_version("tokenizers"),
        "safetensors": package_version("safetensors"),
        "tensorboard": package_version("tensorboard"),
        "accelerate": package_version("accelerate"),
        "device": str(cfg["model"]["device"]),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
    }


class AbsaModel(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        num_aspects: int,
        num_sentiments: int,
        hidden_size: int,
        dropout: float,
    ):
        super().__init__()
        self.encoder = encoder
        self.num_aspects = num_aspects
        self.num_sentiments = num_sentiments
        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(dropout)
        self.aspect_head = nn.Linear(hidden_size, num_aspects)
        self.sentiment_head = nn.Linear(hidden_size, num_aspects * num_sentiments)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = encoder_outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled = self.dropout(pooled)
        aspect_logits = self.aspect_head(pooled)
        sentiment_logits = self.sentiment_head(pooled).view(
            -1, self.num_aspects, self.num_sentiments
        )
        return {
            "aspect_logits": aspect_logits,
            "sentiment_logits": sentiment_logits,
        }


class AbsaDataset(Dataset):
    def __init__(self, features: list[dict[str, torch.Tensor]]):
        self.features = features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.features[index]


class AbsaCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_length = max(int(item["input_ids"].shape[0]) for item in batch)
        batch_size = len(batch)
        input_ids = torch.full(
            (batch_size, max_length), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
        for index, item in enumerate(batch):
            length = int(item["input_ids"].shape[0])
            input_ids[index, :length] = item["input_ids"]
            attention_mask[index, :length] = item["attention_mask"]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "aspect_labels": torch.stack([item["aspect_labels"] for item in batch]),
            "sentiment_labels": torch.stack([item["sentiment_labels"] for item in batch]),
        }


def build_absa_model(cfg: dict[str, Any]) -> AbsaModel:
    model_dir = cfg_path(cfg, "paths", "model_dir")
    aspects = list(cfg["labels"]["aspects"])
    sentiments = list(cfg["labels"]["sentiments"])
    mlm = AutoModelForMaskedLM.from_pretrained(str(model_dir), local_files_only=True)
    if not hasattr(mlm, "roberta"):
        raise RuntimeError("TASK 011 checkpoint does not expose roberta encoder")
    encoder = mlm.roberta
    del mlm
    model = AbsaModel(
        encoder=encoder,
        num_aspects=len(aspects),
        num_sentiments=len(sentiments),
        hidden_size=int(cfg["model"]["hidden_size"]),
        dropout=float(cfg["model"]["dropout"]),
    )
    if int(model.encoder.config.hidden_size) != int(cfg["model"]["hidden_size"]):
        raise RuntimeError("encoder hidden_size does not match config")
    if int(model.encoder.config.vocab_size) != int(cfg["model"]["expected_vocab_size"]):
        raise RuntimeError("encoder vocab size does not match config")
    if int(model.encoder.config.max_position_embeddings) < int(
        cfg["tokenization"]["max_length"]
    ):
        raise RuntimeError("encoder max_position_embeddings is too small for max_length")
    if bool(cfg["training"]["gradient_checkpointing"]):
        model.encoder.gradient_checkpointing_enable()
    model.to(cfg["model"]["device"])
    return model


def snapshot_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    files = {
        "config": Path(cfg["_config_path"]),
        "splits": cfg_path(cfg, "paths", "splits"),
        "annotation_pool": cfg_path(cfg, "paths", "annotation_pool"),
        "annotations": cfg_path(cfg, "paths", "annotations"),
    }
    dirs = {
        "model_dir": cfg_path(cfg, "paths", "model_dir"),
    }
    return {
        "files": {name: file_record(path) for name, path in files.items()},
        "directories": {name: directory_record(path) for name, path in dirs.items()},
    }


def check_environment(cfg: dict[str, Any]) -> None:
    model_dir = cfg_path(cfg, "paths", "model_dir")
    model_file = model_dir / "model.safetensors"
    tokenizer_file = model_dir / "tokenizer.json"
    report_file = model_dir / "mlm_report.json"
    if not model_file.exists() or not tokenizer_file.exists() or not report_file.exists():
        raise RuntimeError(f"missing TASK 011 checkpoint files under {model_dir}")
    model_hash = sha256_file(model_file)
    tokenizer_hash = sha256_file(tokenizer_file)
    report_hash = sha256_file(report_file)
    if model_hash != cfg["model"]["expected_model_sha256"]:
        raise RuntimeError(f"source model hash mismatch: {model_hash}")
    if tokenizer_hash != cfg["model"]["expected_tokenizer_json_sha256"]:
        raise RuntimeError(f"source tokenizer hash mismatch: {tokenizer_hash}")
    if report_hash != cfg["model"]["expected_model_report_sha256"]:
        raise RuntimeError(f"source report hash mismatch: {report_hash}")
    expected_vocab = int(cfg["model"]["expected_vocab_size"])
    if expected_vocab != 70298:
        raise RuntimeError(f"unexpected expected_vocab_size: {expected_vocab}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if len(tokenizer) != expected_vocab:
        raise RuntimeError(f"tokenizer length {len(tokenizer)} != {expected_vocab}")


def label_maps(cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    aspects = list(cfg["labels"]["aspects"])
    sentiments = list(cfg["labels"]["sentiments"])
    if len(aspects) != 10 or len(set(aspects)) != 10:
        raise RuntimeError("expected exactly 10 unique aspect labels")
    if len(sentiments) != 3 or len(set(sentiments)) != 3:
        raise RuntimeError("expected exactly 3 unique sentiment labels")
    return aspects, sentiments


def load_absa_data(cfg: dict[str, Any]) -> dict[str, Any]:
    aspects, sentiments = label_maps(cfg)
    aspect_to_idx = {name: index for index, name in enumerate(aspects)}
    sentiment_to_idx = {name: index for index, name in enumerate(sentiments)}
    allowed_aspects = set(aspects)
    allowed_sentiments = set(sentiments)
    allowed_languages = set(cfg["data"]["allowed_languages"])

    split_path = cfg_path(cfg, "paths", "splits")
    pool_path = cfg_path(cfg, "paths", "annotation_pool")
    annotation_path = cfg_path(cfg, "paths", "annotations")
    split_version = cfg["data"]["split_version"]
    train_split = cfg["data"]["train_split"]
    validation_split = cfg["data"]["validation_split"]
    test_split = cfg["data"]["test_split"]
    allowed_splits = {train_split, validation_split}
    known_splits = allowed_splits | {test_split}

    split_ids: dict[str, list[str]] = {name: [] for name in known_splits}
    split_meta: dict[str, dict[str, Any]] = {}
    with split_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split_version") != split_version:
                raise RuntimeError(f"unexpected split_version: {row.get('split_version')}")
            review_id = row.get("review_id")
            split = row.get("split")
            if not review_id or review_id in split_meta:
                raise RuntimeError(f"invalid or duplicate review_id in split manifest: {review_id}")
            if split not in known_splits:
                raise RuntimeError(f"unexpected split: {split}")
            if row.get("language") not in allowed_languages:
                raise RuntimeError(f"unexpected split language: {row.get('language')}")
            split_meta[review_id] = row
            split_ids[split].append(review_id)

    expected_total = int(cfg["data"]["expected_total"])
    if len(split_meta) != expected_total:
        raise RuntimeError(f"expected {expected_total} split rows, found {len(split_meta)}")
    for split_name in sorted(known_splits):
        split_ids[split_name] = sorted(split_ids[split_name])
        expected = int(cfg["data"]["expected"]["split_counts"][split_name])
        if len(split_ids[split_name]) != expected:
            raise RuntimeError(
                f"expected {expected} {split_name} rows, found {len(split_ids[split_name])}"
            )

    train_ids = split_ids[train_split]
    validation_ids = split_ids[validation_split]
    test_ids = split_ids[test_split]
    allowed_ids = set(train_ids) | set(validation_ids)
    test_id_set = set(test_ids)
    if allowed_ids & test_id_set:
        raise RuntimeError("train/validation IDs overlap test IDs")

    text_field = cfg["data"]["text_field"]
    texts: dict[str, str] = {}
    skipped_pool_test = 0
    skipped_pool_other = 0
    with pool_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            review_id = row.get("review_id")
            if review_id not in split_meta:
                raise RuntimeError(f"pool review_id missing from split manifest: {review_id}")
            if review_id in test_id_set:
                skipped_pool_test += 1
                continue
            if review_id not in allowed_ids:
                skipped_pool_other += 1
                continue
            if review_id in texts:
                raise RuntimeError(f"duplicate pool review_id: {review_id}")
            text = row.get(text_field)
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError(f"missing normalized text for review {review_id}")
            if row.get("language") != split_meta[review_id].get("language"):
                raise RuntimeError(f"language mismatch between pool and split for {review_id}")
            if row.get("application") != split_meta[review_id].get("application"):
                raise RuntimeError(f"application mismatch between pool and split for {review_id}")
            texts[review_id] = text
    if skipped_pool_test != len(test_ids):
        raise RuntimeError(
            f"expected to skip {len(test_ids)} test pool rows, skipped {skipped_pool_test}"
        )
    if skipped_pool_other:
        raise RuntimeError(f"skipped unexpected pool rows: {skipped_pool_other}")
    if set(texts) != allowed_ids:
        raise RuntimeError("annotation pool IDs do not match train/validation split IDs")

    annotations: dict[str, dict[str, Any]] = {}
    skipped_annotation_test = 0
    skipped_annotation_other = 0
    with annotation_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            review_id = row.get("review_id")
            if review_id not in split_meta:
                raise RuntimeError(f"annotation review_id missing from split manifest: {review_id}")
            if review_id in test_id_set:
                skipped_annotation_test += 1
                continue
            if review_id not in allowed_ids:
                skipped_annotation_other += 1
                continue
            if review_id in annotations:
                raise RuntimeError(f"duplicate annotation review_id: {review_id}")
            annotations[review_id] = row
    if skipped_annotation_test != len(test_ids):
        raise RuntimeError(
            f"expected to skip {len(test_ids)} test annotation rows, skipped {skipped_annotation_test}"
        )
    if skipped_annotation_other:
        raise RuntimeError(f"skipped unexpected annotation rows: {skipped_annotation_other}")
    if set(annotations) != allowed_ids:
        raise RuntimeError("annotation IDs do not match train/validation split IDs")

    expected_annotator = cfg["data"]["expected_annotator"]
    expected_version = cfg["data"]["expected_annotation_version"]
    expected_status = cfg["data"]["expected_review_status"]
    metadata_counts = {
        "annotator": Counter(),
        "annotation_version": Counter(),
        "review_status": Counter(),
    }
    per_split_records: dict[str, list[dict[str, Any]]] = {train_split: [], validation_split: []}

    for split_name in (train_split, validation_split):
        for review_id in split_ids[split_name]:
            row = annotations[review_id]
            meta_row = split_meta[review_id]
            if row.get("language") != meta_row.get("language") or row.get("application") != meta_row.get("application"):
                raise RuntimeError(f"annotation metadata mismatch for {review_id}")
            metadata_counts["annotator"][str(row.get("annotator"))] += 1
            metadata_counts["annotation_version"][str(row.get("annotation_version"))] += 1
            metadata_counts["review_status"][str(row.get("review_status"))] += 1
            if row.get("annotator") != expected_annotator:
                raise RuntimeError(f"unexpected annotator for {review_id}: {row.get('annotator')}")
            if row.get("annotation_version") != expected_version:
                raise RuntimeError(f"unexpected annotation_version for {review_id}")
            if row.get("review_status") != expected_status:
                raise RuntimeError(f"unexpected review_status for {review_id}")
            raw_aspects = row.get("aspects")
            if not isinstance(raw_aspects, list):
                raise RuntimeError(f"aspects must be a list for {review_id}")
            gold_aspects: list[int] = []
            gold_sentiments: dict[int, int] = {}
            for item in raw_aspects:
                if not isinstance(item, dict):
                    raise RuntimeError(f"invalid aspect item for {review_id}")
                aspect_name = item.get("aspect")
                sentiment_name = item.get("sentiment")
                if aspect_name not in allowed_aspects:
                    raise RuntimeError(f"unknown aspect {aspect_name} for {review_id}")
                if sentiment_name not in allowed_sentiments:
                    raise RuntimeError(f"unknown sentiment {sentiment_name} for {review_id}")
                aspect_idx = aspect_to_idx[aspect_name]
                if aspect_idx in gold_sentiments:
                    raise RuntimeError(f"duplicate aspect row {aspect_name} for {review_id}")
                if not isinstance(item.get("evidence"), str) or not item["evidence"].strip():
                    raise RuntimeError(f"missing evidence for {review_id} {aspect_name}")
                if item.get("confidence") not in {"low", "medium", "high"}:
                    raise RuntimeError(f"invalid confidence for {review_id} {aspect_name}")
                gold_aspects.append(aspect_idx)
                gold_sentiments[aspect_idx] = sentiment_to_idx[sentiment_name]
            gold_aspects.sort()
            if bool(gold_aspects) != bool(meta_row.get("has_aspect")):
                raise RuntimeError(f"has_aspect mismatch for {review_id}")
            per_split_records[split_name].append(
                {
                    "review_id": review_id,
                    "application": meta_row.get("application"),
                    "language": meta_row.get("language"),
                    "text": texts[review_id],
                    "gold_aspects": tuple(gold_aspects),
                    "gold_sentiments": gold_sentiments,
                }
            )

    def stats_for(split_name: str, records: list[dict[str, Any]]) -> dict[str, Any]:
        language_counts = Counter(record["language"] for record in records)
        aspect_counts = Counter()
        sentiment_counts = Counter()
        pair_counts: dict[str, dict[str, int]] = {
            aspect: {sentiment: 0 for sentiment in sentiments} for aspect in aspects
        }
        for record in records:
            for aspect_idx in record["gold_aspects"]:
                aspect_name = aspects[aspect_idx]
                sentiment_name = sentiments[record["gold_sentiments"][aspect_idx]]
                aspect_counts[aspect_name] += 1
                sentiment_counts[sentiment_name] += 1
                pair_counts[aspect_name][sentiment_name] += 1
        with_aspect = sum(1 for record in records if record["gold_aspects"])
        zero_cells = [
            {"aspect": aspect_name, "sentiment": sentiment_name}
            for aspect_name in aspects
            for sentiment_name in sentiments
            if pair_counts[aspect_name][sentiment_name] == 0
        ]
        return {
            "reviews": len(records),
            "with_aspect": with_aspect,
            "no_aspect": len(records) - with_aspect,
            "aspect_rows": sum(aspect_counts.values()),
            "languages": {language: language_counts.get(language, 0) for language in sorted(allowed_languages)},
            "aspects": {aspect: aspect_counts.get(aspect, 0) for aspect in aspects},
            "sentiments": {sentiment: sentiment_counts.get(sentiment, 0) for sentiment in sentiments},
            "aspect_sentiment_counts": pair_counts,
            "zero_support_aspect_sentiment_cells": zero_cells,
            "sparse_aspects_le_12_rows": [
                aspect for aspect in aspects if 0 < aspect_counts.get(aspect, 0) <= 12
            ],
        }

    train_stats = stats_for(train_split, per_split_records[train_split])
    validation_stats = stats_for(validation_split, per_split_records[validation_split])

    for split_name, stats in ((train_split, train_stats), (validation_split, validation_stats)):
        expected = cfg["data"]["expected"]
        if stats["aspect_rows"] != int(expected["aspect_rows"][split_name]):
            raise RuntimeError(
                f"{split_name} aspect rows {stats['aspect_rows']} != expected {expected['aspect_rows'][split_name]}"
            )
        if stats["with_aspect"] != int(expected["with_aspect"][split_name]):
            raise RuntimeError(
                f"{split_name} with_aspect {stats['with_aspect']} != expected {expected['with_aspect'][split_name]}"
            )
        expected_langs = expected["languages"][split_name]
        for language in sorted(allowed_languages):
            if stats["languages"][language] != int(expected_langs[language]):
                raise RuntimeError(f"{split_name} language count mismatch for {language}")
        if any(stats["aspects"][aspect] == 0 for aspect in aspects):
            raise RuntimeError(f"{split_name} has an aspect with zero support")
        if any(stats["sentiments"][sentiment] == 0 for sentiment in sentiments):
            raise RuntimeError(f"{split_name} has a sentiment with zero support")

    train_text_hashes = {record["review_id"]: sha256_text(record["text"]) for record in per_split_records[train_split]}
    validation_text_hashes = {
        record["review_id"]: sha256_text(record["text"])
        for record in per_split_records[validation_split]
    }
    train_val_text_overlap = len(set(train_text_hashes.values()) & set(validation_text_hashes.values()))
    train_val_id_overlap = len(set(train_ids) & set(validation_ids))
    leakage_guards = {
        "split_ids_disjoint": not (set(train_ids) & set(validation_ids))
        and not (set(train_ids) & test_id_set)
        and not (set(validation_ids) & test_id_set),
        "train_validation_id_overlap": train_val_id_overlap,
        "train_validation_exact_text_overlap": train_val_text_overlap,
        "test_rows_loaded_into_train_dataset": 0,
        "test_rows_loaded_into_validation_dataset": 0,
        "test_rows_used_for_training": 0,
        "test_rows_used_for_validation": 0,
        "test_text_rows_loaded": 0,
        "test_label_rows_loaded": 0,
        "test_pool_rows_skipped": skipped_pool_test,
        "test_annotation_rows_skipped": skipped_annotation_test,
        "use_test_data": False,
    }
    if (
        not leakage_guards["split_ids_disjoint"]
        or train_val_id_overlap != 0
        or train_val_text_overlap != 0
    ):
        raise RuntimeError(f"leakage guard failed: {leakage_guards}")

    summary = {
        "split_version": split_version,
        "split_counts_source_manifest": {split_name: len(split_ids[split_name]) for split_name in sorted(known_splits)},
        "allowed_modeling_splits": [train_split, validation_split],
        "dataset_examples_loaded": {
            train_split: len(per_split_records[train_split]),
            validation_split: len(per_split_records[validation_split]),
            test_split: 0,
        },
        "train_id_sha256": sha256_lines(train_ids),
        "validation_id_sha256": sha256_lines(validation_ids),
        "train_text_hybrid_sha256": sha256_lines(
            [f"{review_id}:{train_text_hashes[review_id]}" for review_id in train_ids]
        ),
        "validation_text_hybrid_sha256": sha256_lines(
            [f"{review_id}:{validation_text_hashes[review_id]}" for review_id in validation_ids]
        ),
        "train": train_stats,
        "validation": validation_stats,
        "label_metadata": {
            "annotator_counts": dict(sorted(metadata_counts["annotator"].items())),
            "annotation_version_counts": dict(sorted(metadata_counts["annotation_version"].items())),
            "review_status_counts": dict(sorted(metadata_counts["review_status"].items())),
            "all_used_labels_assistant_draft": metadata_counts["annotator"] == {expected_annotator: len(allowed_ids)},
            "all_used_labels_pending_review": metadata_counts["review_status"] == {expected_status: len(allowed_ids)},
        },
        "leakage_guards": leakage_guards,
    }
    return {
        "summary": summary,
        "records": per_split_records,
        "aspects": aspects,
        "sentiments": sentiments,
    }


def tokenize_records(
    tokenizer,
    records: list[dict[str, Any]],
    max_length: int,
    aspects: list[str],
    sentiments: list[str],
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    texts = [record["text"] for record in records]
    untruncated = tokenizer(
        texts,
        truncation=False,
        padding=False,
        add_special_tokens=True,
        return_attention_mask=False,
    )["input_ids"]
    untruncated_lengths = [len(ids) for ids in untruncated]
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
        add_special_tokens=True,
        return_attention_mask=True,
    )
    features: list[dict[str, torch.Tensor]] = []
    for index, record in enumerate(records):
        input_ids = list(encoded["input_ids"][index])
        attention_mask = list(encoded["attention_mask"][index])
        if len(input_ids) != len(attention_mask) or not input_ids:
            raise RuntimeError(f"invalid tokenized record {record['review_id']}")
        aspect_labels = [0.0] * len(aspects)
        sentiment_labels = [NEG_INF_LABEL] * len(aspects)
        for aspect_idx in record["gold_aspects"]:
            aspect_labels[aspect_idx] = 1.0
            sentiment_labels[aspect_idx] = record["gold_sentiments"][aspect_idx]
        if sum(aspect_labels) != len(record["gold_aspects"]):
            raise RuntimeError(f"aspect target mismatch for {record['review_id']}")
        for aspect_idx in range(len(aspects)):
            if aspect_idx in record["gold_sentiments"]:
                if sentiment_labels[aspect_idx] not in range(len(sentiments)):
                    raise RuntimeError(f"sentiment target missing for {record['review_id']}")
            elif sentiment_labels[aspect_idx] != NEG_INF_LABEL:
                raise RuntimeError(f"absent aspect sentiment mask invalid for {record['review_id']}")
        features.append(
            {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                "aspect_labels": torch.tensor(aspect_labels, dtype=torch.float32),
                "sentiment_labels": torch.tensor(sentiment_labels, dtype=torch.long),
            }
        )
    truncated_lengths = [len(feature["input_ids"]) for feature in features]
    stats = {
        "examples": len(features),
        "max_length": max_length,
        "truncated_examples": sum(1 for length in untruncated_lengths if length > max_length),
        "max_untruncated_tokens": max(untruncated_lengths) if untruncated_lengths else 0,
        "mean_tokens": (sum(truncated_lengths) / len(truncated_lengths)) if truncated_lengths else 0.0,
        "total_tokens": sum(truncated_lengths),
        "max_tokens": max(truncated_lengths) if truncated_lengths else 0,
        "min_tokens": min(truncated_lengths) if truncated_lengths else 0,
    }
    return features, stats


class AbsaLoss(nn.Module):
    def __init__(
        self,
        pos_weight: torch.Tensor,
        sentiment_class_weights: torch.Tensor,
        aspect_loss_weight: float,
        sentiment_loss_weight: float,
    ):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight)
        self.register_buffer("sentiment_class_weights", sentiment_class_weights)
        self.aspect_loss_weight = float(aspect_loss_weight)
        self.sentiment_loss_weight = float(sentiment_loss_weight)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        aspect_labels: torch.Tensor,
        sentiment_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        aspect_loss = F.binary_cross_entropy_with_logits(
            outputs["aspect_logits"],
            aspect_labels,
            pos_weight=self.pos_weight,
        )
        mask = sentiment_labels != NEG_INF_LABEL
        pair_count = int(mask.sum().item())
        sentiment_logits = outputs["sentiment_logits"]
        if pair_count > 0:
            sentiment_loss = F.cross_entropy(
                sentiment_logits[mask],
                sentiment_labels[mask],
                weight=self.sentiment_class_weights,
            )
        else:
            sentiment_loss = sentiment_logits.sum() * 0.0
        total_loss = (
            self.aspect_loss_weight * aspect_loss
            + self.sentiment_loss_weight * sentiment_loss
        )
        return total_loss, aspect_loss, sentiment_loss, pair_count


def compute_class_weights(train_records: list[dict[str, Any]], cfg: dict[str, Any], aspects: list[str], sentiments: list[str]) -> dict[str, Any]:
    num_aspects = len(aspects)
    num_sentiments = len(sentiments)
    aspect_pos = [0] * num_aspects
    sentiment_counts = [0] * num_sentiments
    for record in train_records:
        for aspect_idx in record["gold_aspects"]:
            aspect_pos[aspect_idx] += 1
            sentiment_counts[record["gold_sentiments"][aspect_idx]] += 1
    total_reviews = len(train_records)
    pos_weight_cap = float(cfg["training"]["aspect_pos_weight_cap"])
    pos_weights = []
    raw_pos_weights = []
    for count in aspect_pos:
        if count <= 0:
            raise RuntimeError("an aspect has zero positive examples in train")
        raw = (total_reviews - count) / count
        raw_pos_weights.append(raw)
        pos_weights.append(min(raw, pos_weight_cap))
    total_pairs = sum(sentiment_counts)
    if total_pairs != sum(aspect_pos):
        raise RuntimeError("sentiment pair count mismatch")
    sentiment_weight_cap = float(cfg["training"]["sentiment_class_weight_cap"])
    raw_sentiment_weights = []
    sentiment_weights = []
    for count in sentiment_counts:
        if count <= 0:
            raise RuntimeError("a sentiment has zero examples in train")
        raw = total_pairs / (num_sentiments * count)
        raw_sentiment_weights.append(raw)
        sentiment_weights.append(min(raw, sentiment_weight_cap))
    return {
        "aspect_positive_counts": {aspects[i]: aspect_pos[i] for i in range(num_aspects)},
        "pos_weight_raw": {aspects[i]: raw_pos_weights[i] for i in range(num_aspects)},
        "pos_weight_used": {aspects[i]: pos_weights[i] for i in range(num_aspects)},
        "pos_weight_cap": pos_weight_cap,
        "sentiment_counts": {sentiments[i]: sentiment_counts[i] for i in range(num_sentiments)},
        "sentiment_class_weight_raw": {
            sentiments[i]: raw_sentiment_weights[i] for i in range(num_sentiments)
        },
        "sentiment_class_weight_used": {
            sentiments[i]: sentiment_weights[i] for i in range(num_sentiments)
        },
        "sentiment_class_weight_cap": sentiment_weight_cap,
    }


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def prf_from_counts(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2.0 * precision * recall, precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


def multilabel_set_metrics(
    gold_sets: list[set[int]],
    pred_sets: list[set[int]],
    label_names: list[str],
) -> dict[str, Any]:
    num_labels = len(label_names)
    tp = [0] * num_labels
    fp = [0] * num_labels
    fn = [0] * num_labels
    gold_counts = [0] * num_labels
    pred_counts = [0] * num_labels
    exact = 0
    for gold_set, pred_set in zip(gold_sets, pred_sets):
        if gold_set == pred_set:
            exact += 1
        for idx in gold_set:
            gold_counts[idx] += 1
            if idx in pred_set:
                tp[idx] += 1
            else:
                fn[idx] += 1
        for idx in pred_set:
            pred_counts[idx] += 1
            if idx not in gold_set:
                fp[idx] += 1
    per_label: dict[str, Any] = {}
    for idx, name in enumerate(label_names):
        item = prf_from_counts(tp[idx], fp[idx], fn[idx])
        item["support"] = gold_counts[idx]
        item["predicted_count"] = pred_counts[idx]
        per_label[name] = item
    total_tp = sum(tp)
    total_fp = sum(fp)
    total_fn = sum(fn)
    micro = prf_from_counts(total_tp, total_fp, total_fn)
    supported = [idx for idx in range(num_labels) if gold_counts[idx] > 0]
    if supported:
        macro_precision = sum(per_label[label_names[idx]]["precision"] for idx in supported) / len(supported)
        macro_recall = sum(per_label[label_names[idx]]["recall"] for idx in supported) / len(supported)
        macro_f1 = sum(per_label[label_names[idx]]["f1"] for idx in supported) / len(supported)
    else:
        macro_precision = macro_recall = macro_f1 = 0.0
    macro_all_precision = sum(item["precision"] for item in per_label.values()) / num_labels
    macro_all_recall = sum(item["recall"] for item in per_label.values()) / num_labels
    macro_all_f1 = sum(item["f1"] for item in per_label.values()) / num_labels
    return {
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "micro_f1": micro["f1"],
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "macro_precision_all_labels": macro_all_precision,
        "macro_recall_all_labels": macro_all_recall,
        "macro_f1_all_labels": macro_all_f1,
        "macro_label_scope": "labels with gold support > 0",
        "num_labels": num_labels,
        "num_supported_labels": len(supported),
        "total_gold_positives": total_tp + total_fn,
        "total_predicted_positives": total_tp + total_fp,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "exact_set_match_count": exact,
        "exact_set_match_rate": safe_div(exact, len(gold_sets)),
        "per_label": per_label,
    }


def compute_aspect_metrics(
    records: list[dict[str, Any]],
    thresholds: list[float],
    aspects: list[str],
) -> dict[str, Any]:
    num_aspects = len(aspects)
    tp = [0] * num_aspects
    fp = [0] * num_aspects
    fn = [0] * num_aspects
    tn = [0] * num_aspects
    gold_counts = [0] * num_aspects
    pred_counts = [0] * num_aspects
    exact = 0
    gold_no_aspect = 0
    pred_no_aspect = 0
    total_pred_aspects = 0
    for record in records:
        gold_set = set(record["gold_aspects"])
        pred_set = {
            idx
            for idx, prob in enumerate(record["aspect_probs"])
            if float(prob) >= float(thresholds[idx])
        }
        if gold_set == pred_set:
            exact += 1
        if not gold_set:
            gold_no_aspect += 1
        if not pred_set:
            pred_no_aspect += 1
        total_pred_aspects += len(pred_set)
        for idx in range(num_aspects):
            gold = idx in gold_set
            pred = idx in pred_set
            if gold:
                gold_counts[idx] += 1
            if pred:
                pred_counts[idx] += 1
            if gold and pred:
                tp[idx] += 1
            elif pred and not gold:
                fp[idx] += 1
            elif gold and not pred:
                fn[idx] += 1
            else:
                tn[idx] += 1
    per_aspect: dict[str, Any] = {}
    for idx, aspect in enumerate(aspects):
        item = prf_from_counts(tp[idx], fp[idx], fn[idx])
        item["tn"] = tn[idx]
        item["support"] = gold_counts[idx]
        item["predicted_count"] = pred_counts[idx]
        per_aspect[aspect] = item
    total_tp = sum(tp)
    total_fp = sum(fp)
    total_fn = sum(fn)
    micro = prf_from_counts(total_tp, total_fp, total_fn)
    supported = [idx for idx in range(num_aspects) if gold_counts[idx] > 0]
    if supported:
        macro_precision = sum(per_aspect[aspects[idx]]["precision"] for idx in supported) / len(supported)
        macro_recall = sum(per_aspect[aspects[idx]]["recall"] for idx in supported) / len(supported)
        macro_f1 = sum(per_aspect[aspects[idx]]["f1"] for idx in supported) / len(supported)
    else:
        macro_precision = macro_recall = macro_f1 = 0.0
    macro_all_precision = sum(item["precision"] for item in per_aspect.values()) / num_aspects
    macro_all_recall = sum(item["recall"] for item in per_aspect.values()) / num_aspects
    macro_all_f1 = sum(item["f1"] for item in per_aspect.values()) / num_aspects
    return {
        "review_count": len(records),
        "aspect_rows": sum(gold_counts),
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "micro_f1": micro["f1"],
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "macro_precision_all_labels": macro_all_precision,
        "macro_recall_all_labels": macro_all_recall,
        "macro_f1_all_labels": macro_all_f1,
        "macro_label_scope": "aspects with gold support > 0",
        "num_supported_aspects": len(supported),
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "total_tn": sum(tn),
        "exact_presence_match_count": exact,
        "exact_presence_match_rate": safe_div(exact, len(records)),
        "gold_no_aspect_reviews": gold_no_aspect,
        "gold_no_aspect_fraction": safe_div(gold_no_aspect, len(records)),
        "predicted_no_aspect_reviews": pred_no_aspect,
        "predicted_no_aspect_fraction": safe_div(pred_no_aspect, len(records)),
        "mean_predicted_aspects_per_review": safe_div(total_pred_aspects, len(records)),
        "thresholds": [float(value) for value in thresholds],
        "per_aspect": per_aspect,
    }


def gold_conditioned_sentiment_metrics(
    records: list[dict[str, Any]],
    aspects: list[str],
    sentiments: list[str],
) -> dict[str, Any]:
    num_aspects = len(aspects)
    num_sentiments = len(sentiments)
    confusion = [[0] * num_sentiments for _ in range(num_sentiments)]
    per_aspect_confusion = {
        aspect: [[0] * num_sentiments for _ in range(num_sentiments)] for aspect in aspects
    }
    gold_pair_sets: list[set[int]] = []
    pred_pair_sets: list[set[int]] = []
    for record in records:
        gold_pairs: set[int] = set()
        pred_pairs: set[int] = set()
        for aspect_idx in record["gold_aspects"]:
            gold_sent = int(record["gold_sentiments"][aspect_idx])
            probs = record["sentiment_probs"][aspect_idx]
            pred_sent = max(range(num_sentiments), key=lambda idx: float(probs[idx]))
            confusion[gold_sent][pred_sent] += 1
            per_aspect_confusion[aspects[aspect_idx]][gold_sent][pred_sent] += 1
            gold_pairs.add(aspect_idx * num_sentiments + gold_sent)
            pred_pairs.add(aspect_idx * num_sentiments + pred_sent)
        gold_pair_sets.append(gold_pairs)
        pred_pair_sets.append(pred_pairs)
    pair_labels = [
        f"{aspect}|{sentiment}" for aspect in aspects for sentiment in sentiments
    ]
    pair_metrics = multilabel_set_metrics(gold_pair_sets, pred_pair_sets, pair_labels)
    total = sum(sum(row) for row in confusion)
    correct = sum(confusion[idx][idx] for idx in range(num_sentiments))
    per_sentiment: dict[str, Any] = {}
    supported_sentiments: list[int] = []
    for sentiment_idx, sentiment in enumerate(sentiments):
        support = sum(confusion[sentiment_idx])
        predicted = sum(confusion[row_idx][sentiment_idx] for row_idx in range(num_sentiments))
        tp = confusion[sentiment_idx][sentiment_idx]
        fp = predicted - tp
        fn = support - tp
        item = prf_from_counts(tp, fp, fn)
        item["support"] = support
        item["predicted_count"] = predicted
        per_sentiment[sentiment] = item
        if support > 0:
            supported_sentiments.append(sentiment_idx)
    macro_f1 = (
        sum(per_sentiment[sentiments[idx]]["f1"] for idx in supported_sentiments)
        / len(supported_sentiments)
        if supported_sentiments
        else 0.0
    )
    macro_all_f1 = sum(item["f1"] for item in per_sentiment.values()) / num_sentiments
    per_aspect: dict[str, Any] = {}
    for aspect_idx, aspect in enumerate(aspects):
        mat = per_aspect_confusion[aspect]
        support = sum(sum(row) for row in mat)
        correct_aspect = sum(mat[idx][idx] for idx in range(num_sentiments))
        aspect_supported = [
            idx for idx in range(num_sentiments) if sum(mat[idx]) > 0
        ]
        class_items = {}
        for sentiment_idx, sentiment in enumerate(sentiments):
            row_total = sum(mat[sentiment_idx])
            col_total = sum(mat[row_idx][sentiment_idx] for row_idx in range(num_sentiments))
            tp = mat[sentiment_idx][sentiment_idx]
            item = prf_from_counts(tp, col_total - tp, row_total - tp)
            item["support"] = row_total
            item["predicted_count"] = col_total
            class_items[sentiment] = item
        aspect_macro = (
            sum(class_items[sentiments[idx]]["f1"] for idx in aspect_supported)
            / len(aspect_supported)
            if aspect_supported
            else 0.0
        )
        per_aspect[aspect] = {
            "support": support,
            "correct": correct_aspect,
            "accuracy": safe_div(correct_aspect, support),
            "micro_f1": safe_div(correct_aspect, support),
            "macro_f1_supported_sentiments": aspect_macro,
            "confusion_matrix": mat,
            "per_sentiment": class_items,
        }
    return {
        "condition": "gold aspects",
        "support": total,
        "confusion_matrix_labels": sentiments,
        "confusion_matrix": confusion,
        "accuracy": safe_div(correct, total),
        "micro_f1": safe_div(correct, total),
        "macro_f1": macro_f1,
        "macro_f1_all_classes": macro_all_f1,
        "macro_label_scope": "sentiment classes with gold support > 0",
        "per_sentiment": per_sentiment,
        "per_aspect": per_aspect,
        "pair_set": pair_metrics,
    }


def end_to_end_sentiment_metrics(
    records: list[dict[str, Any]],
    thresholds: list[float],
    aspects: list[str],
    sentiments: list[str],
) -> dict[str, Any]:
    num_sentiments = len(sentiments)
    gold_pair_sets: list[set[int]] = []
    pred_pair_sets: list[set[int]] = []
    pred_aspect_sets: list[set[int]] = []
    gold_aspect_sets: list[set[int]] = []
    for record in records:
        gold_aspects = set(record["gold_aspects"])
        pred_aspects = {
            idx
            for idx, prob in enumerate(record["aspect_probs"])
            if float(prob) >= float(thresholds[idx])
        }
        gold_pairs = {
            idx * num_sentiments + int(record["gold_sentiments"][idx])
            for idx in gold_aspects
        }
        pred_pairs = {
            idx * num_sentiments
            + max(
                range(num_sentiments),
                key=lambda sentiment_idx: float(record["sentiment_probs"][idx][sentiment_idx]),
            )
            for idx in pred_aspects
        }
        gold_aspect_sets.append(gold_aspects)
        pred_aspect_sets.append(pred_aspects)
        gold_pair_sets.append(gold_pairs)
        pred_pair_sets.append(pred_pairs)
    pair_labels = [
        f"{aspect}|{sentiment}" for aspect in aspects for sentiment in sentiments
    ]
    pair_metrics = multilabel_set_metrics(gold_pair_sets, pred_pair_sets, pair_labels)
    return {
        "condition": "predicted aspects at thresholds",
        "pair_set": pair_metrics,
        "gold_pair_support": pair_metrics["total_gold_positives"],
        "predicted_pair_count": pair_metrics["total_predicted_positives"],
        "exact_pair_set_match_count": pair_metrics["exact_set_match_count"],
        "exact_pair_set_match_rate": pair_metrics["exact_set_match_rate"],
    }


def compute_metrics(
    records: list[dict[str, Any]],
    thresholds: list[float],
    aspects: list[str],
    sentiments: list[str],
    include_per_language: bool = True,
) -> dict[str, Any]:
    result = {
        "review_count": len(records),
        "aspect": compute_aspect_metrics(records, thresholds, aspects),
        "sentiment": {
            "gold_aspect_conditioned": gold_conditioned_sentiment_metrics(
                records, aspects, sentiments
            ),
            "end_to_end": end_to_end_sentiment_metrics(
                records, thresholds, aspects, sentiments
            ),
        },
    }
    if include_per_language:
        per_language = {}
        for language in sorted({record["language"] for record in records}):
            subset = [record for record in records if record["language"] == language]
            per_language[language] = compute_metrics(
                subset, thresholds, aspects, sentiments, include_per_language=False
            )
        result["per_language"] = per_language
    return result


def tune_thresholds(
    records: list[dict[str, Any]],
    aspects: list[str],
    default_threshold: float,
    grid_min: float,
    grid_max: float,
    grid_step: float,
) -> list[float]:
    grid_values = []
    value = grid_min
    while value <= grid_max + 1e-9:
        grid_values.append(round(float(value), 6))
        value += grid_step
    if not any(abs(value - default_threshold) < 1e-9 for value in grid_values):
        grid_values.append(float(default_threshold))
    grid_values = sorted(set(grid_values))
    thresholds: list[float] = []
    for aspect_idx in range(len(aspects)):
        best_threshold = float(default_threshold)
        best_f1 = -1.0
        for threshold in grid_values:
            tp = fp = fn = 0
            for record in records:
                gold = aspect_idx in record["gold_aspects"]
                pred = float(record["aspect_probs"][aspect_idx]) >= threshold
                if gold and pred:
                    tp += 1
                elif pred and not gold:
                    fp += 1
                elif gold and not pred:
                    fn += 1
            precision = safe_div(tp, tp + fp)
            recall = safe_div(tp, tp + fn)
            f1 = safe_div(2.0 * precision * recall, precision + recall)
            better = f1 > best_f1 + 1e-12
            if abs(f1 - best_f1) <= 1e-12:
                better = (
                    abs(threshold - default_threshold) < abs(best_threshold - default_threshold)
                    or (
                        abs(threshold - default_threshold) == abs(best_threshold - default_threshold)
                        and threshold < best_threshold
                    )
                )
            if better:
                best_f1 = f1
                best_threshold = float(threshold)
        thresholds.append(best_threshold)
    return thresholds


def attach_probabilities(
    records: list[dict[str, Any]],
    probabilities: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(records) != len(probabilities):
        raise RuntimeError("probability count does not match validation record count")
    output = []
    for record, prob in zip(records, probabilities):
        if prob["review_id"] != record["review_id"]:
            raise RuntimeError("validation probability order mismatch")
        item = dict(record)
        item["aspect_probs"] = prob["aspect_probs"]
        item["sentiment_probs"] = prob["sentiment_probs"]
        output.append(item)
    return output


def evaluate_model(
    model: AbsaModel,
    loader: DataLoader,
    loss_fn: AbsaLoss,
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    was_training = model.training
    model.eval()
    total_loss_sum = 0.0
    aspect_loss_sum = 0.0
    sentiment_loss_sum = 0.0
    sentiment_pairs = 0
    examples = 0
    probabilities: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for batch in loader:
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                total_loss, aspect_loss, sentiment_loss, pair_count = loss_fn(
                    outputs,
                    batch["aspect_labels"],
                    batch["sentiment_labels"],
                )
                batch_size = int(batch["input_ids"].shape[0])
                total_value = float(total_loss.item())
                aspect_value = float(aspect_loss.item())
                sentiment_value = float(sentiment_loss.item())
                if not (
                    math.isfinite(total_value)
                    and math.isfinite(aspect_value)
                    and math.isfinite(sentiment_value)
                ):
                    raise RuntimeError("non-finite evaluation loss")
                total_loss_sum += total_value * batch_size
                aspect_loss_sum += aspect_value * batch_size
                if pair_count > 0:
                    sentiment_loss_sum += sentiment_value * pair_count
                    sentiment_pairs += pair_count
                examples += batch_size
                aspect_probs = (
                    torch.sigmoid(outputs["aspect_logits"]).cpu().tolist()
                )
                sentiment_probs = (
                    torch.softmax(outputs["sentiment_logits"], dim=-1).cpu().tolist()
                )
                for index in range(batch_size):
                    probabilities.append(
                        {
                            "review_id": records[len(probabilities)]["review_id"],
                            "aspect_probs": [float(value) for value in aspect_probs[index]],
                            "sentiment_probs": [
                                [float(value) for value in row]
                                for row in sentiment_probs[index]
                            ],
                        }
                    )
    finally:
        model.train(was_training)
    if examples != len(records):
        raise RuntimeError("evaluation example count mismatch")
    if sentiment_pairs == 0:
        raise RuntimeError("no gold aspect-sentiment pairs in evaluation")
    return (
        {
            "total_loss": total_loss_sum / examples,
            "aspect_loss": aspect_loss_sum / examples,
            "sentiment_loss": sentiment_loss_sum / sentiment_pairs,
            "examples": examples,
            "sentiment_pairs": sentiment_pairs,
        },
        probabilities,
    )


def save_model_state(model: AbsaModel, path: Path) -> None:
    state = {
        key: value.detach().cpu().contiguous()
        for key, value in model.state_dict().items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(path))


def load_model_state(model: AbsaModel, path: Path) -> None:
    state = load_file(str(path), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"state dict key mismatch: missing={missing} unexpected={unexpected}")
    del state


def make_prediction_rows(
    records: list[dict[str, Any]],
    aspects: list[str],
    sentiments: list[str],
    default_thresholds: list[float],
    tuned_thresholds: list[float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        gold_aspect_names = [aspects[idx] for idx in record["gold_aspects"]]
        gold_sentiment_names = {
            aspects[idx]: sentiments[record["gold_sentiments"][idx]]
            for idx in record["gold_aspects"]
        }
        pred_rows = {}
        for mode, thresholds in (
            ("default_0_5", default_thresholds),
            ("tuned", tuned_thresholds),
        ):
            pred_aspect_indices = [
                idx
                for idx, prob in enumerate(record["aspect_probs"])
                if float(prob) >= float(thresholds[idx])
            ]
            pred_sentiment_names = {
                aspects[idx]: sentiments[
                    max(
                        range(len(sentiments)),
                        key=lambda sentiment_idx: float(
                            record["sentiment_probs"][idx][sentiment_idx]
                        ),
                    )
                ]
                for idx in pred_aspect_indices
            }
            pred_rows[mode] = {
                "asp": [aspects[idx] for idx in pred_aspect_indices],
                "sent": pred_sentiment_names,
            }
        rows.append(
            {
                "review_id": record["review_id"],
                "application": record["application"],
                "language": record["language"],
                "gold_aspects": gold_aspect_names,
                "gold_sentiments": gold_sentiment_names,
                "pred_aspects_default_0_5": pred_rows["default_0_5"]["asp"],
                "pred_sentiments_default_0_5": pred_rows["default_0_5"]["sent"],
                "pred_aspects_tuned": pred_rows["tuned"]["asp"],
                "pred_sentiments_tuned": pred_rows["tuned"]["sent"],
                "aspect_probs": [float(value) for value in record["aspect_probs"]],
                "sentiment_probs": [
                    [float(value) for value in row] for row in record["sentiment_probs"]
                ],
            }
        )
    return rows


def build_error_rows(
    records: list[dict[str, Any]],
    thresholds: list[float],
    aspects: list[str],
    sentiments: list[str],
) -> list[dict[str, Any]]:
    error_rows: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda item: item["review_id"]):
        gold_set = set(record["gold_aspects"])
        pred_set = {
            idx
            for idx, prob in enumerate(record["aspect_probs"])
            if float(prob) >= float(thresholds[idx])
        }
        gold_aspect_names = [aspects[idx] for idx in record["gold_aspects"]]
        gold_sentiment_names = {
            aspects[idx]: sentiments[record["gold_sentiments"][idx]]
            for idx in record["gold_aspects"]
        }
        pred_aspect_names = [aspects[idx] for idx in range(len(aspects)) if idx in pred_set]
        pred_sentiment_names = {
            aspects[idx]: sentiments[
                max(
                    range(len(sentiments)),
                    key=lambda sentiment_idx: float(
                        record["sentiment_probs"][idx][sentiment_idx]
                    ),
                )
            ]
            for idx in range(len(aspects))
            if idx in pred_set
        }
        base_row = {
            "review_id": record["review_id"],
            "application": record["application"],
            "language": record["language"],
            "text": record["text"],
            "gold_aspects": gold_aspect_names,
            "gold_sentiments": gold_sentiment_names,
            "pred_aspects": pred_aspect_names,
            "pred_sentiments": pred_sentiment_names,
        }
        for aspect_idx, aspect in enumerate(aspects):
            gold = aspect_idx in gold_set
            pred = aspect_idx in pred_set
            if gold and not pred:
                row = dict(base_row)
                row["error_type"] = "false_negative_aspect"
                row["detail"] = {
                    "aspect": aspect,
                    "gold_sentiment": gold_sentiment_names[aspect],
                    "pred_aspect_prob": float(record["aspect_probs"][aspect_idx]),
                    "threshold": float(thresholds[aspect_idx]),
                }
                error_rows.append(row)
            elif pred and not gold:
                row = dict(base_row)
                row["error_type"] = "false_positive_aspect"
                row["detail"] = {
                    "aspect": aspect,
                    "pred_aspect_prob": float(record["aspect_probs"][aspect_idx]),
                    "threshold": float(thresholds[aspect_idx]),
                }
                error_rows.append(row)
            elif gold and pred:
                gold_sent = record["gold_sentiments"][aspect_idx]
                pred_sent = max(
                    range(len(sentiments)),
                    key=lambda sentiment_idx: float(
                        record["sentiment_probs"][aspect_idx][sentiment_idx]
                    ),
                )
                if gold_sent != pred_sent:
                    row = dict(base_row)
                    row["error_type"] = "sentiment_error"
                    row["detail"] = {
                        "aspect": aspect,
                        "gold_sentiment": sentiments[gold_sent],
                        "pred_sentiment": sentiments[pred_sent],
                        "pred_sentiment_confidence": float(
                            record["sentiment_probs"][aspect_idx][pred_sent]
                        ),
                        "pred_aspect_prob": float(record["aspect_probs"][aspect_idx]),
                    }
                    error_rows.append(row)
    return error_rows


def select_balanced_examples(
    rows: list[dict[str, Any]],
    max_examples: int,
    languages: list[str],
) -> list[dict[str, Any]]:
    grouped = {
        language: [row for row in rows if row["language"] == language]
        for language in languages
    }
    selected: list[dict[str, Any]] = []
    positions = {language: 0 for language in languages}
    while len(selected) < max_examples:
        added = False
        for language in languages:
            if len(selected) >= max_examples:
                break
            position = positions[language]
            if position < len(grouped[language]):
                selected.append(grouped[language][position])
                positions[language] += 1
                added = True
        if not added:
            break
    return selected


def summarize_errors(
    error_rows: list[dict[str, Any]],
    max_examples: int,
    languages: list[str],
) -> dict[str, Any]:
    error_types = [
        "false_negative_aspect",
        "false_positive_aspect",
        "sentiment_error",
    ]
    by_type = Counter(row["error_type"] for row in error_rows)
    by_language = Counter(row["language"] for row in error_rows)
    by_type_language = Counter(
        f"{row['error_type']}:{row['language']}" for row in error_rows
    )
    examples: list[dict[str, Any]] = []
    for error_type in error_types:
        subset = [row for row in error_rows if row["error_type"] == error_type]
        examples.extend(select_balanced_examples(subset, max_examples, languages))
    return {
        "total_error_rows": len(error_rows),
        "counts_by_type": {error_type: by_type.get(error_type, 0) for error_type in error_types},
        "counts_by_language": {
            language: by_language.get(language, 0) for language in languages
        },
        "counts_by_type_language": {
            f"{error_type}:{language}": by_type_language.get(
                f"{error_type}:{language}", 0
            )
            for error_type in error_types
            for language in languages
        },
        "examples_per_type_max": max_examples,
        "examples": examples,
    }


def build_baselines(
    validation_records: list[dict[str, Any]],
    aspects: list[str],
    sentiments: list[str],
    train_records: list[dict[str, Any]],
    default_thresholds: list[float],
) -> dict[str, Any]:
    zero_records = []
    for record in validation_records:
        item = dict(record)
        item["aspect_probs"] = [0.0] * len(aspects)
        zero_records.append(item)
    all_no_aspect = compute_aspect_metrics(zero_records, default_thresholds, aspects)
    no_aspect_sentiment = end_to_end_sentiment_metrics(
        zero_records, default_thresholds, aspects, sentiments
    )
    train_sentiment_counts = Counter()
    for record in train_records:
        for sentiment_idx in record["gold_sentiments"].values():
            train_sentiment_counts[sentiments[sentiment_idx]] += 1
    majority_sentiment = max(
        sentiments,
        key=lambda sentiment: (train_sentiment_counts[sentiment], -sentiments.index(sentiment)),
    )
    majority_idx = sentiments.index(majority_sentiment)
    majority_records = []
    for record in validation_records:
        item = dict(record)
        item["aspect_probs"] = [
            1.0 if idx in record["gold_aspects"] else 0.0
            for idx in range(len(aspects))
        ]
        item["sentiment_probs"] = [
            [1.0 if idx == majority_idx else 0.0 for idx in range(len(sentiments))]
            for _ in range(len(aspects))
        ]
        majority_records.append(item)
    majority_gold = gold_conditioned_sentiment_metrics(
        majority_records, aspects, sentiments
    )
    return {
        "all_no_aspect": {
            "description": "Predict no aspects for every validation review",
            "aspect_micro_precision": all_no_aspect["micro_precision"],
            "aspect_micro_recall": all_no_aspect["micro_recall"],
            "aspect_micro_f1": all_no_aspect["micro_f1"],
            "aspect_macro_precision": all_no_aspect["macro_precision"],
            "aspect_macro_recall": all_no_aspect["macro_recall"],
            "aspect_macro_f1": all_no_aspect["macro_f1"],
            "predicted_no_aspect_fraction": all_no_aspect["predicted_no_aspect_fraction"],
            "end_to_end_pair_micro_f1": no_aspect_sentiment["pair_set"]["micro_f1"],
            "end_to_end_pair_macro_f1": no_aspect_sentiment["pair_set"]["macro_f1"],
        },
        "majority_sentiment": {
            "description": "Predict the most frequent train sentiment for every gold (oracle) aspect; aspect detection is not evaluated here",
            "majority_sentiment": majority_sentiment,
            "train_sentiment_counts": {
                sentiment: train_sentiment_counts.get(sentiment, 0)
                for sentiment in sentiments
            },
            "condition": "oracle gold aspects",
            "sentiment_accuracy": majority_gold["accuracy"],
            "sentiment_micro_f1": majority_gold["micro_f1"],
            "sentiment_macro_f1": majority_gold["macro_f1"],
            "confusion_matrix": {
                "labels": sentiments,
                "matrix": majority_gold["confusion_matrix"],
            },
            "pair_set": majority_gold["pair_set"],
        },
    }


def run_smoke_outputs(
    model: AbsaModel,
    tokenizer,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    smoke_cfg = cfg["smoke_test"]
    texts = list(smoke_cfg["texts"])
    max_length = int(smoke_cfg["max_length"])
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            outputs = model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
            )
            aspect_logits = outputs["aspect_logits"].cpu()
            sentiment_logits = outputs["sentiment_logits"].cpu()
    finally:
        model.train(was_training)
    all_finite = bool(
        torch.isfinite(aspect_logits).all().item()
        and torch.isfinite(sentiment_logits).all().item()
    )
    if not all_finite:
        raise RuntimeError("smoke logits are not finite")
    if aspect_logits.shape != (len(texts), len(cfg["labels"]["aspects"])):
        raise RuntimeError(f"unexpected smoke aspect shape: {tuple(aspect_logits.shape)}")
    if sentiment_logits.shape != (
        len(texts),
        len(cfg["labels"]["aspects"]),
        len(cfg["labels"]["sentiments"]),
    ):
        raise RuntimeError(
            f"unexpected smoke sentiment shape: {tuple(sentiment_logits.shape)}"
        )
    return {
        "max_length": max_length,
        "texts": texts,
        "input_shape": list(encoded["input_ids"].shape),
        "aspect_shape": list(aspect_logits.shape),
        "sentiment_shape": list(sentiment_logits.shape),
        "all_finite": all_finite,
        "tokenizer_vocab_size": len(tokenizer),
        "config_vocab_size": int(model.encoder.config.vocab_size),
        "aspect_logits": to_builtin(aspect_logits),
        "sentiment_logits": to_builtin(sentiment_logits),
    }


def smoke_check_checkpoint(
    cfg: dict[str, Any],
    checkpoint_dir: Path,
    reference_smoke: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model = build_absa_model(cfg)
    load_model_state(model, checkpoint_dir / "model.safetensors")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir), local_files_only=True)
    smoke = run_smoke_outputs(model, tokenizer, cfg)
    reload_aspects = torch.tensor(smoke["aspect_logits"], dtype=torch.float32)
    reload_sentiments = torch.tensor(smoke["sentiment_logits"], dtype=torch.float32)
    if reference_smoke is not None:
        reference_aspects = torch.tensor(reference_smoke["aspect_logits"], dtype=torch.float32)
        reference_sentiments = torch.tensor(
            reference_smoke["sentiment_logits"], dtype=torch.float32
        )
        diff = float(
            max(
                (reload_aspects - reference_aspects).abs().max().item(),
                (reload_sentiments - reference_sentiments).abs().max().item(),
            )
        )
    else:
        diff = None
    smoke["max_abs_diff_vs_in_memory"] = diff
    del model, tokenizer, reload_aspects, reload_sentiments
    gc.collect()
    return smoke


def inspect_tensorboard(tensorboard_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    event_files = sorted(tensorboard_dir.rglob("events.out.tfevents.*"))
    if not event_files:
        raise RuntimeError(f"no TensorBoard event files found under {tensorboard_dir}")
    accumulator = EventAccumulator(str(tensorboard_dir))
    accumulator.Reload()
    scalar_tags = sorted(accumulator.Tags().get("scalars", []))
    scalar_counts: dict[str, int] = {}
    scalar_steps: dict[str, list[int]] = {}
    for tag in scalar_tags:
        events = accumulator.Scalars(tag)
        scalar_counts[tag] = len(events)
        scalar_steps[tag] = [int(event.step) for event in events]
    required_tags = [
        "train/loss",
        "eval/loss",
        "eval/aspect_macro_f1",
        "eval/sentiment_gold_macro_f1",
        "eval/selection_score",
    ]
    info = {
        "directory": rel_path(tensorboard_dir),
        "event_files": [file_record(path) for path in event_files],
        "scalar_tags": scalar_tags,
        "scalar_counts": scalar_counts,
        "scalar_steps": scalar_steps,
        "required_tags": required_tags,
        "all_required_tags_present": all(
            scalar_counts.get(tag, 0) > 0 for tag in required_tags
        ),
        "has_train_loss": scalar_counts.get("train/loss", 0) > 0,
        "has_eval_loss": scalar_counts.get("eval/loss", 0) > 0,
    }
    if not info["all_required_tags_present"]:
        raise RuntimeError(f"missing required TensorBoard tags: {info['scalar_tags']}")
    return info


def train_absa_model(
    cfg: dict[str, Any],
    data: dict[str, Any],
    tokenizer,
    train_features: list[dict[str, torch.Tensor]],
    validation_features: list[dict[str, torch.Tensor]],
    runs_dir: Path,
    tensorboard_dir: Path,
) -> dict[str, Any]:
    aspects, sentiments = label_maps(cfg)
    if cfg["model"]["device"] != "cpu":
        raise RuntimeError("this task intentionally uses CPU training")
    training_cfg = cfg["training"]
    evaluation_cfg = cfg["evaluation"]
    seed = int(training_cfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)

    train_records = data["records"][cfg["data"]["train_split"]]
    validation_records = data["records"][cfg["data"]["validation_split"]]
    weights = compute_class_weights(train_records, cfg, aspects, sentiments)
    loss_fn = AbsaLoss(
        pos_weight=torch.tensor(
            [weights["pos_weight_used"][aspect] for aspect in aspects],
            dtype=torch.float32,
        ),
        sentiment_class_weights=torch.tensor(
            [weights["sentiment_class_weight_used"][sentiment] for sentiment in sentiments],
            dtype=torch.float32,
        ),
        aspect_loss_weight=float(training_cfg["aspect_loss_weight"]),
        sentiment_loss_weight=float(training_cfg["sentiment_loss_weight"]),
    )

    model = build_absa_model(cfg)
    encoder_params = list(model.encoder.parameters())
    head_params = list(model.aspect_head.parameters()) + list(model.sentiment_head.parameters())
    if len(head_params) != 4:
        raise RuntimeError(f"unexpected head parameter count: {len(head_params)}")
    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_params,
                "lr": float(training_cfg["encoder_learning_rate"]),
            },
            {
                "params": head_params,
                "lr": float(training_cfg["head_learning_rate"]),
            },
        ],
        weight_decay=float(training_cfg["weight_decay"]),
    )

    batch_size = int(training_cfg["per_device_train_batch_size"])
    grad_accum = int(training_cfg["gradient_accumulation_steps"])
    eval_batch_size = int(evaluation_cfg["eval_batch_size"])
    collator = AbsaCollator(pad_token_id=int(tokenizer.pad_token_id))
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        AbsaDataset(train_features),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=int(training_cfg["dataloader_num_workers"]),
        generator=generator,
    )
    validation_loader = DataLoader(
        AbsaDataset(validation_features),
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    max_epochs = int(training_cfg["max_epochs"])
    total_steps = max_epochs * steps_per_epoch
    warmup_ratio = float(training_cfg["warmup_ratio"])
    warmup_steps = int(round(total_steps * warmup_ratio))
    if training_cfg["lr_scheduler_type"] != "linear":
        raise RuntimeError("only linear warmup/decay scheduler is implemented")

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        if current_step >= total_steps:
            return 0.0
        return max(
            0.0,
            float(total_steps - current_step)
            / float(max(1, total_steps - warmup_steps)),
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    selection_threshold = float(training_cfg["selection_threshold"])
    default_threshold = float(evaluation_cfg["default_threshold"])
    if abs(selection_threshold - default_threshold) > 1e-12:
        raise RuntimeError("selection_threshold must match evaluation default_threshold")
    default_thresholds = [default_threshold] * len(aspects)
    patience = int(training_cfg["early_stopping_patience"])
    min_delta = float(training_cfg["early_stopping_min_delta"])
    log_every_steps = int(training_cfg["log_every_steps"])
    max_grad_norm = float(training_cfg["max_grad_norm"])
    best_state_path = runs_dir / "best_model.safetensors"

    writer = SummaryWriter(log_dir=str(tensorboard_dir))
    history: list[dict[str, Any]] = []
    epoch_metrics_list: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    best_step = 0
    bad_epochs = 0
    global_step = 0
    stopped_early = False
    last_lrs = {
        "encoder": float(training_cfg["encoder_learning_rate"]),
        "head": float(training_cfg["head_learning_rate"]),
    }
    try:
        for epoch in range(1, max_epochs + 1):
            epoch_start = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            train_loss_sum = 0.0
            train_aspect_loss_sum = 0.0
            train_sentiment_loss_sum = 0.0
            train_sentiment_pairs = 0
            train_examples = 0
            accum_count = 0
            epoch_steps = 0
            for batch_index, batch in enumerate(train_loader):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                total_loss, aspect_loss, sentiment_loss, pair_count = loss_fn(
                    outputs,
                    batch["aspect_labels"],
                    batch["sentiment_labels"],
                )
                if not torch.isfinite(total_loss):
                    raise RuntimeError(f"non-finite training loss at epoch {epoch}")
                (total_loss / float(grad_accum)).backward()
                batch_size_actual = int(batch["input_ids"].shape[0])
                train_loss_sum += float(total_loss.detach().cpu().item()) * batch_size_actual
                train_aspect_loss_sum += (
                    float(aspect_loss.detach().cpu().item()) * batch_size_actual
                )
                if pair_count > 0:
                    train_sentiment_loss_sum += (
                        float(sentiment_loss.detach().cpu().item()) * pair_count
                    )
                    train_sentiment_pairs += pair_count
                train_examples += batch_size_actual
                accum_count += 1
                is_last_batch = batch_index == len(train_loader) - 1
                if accum_count == grad_accum or is_last_batch:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    global_step += 1
                    epoch_steps += 1
                    lrs = scheduler.get_last_lr()
                    last_lrs = {"encoder": float(lrs[0]), "head": float(lrs[1])}
                    if (
                        global_step % log_every_steps == 0
                        or global_step == 1
                        or global_step == total_steps
                    ):
                        writer.add_scalar(
                            "train/loss", float(total_loss.detach().cpu().item()), global_step
                        )
                        writer.add_scalar(
                            "train/aspect_loss",
                            float(aspect_loss.detach().cpu().item()),
                            global_step,
                        )
                        writer.add_scalar(
                            "train/sentiment_loss",
                            float(sentiment_loss.detach().cpu().item()),
                            global_step,
                        )
                        writer.add_scalar(
                            "train/learning_rate_encoder", last_lrs["encoder"], global_step
                        )
                        writer.add_scalar(
                            "train/learning_rate_head", last_lrs["head"], global_step
                        )
                    optimizer.zero_grad(set_to_none=True)
                    accum_count = 0
            if accum_count != 0:
                raise RuntimeError("unexpected unfinished gradient accumulation")
            epoch_train_runtime = time.perf_counter() - epoch_start
            train_metrics = {
                "examples": train_examples,
                "loss": safe_div(train_loss_sum, train_examples),
                "aspect_loss": safe_div(train_aspect_loss_sum, train_examples),
                "sentiment_loss": safe_div(
                    train_sentiment_loss_sum, train_sentiment_pairs
                ),
            }
            eval_start = time.perf_counter()
            val_loss_info, val_probs = evaluate_model(
                model, validation_loader, loss_fn, validation_records
            )
            epoch_eval_runtime = time.perf_counter() - eval_start
            validation_with_probs = attach_probabilities(
                validation_records, val_probs
            )
            metrics_default = compute_metrics(
                validation_with_probs,
                default_thresholds,
                aspects,
                sentiments,
                include_per_language=False,
            )
            aspect_macro_f1 = metrics_default["aspect"]["macro_f1"]
            sentiment_gold_macro_f1 = metrics_default["sentiment"][
                "gold_aspect_conditioned"
            ]["macro_f1"]
            selection_score = 0.5 * aspect_macro_f1 + 0.5 * sentiment_gold_macro_f1
            improved = selection_score > best_score + min_delta or (
                abs(selection_score - best_score) <= min_delta
                and val_loss_info["total_loss"] < best_val_loss - 1e-9
            )
            if improved:
                best_score = selection_score
                best_val_loss = val_loss_info["total_loss"]
                best_epoch = epoch
                best_step = global_step
                bad_epochs = 0
                save_model_state(model, best_state_path)
            else:
                bad_epochs += 1
            summary = {
                "epoch": epoch,
                "global_step": global_step,
                "steps_per_epoch": steps_per_epoch,
                "epoch_train_seconds": epoch_train_runtime,
                "epoch_eval_seconds": epoch_eval_runtime,
                "train_loss": train_metrics["loss"],
                "train_aspect_loss": train_metrics["aspect_loss"],
                "train_sentiment_loss": train_metrics["sentiment_loss"],
                "val_loss": val_loss_info["total_loss"],
                "val_aspect_loss": val_loss_info["aspect_loss"],
                "val_sentiment_loss": val_loss_info["sentiment_loss"],
                "learning_rates": last_lrs,
                "aspect_micro_f1": metrics_default["aspect"]["micro_f1"],
                "aspect_macro_f1": aspect_macro_f1,
                "sentiment_gold_micro_f1": metrics_default["sentiment"][
                    "gold_aspect_conditioned"
                ]["micro_f1"],
                "sentiment_gold_macro_f1": sentiment_gold_macro_f1,
                "sentiment_end_to_end_micro_f1": metrics_default["sentiment"][
                    "end_to_end"
                ]["pair_set"]["micro_f1"],
                "sentiment_end_to_end_macro_f1": metrics_default["sentiment"][
                    "end_to_end"
                ]["pair_set"]["macro_f1"],
                "selection_score": selection_score,
                "became_best": bool(improved),
                "best_score_after_epoch": best_score,
                "epochs_without_improvement": bad_epochs,
            }
            history.append(summary)
            epoch_metrics_list.append(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "val_loss_info": val_loss_info,
                    "metrics_default_0_5": metrics_default,
                }
            )
            writer.add_scalar("train/epoch_loss", train_metrics["loss"], global_step)
            writer.add_scalar(
                "train/epoch_aspect_loss", train_metrics["aspect_loss"], global_step
            )
            writer.add_scalar(
                "train/epoch_sentiment_loss",
                train_metrics["sentiment_loss"],
                global_step,
            )
            writer.add_scalar("eval/loss", val_loss_info["total_loss"], global_step)
            writer.add_scalar(
                "eval/aspect_loss", val_loss_info["aspect_loss"], global_step
            )
            writer.add_scalar(
                "eval/sentiment_loss", val_loss_info["sentiment_loss"], global_step
            )
            writer.add_scalar(
                "eval/aspect_micro_f1", metrics_default["aspect"]["micro_f1"], global_step
            )
            writer.add_scalar("eval/aspect_macro_f1", aspect_macro_f1, global_step)
            writer.add_scalar(
                "eval/sentiment_gold_micro_f1",
                metrics_default["sentiment"]["gold_aspect_conditioned"]["micro_f1"],
                global_step,
            )
            writer.add_scalar(
                "eval/sentiment_gold_macro_f1", sentiment_gold_macro_f1, global_step
            )
            writer.add_scalar(
                "eval/sentiment_end_to_end_micro_f1",
                metrics_default["sentiment"]["end_to_end"]["pair_set"]["micro_f1"],
                global_step,
            )
            writer.add_scalar(
                "eval/sentiment_end_to_end_macro_f1",
                metrics_default["sentiment"]["end_to_end"]["pair_set"]["macro_f1"],
                global_step,
            )
            writer.add_scalar("eval/selection_score", selection_score, global_step)
            print(
                json.dumps(
                    {
                        "stage": "epoch",
                        "epoch": epoch,
                        "global_step": global_step,
                        "train_loss": train_metrics["loss"],
                        "val_loss": val_loss_info["total_loss"],
                        "aspect_macro_f1": aspect_macro_f1,
                        "sentiment_gold_macro_f1": sentiment_gold_macro_f1,
                        "selection_score": selection_score,
                        "became_best": bool(improved),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if bad_epochs >= patience:
                stopped_early = epoch < max_epochs
                break
    finally:
        writer.close()

    if best_epoch == 0 or not best_state_path.exists():
        raise RuntimeError("training produced no best checkpoint")

    del optimizer, scheduler, train_loader, generator
    gc.collect()
    return {
        "model": model,
        "history": history,
        "epoch_metrics": epoch_metrics_list,
        "weights": weights,
        "loss_fn": loss_fn,
        "best_state_path": best_state_path,
        "best_epoch": best_epoch,
        "best_step": best_step,
        "best_score": best_score,
        "best_val_loss": best_val_loss,
        "selection_score_definition": evaluation_cfg["selection_metric"],
        "selection_threshold": selection_threshold,
        "steps_per_epoch": steps_per_epoch,
        "total_planned_steps": total_steps,
        "max_epochs": max_epochs,
        "epochs_completed": len(history),
        "max_epochs_executed": len(history),
        "early_stopped": stopped_early,
        "warmup_steps": warmup_steps,
        "warmup_ratio": warmup_ratio,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "examples_per_optimizer_step": batch_size * grad_accum,
        "eval_batch_size": eval_batch_size,
        "encoder_learning_rate": float(training_cfg["encoder_learning_rate"]),
        "head_learning_rate": float(training_cfg["head_learning_rate"]),
        "weight_decay": float(training_cfg["weight_decay"]),
        "max_grad_norm": max_grad_norm,
        "seed": seed,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "encoder_parameters": sum(p.numel() for p in encoder_params),
        "head_parameters": sum(p.numel() for p in head_params),
        "validation_loader": validation_loader,
        "validation_records": validation_records,
        "aspects": aspects,
        "sentiments": sentiments,
    }


def run_command(cfg: dict[str, Any], overwrite: bool) -> None:
    torch.set_num_threads(int(cfg["runtime"]["num_threads"]))
    check_environment(cfg)
    aspects, sentiments = label_maps(cfg)
    output_dir = cfg_path(cfg, "paths", "output_dir")
    runs_dir = cfg_path(cfg, "paths", "runs_dir")
    tensorboard_dir = cfg_path(cfg, "paths", "tensorboard_dir")
    if output_dir.exists() or runs_dir.exists():
        if not overwrite:
            raise SystemExit(
                f"refusing to overwrite existing output/runs directories: {output_dir}, {runs_dir}; pass --overwrite"
            )
        for path in (output_dir, runs_dir):
            if path.exists():
                shutil.rmtree(path)
    runs_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    started_at = utc_now()
    overall_start = time.perf_counter()
    inputs_before = snapshot_inputs(cfg)
    timing: dict[str, float] = {}
    model_dir = cfg_path(cfg, "paths", "model_dir")
    model_file = model_dir / "model.safetensors"
    tokenizer_file = model_dir / "tokenizer.json"
    source_report_file = model_dir / "mlm_report.json"

    data_start = time.perf_counter()
    data = load_absa_data(cfg)
    timing["data_loading_seconds"] = time.perf_counter() - data_start
    data_manifest_path = runs_dir / "data_manifest.json"
    write_json(data_manifest_path, data["summary"])
    print(
        json.dumps(
            {
                "stage": "data",
                "train": data["summary"]["train"]["reviews"],
                "validation": data["summary"]["validation"]["reviews"],
                "test_examples_used": 0,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if len(tokenizer) != int(cfg["model"]["expected_vocab_size"]):
        raise RuntimeError("source tokenizer vocab size mismatch")
    max_length = int(cfg["tokenization"]["max_length"])
    tokenization_start = time.perf_counter()
    train_features, train_token_stats = tokenize_records(
        tokenizer,
        data["records"][cfg["data"]["train_split"]],
        max_length,
        aspects,
        sentiments,
    )
    validation_features, validation_token_stats = tokenize_records(
        tokenizer,
        data["records"][cfg["data"]["validation_split"]],
        max_length,
        aspects,
        sentiments,
    )
    timing["tokenization_seconds"] = time.perf_counter() - tokenization_start
    if len(train_features) != data["summary"]["train"]["reviews"]:
        raise RuntimeError("train feature count mismatch")
    if len(validation_features) != data["summary"]["validation"]["reviews"]:
        raise RuntimeError("validation feature count mismatch")

    train_start = time.perf_counter()
    train_result = train_absa_model(
        cfg,
        data,
        tokenizer,
        train_features,
        validation_features,
        runs_dir,
        tensorboard_dir,
    )
    timing["train_seconds"] = time.perf_counter() - train_start

    history = train_result["history"]
    epoch_metrics = train_result["epoch_metrics"]
    train_log_path = runs_dir / "train_log_history.json"
    epoch_metrics_path = runs_dir / "epoch_metrics.json"
    write_json(train_log_path, to_builtin(history))
    write_json(epoch_metrics_path, to_builtin(epoch_metrics))

    model = train_result.pop("model")
    validation_loader = train_result.pop("validation_loader")
    loss_fn = train_result.pop("loss_fn")
    validation_records = train_result.pop("validation_records")
    model_class = model.__class__.__name__
    encoder_class = model.encoder.__class__.__name__
    model_dtype = str(next(model.parameters()).dtype)
    total_parameters = int(train_result["trainable_parameters"])
    encoder_parameters = int(train_result["encoder_parameters"])
    head_parameters = int(train_result["head_parameters"])
    best_state_path = train_result.pop("best_state_path")
    best_epoch = int(train_result["best_epoch"])
    best_step = int(train_result["best_step"])
    best_selection_score = float(train_result["best_score"])
    best_val_loss = float(train_result["best_val_loss"])
    weights = train_result.pop("weights")
    selection_definition = train_result["selection_score_definition"]
    selection_threshold = float(train_result["selection_threshold"])
    steps_per_epoch = int(train_result["steps_per_epoch"])
    total_planned_steps = int(train_result["total_planned_steps"])
    max_epochs = int(train_result["max_epochs"])
    epochs_completed = int(train_result["epochs_completed"])
    early_stopped = bool(train_result["early_stopped"])
    warmup_steps = int(train_result["warmup_steps"])
    warmup_ratio = float(train_result["warmup_ratio"])
    per_device_batch = int(train_result["per_device_train_batch_size"])
    grad_accum = int(train_result["gradient_accumulation_steps"])
    examples_per_step = int(train_result["examples_per_optimizer_step"])
    eval_batch_size = int(train_result["eval_batch_size"])
    encoder_lr = float(train_result["encoder_learning_rate"])
    head_lr = float(train_result["head_learning_rate"])
    weight_decay = float(train_result["weight_decay"])
    max_grad_norm = float(train_result["max_grad_norm"])
    seed = int(train_result["seed"])
    del train_result

    load_model_state(model, best_state_path)
    model.eval()
    final_eval_start = time.perf_counter()
    val_loss_info, val_probs = evaluate_model(
        model, validation_loader, loss_fn, validation_records
    )
    timing["final_validation_seconds"] = time.perf_counter() - final_eval_start
    validation_with_probs = attach_probabilities(validation_records, val_probs)
    default_threshold_value = float(cfg["evaluation"]["default_threshold"])
    default_thresholds = [default_threshold_value] * len(aspects)
    default_metrics = compute_metrics(
        validation_with_probs, default_thresholds, aspects, sentiments, True
    )
    tuned_thresholds = tune_thresholds(
        validation_with_probs,
        aspects,
        default_threshold_value,
        float(cfg["evaluation"]["threshold_grid_min"]),
        float(cfg["evaluation"]["threshold_grid_max"]),
        float(cfg["evaluation"]["threshold_grid_step"]),
    )
    tuned_metrics = compute_metrics(
        validation_with_probs, tuned_thresholds, aspects, sentiments, True
    )
    best_entry = next((entry for entry in history if int(entry["epoch"]) == best_epoch), None)
    if best_entry is None:
        raise RuntimeError("best epoch missing from history")
    consistency = {
        "val_loss_diff": abs(val_loss_info["total_loss"] - float(best_entry["val_loss"])),
        "aspect_macro_f1_diff": abs(
            default_metrics["aspect"]["macro_f1"] - float(best_entry["aspect_macro_f1"])
        ),
        "sentiment_gold_macro_f1_diff": abs(
            default_metrics["sentiment"]["gold_aspect_conditioned"]["macro_f1"]
            - float(best_entry["sentiment_gold_macro_f1"])
        ),
        "selection_score_diff": abs(
            (
                0.5 * default_metrics["aspect"]["macro_f1"]
                + 0.5
                * default_metrics["sentiment"]["gold_aspect_conditioned"]["macro_f1"]
            )
            - float(best_entry["selection_score"])
        ),
    }
    if max(consistency.values()) > 1e-5:
        raise RuntimeError(f"best checkpoint reload differs from epoch metrics: {consistency}")

    threshold_tuning_note = (
        "Per-aspect probability thresholds were tuned on the same 463 validation reviews "
        "using the configured grid; tuned validation metrics are optimistic and are not "
        "held-out estimates."
    )
    validation_metrics = {
        "draft_label_caveat": True,
        "validation_reviews": len(validation_records),
        "label_orders": {"aspects": aspects, "sentiments": sentiments},
        "default_threshold_value": default_threshold_value,
        "default_thresholds": {
            aspect: float(default_thresholds[idx]) for idx, aspect in enumerate(aspects)
        },
        "tuned_thresholds": {
            aspect: float(tuned_thresholds[idx]) for idx, aspect in enumerate(aspects)
        },
        "default_thresholds_list": [float(value) for value in default_thresholds],
        "tuned_thresholds_list": [float(value) for value in tuned_thresholds],
        "threshold_tuning_note": threshold_tuning_note,
        "final_validation_loss": val_loss_info,
        "metrics_default_0_5": default_metrics,
        "metrics_tuned": tuned_metrics,
    }
    validation_metrics_path = runs_dir / "validation_metrics.json"
    write_json(validation_metrics_path, validation_metrics)

    prediction_rows = make_prediction_rows(
        validation_with_probs,
        aspects,
        sentiments,
        default_thresholds,
        tuned_thresholds,
    )
    validation_predictions_path = runs_dir / "validation_predictions.jsonl"
    write_jsonl(validation_predictions_path, prediction_rows)

    error_rows = build_error_rows(
        validation_with_probs, tuned_thresholds, aspects, sentiments
    )
    validation_errors_path = runs_dir / "validation_errors.jsonl"
    write_jsonl(validation_errors_path, error_rows)
    error_summary = summarize_errors(
        error_rows,
        int(cfg["evaluation"]["max_examples_per_error_category"]),
        list(cfg["data"]["allowed_languages"]),
    )

    baselines = build_baselines(
        validation_records,
        aspects,
        sentiments,
        data["records"][cfg["data"]["train_split"]],
        default_thresholds,
    )
    baselines_path = runs_dir / "baselines.json"
    write_json(baselines_path, baselines)

    label_map = {
        "aspects": {aspect: idx for idx, aspect in enumerate(aspects)},
        "sentiments": {sentiment: idx for idx, sentiment in enumerate(sentiments)},
        "aspect_list": aspects,
        "sentiment_list": sentiments,
    }
    thresholds_payload = {
        "aspects": aspects,
        "default_threshold_value": default_threshold_value,
        "default_thresholds": {
            aspect: float(default_thresholds[idx]) for idx, aspect in enumerate(aspects)
        },
        "tuned_thresholds": {
            aspect: float(tuned_thresholds[idx]) for idx, aspect in enumerate(aspects)
        },
        "default_thresholds_list": [float(value) for value in default_thresholds],
        "tuned_thresholds_list": [float(value) for value in tuned_thresholds],
        "threshold_tuning_note": threshold_tuning_note,
    }
    absa_config = {
        "task": "TASK 012",
        "model_class": "AbsaModel",
        "source_task": cfg["model"]["source_task"],
        "base_model_dir": rel_path(model_dir),
        "source_model_sha256": cfg["model"]["expected_model_sha256"],
        "source_tokenizer_json_sha256": cfg["model"]["expected_tokenizer_json_sha256"],
        "source_report_sha256": cfg["model"]["expected_model_report_sha256"],
        "training_mode": "full_finetune",
        "pooling": cfg["model"]["pooling"],
        "dropout": float(cfg["model"]["dropout"]),
        "hidden_size": int(cfg["model"]["hidden_size"]),
        "num_aspects": len(aspects),
        "num_sentiments": len(sentiments),
        "vocab_size": int(cfg["model"]["expected_vocab_size"]),
        "label_map": label_map,
    }
    write_json(output_dir / "label_map.json", label_map)
    write_json(output_dir / "thresholds.json", thresholds_payload)
    write_json(output_dir / "absa_config.json", absa_config)
    tokenizer.save_pretrained(str(output_dir))
    save_model_state(model, output_dir / "model.safetensors")
    reference_smoke = run_smoke_outputs(model, tokenizer, cfg)
    del model, validation_loader, loss_fn, train_features, validation_features
    gc.collect()
    reloaded_smoke = smoke_check_checkpoint(cfg, output_dir, reference_smoke=reference_smoke)
    if (
        reloaded_smoke["max_abs_diff_vs_in_memory"] is None
        or reloaded_smoke["max_abs_diff_vs_in_memory"] > 1e-6
    ):
        raise RuntimeError(
            f"reloaded checkpoint smoke diff too large: {reloaded_smoke['max_abs_diff_vs_in_memory']}"
        )

    tensorboard_info = inspect_tensorboard(tensorboard_dir, cfg)
    inputs_after = snapshot_inputs(cfg)
    inputs_unchanged = inputs_before == inputs_after
    if not inputs_unchanged:
        raise RuntimeError("protected input files changed during the run")

    artifact_paths = {
        "data_manifest": data_manifest_path,
        "train_log_history": train_log_path,
        "epoch_metrics": epoch_metrics_path,
        "validation_metrics": validation_metrics_path,
        "validation_predictions": validation_predictions_path,
        "validation_errors": validation_errors_path,
        "baselines": baselines_path,
        "best_state": best_state_path,
    }
    artifacts = {name: file_record(path) for name, path in artifact_paths.items()}
    checkpoint_files = directory_records(output_dir, exclude={"absa_report.json"})
    checkpoint_total_bytes = sum(item["bytes"] for item in checkpoint_files)
    timing["total_run_seconds"] = time.perf_counter() - overall_start

    report = {
        "report_version": "t012_absa_report_v1",
        "task": "TASK 012",
        "status": "completed",
        "experiment": "Custom ABSA aspect and per-aspect sentiment heads (Step 8)",
        "draft_label_caveat": True,
        "draft_label_note": (
            "All labels used by this run are assistant_draft / pending_review. "
            "Results are draft-label validation results, not native-speaker-verified "
            "gold ABSA performance."
        ),
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "command": " ".join(sys.argv),
        "config_path": rel_path(Path(cfg["_config_path"])),
        "config": {key: value for key, value in cfg.items() if key != "_config_path"},
        "environment": environment_info(cfg),
        "inputs": inputs_before,
        "inputs_unchanged_during_run": inputs_unchanged,
        "model_contract": {
            "model_id": cfg["model"]["model_id"],
            "source_task": cfg["model"]["source_task"],
            "source_checkpoint_dir": rel_path(model_dir),
            "source_checkpoint_sha256": cfg["model"]["expected_model_sha256"],
            "source_tokenizer_json_sha256": cfg["model"]["expected_tokenizer_json_sha256"],
            "source_report_sha256": cfg["model"]["expected_model_report_sha256"],
            "vocab_size": int(cfg["model"]["expected_vocab_size"]),
            "tokenizer_vocab_size": len(tokenizer),
            "model_class": model_class,
            "encoder_class": encoder_class,
            "training_mode": "full_finetune",
            "pooling": cfg["model"]["pooling"],
            "dropout": float(cfg["model"]["dropout"]),
            "hidden_size": int(cfg["model"]["hidden_size"]),
            "num_aspects": len(aspects),
            "num_sentiments": len(sentiments),
            "aspect_head": {
                "class": "torch.nn.Linear",
                "input_features": int(cfg["model"]["hidden_size"]),
                "output_features": len(aspects),
                "activation": "sigmoid",
            },
            "sentiment_head": {
                "class": "torch.nn.Linear",
                "input_features": int(cfg["model"]["hidden_size"]),
                "output_features": len(aspects) * len(sentiments),
                "output_shape": [len(aspects), len(sentiments)],
            },
            "model_dtype": model_dtype,
            "total_parameters": total_parameters,
            "encoder_parameters": encoder_parameters,
            "head_parameters": head_parameters,
            "label_orders": {"aspects": aspects, "sentiments": sentiments},
        },
        "data": data["summary"],
        "tokenization": {
            "max_length": max_length,
            "train": train_token_stats,
            "validation": validation_token_stats,
        },
        "training_selection": {
            "criterion": selection_definition,
            "selection_threshold": selection_threshold,
            "best_epoch": best_epoch,
            "best_global_step": best_step,
            "best_selection_score": best_selection_score,
            "best_val_loss": best_val_loss,
            "epochs_completed": epochs_completed,
            "max_epochs": max_epochs,
            "early_stopped": early_stopped,
            "best_reload_consistency": consistency,
            "use_test_data": False,
            "history": history,
        },
        "training": {
            "training_mode": "full_finetune",
            "optimizer": "AdamW",
            "max_epochs": max_epochs,
            "epochs_completed": epochs_completed,
            "early_stopped": early_stopped,
            "steps_per_epoch": steps_per_epoch,
            "total_planned_steps": total_planned_steps,
            "actual_global_steps": int(history[-1]["global_step"]),
            "per_device_train_batch_size": per_device_batch,
            "gradient_accumulation_steps": grad_accum,
            "examples_per_optimizer_step": examples_per_step,
            "eval_batch_size": eval_batch_size,
            "encoder_learning_rate": encoder_lr,
            "head_learning_rate": head_lr,
            "weight_decay": weight_decay,
            "max_grad_norm": max_grad_norm,
            "warmup_ratio": warmup_ratio,
            "warmup_steps": warmup_steps,
            "lr_scheduler_type": cfg["training"]["lr_scheduler_type"],
            "seed": seed,
            "aspect_loss_weight": float(cfg["training"]["aspect_loss_weight"]),
            "sentiment_loss_weight": float(cfg["training"]["sentiment_loss_weight"]),
            "loss_assignment": "aspect head uses BCEWithLogitsLoss with train-only capped pos_weight; sentiment head uses masked cross-entropy on present aspects with train-only capped class weights",
            "loss_weights": weights,
            "model_selection": {
                "criterion": selection_definition,
                "selection_threshold": selection_threshold,
                "best_epoch": best_epoch,
                "best_global_step": best_step,
                "best_selection_score": best_selection_score,
                "best_val_loss": best_val_loss,
                "early_stopping_patience": int(cfg["training"]["early_stopping_patience"]),
                "early_stopping_min_delta": float(
                    cfg["training"]["early_stopping_min_delta"]
                ),
            },
            "timing": timing,
            "runtime_seconds": timing["train_seconds"],
        },
        "metrics": {
            "draft_label_caveat": True,
            "validation": validation_metrics,
            "baselines": baselines,
            "error_analysis": error_summary,
        },
        "tensorboard": tensorboard_info,
        "checkpoint": {
            "directory": rel_path(output_dir),
            "files": checkpoint_files,
            "total_bytes": checkpoint_total_bytes,
        },
        "artifacts": artifacts,
        "smoke_test": reloaded_smoke,
        "limitations": [
            "All 3,087 annotations are assistant_draft / pending_review; this run is a draft-label validation prototype, not native-speaker-verified gold ABSA performance.",
            "The frozen test split was not loaded for training, validation, threshold tuning, or evaluation; zero test rows were used.",
            "Aspect thresholds were tuned on the same 463 validation reviews used for reporting, so tuned metrics are optimistic; default-0.5 metrics and support are also reported.",
            "Sparse draft-label support limits interpretation: product_quality has 5 train / 1 validation aspect rows; delivery_experience has 12 train / 3 validation rows; customer_service:neutral and delivery_experience:neutral are absent in train; some validation aspect-sentiment cells also have zero support.",
            "Macro metrics average over labels with validation support > 0; all-label macro values are included separately. Per-language breakdowns (especially om and mixed) have small support and unstable macro estimates.",
            "Validation has 463 reviews and 260 aspect rows from one split; no cross-validation or multiple seeds were run.",
            "This is a full fine-tuning configuration without a separate frozen-encoder baseline comparison; runtime is CPU-only and bounded to max_epochs=5 with validation early stopping.",
            "Inputs are truncated at max_length=128 tokens; longer reviews lose tail content.",
            "Only validation evaluation is included; final test evaluation, native-speaker label review, GUI deployment, and W&B logging are outside TASK 012.",
        ],
    }

    report_path = output_dir / "absa_report.json"
    write_json(report_path, report)
    runs_report_path = runs_dir / "absa_report.json"
    shutil.copyfile(report_path, runs_report_path)

    default_summary = default_metrics
    tuned_summary = tuned_metrics
    summary = {
        "status": "completed",
        "output_dir": rel_path(output_dir),
        "report": rel_path(report_path),
        "best_epoch": best_epoch,
        "epochs_completed": epochs_completed,
        "early_stopped": early_stopped,
        "runtime_seconds": timing["train_seconds"],
        "total_run_seconds": timing["total_run_seconds"],
        "aspect_macro_f1_default": default_summary["aspect"]["macro_f1"],
        "aspect_micro_f1_default": default_summary["aspect"]["micro_f1"],
        "sentiment_gold_macro_f1_default": default_summary["sentiment"][
            "gold_aspect_conditioned"
        ]["macro_f1"],
        "sentiment_gold_micro_f1_default": default_summary["sentiment"][
            "gold_aspect_conditioned"
        ]["micro_f1"],
        "sentiment_e2e_macro_f1_default": default_summary["sentiment"]["end_to_end"][
            "pair_set"
        ]["macro_f1"],
        "aspect_macro_f1_tuned": tuned_summary["aspect"]["macro_f1"],
        "sentiment_gold_macro_f1_tuned": tuned_summary["sentiment"][
            "gold_aspect_conditioned"
        ]["macro_f1"],
        "sentiment_e2e_macro_f1_tuned": tuned_summary["sentiment"]["end_to_end"][
            "pair_set"
        ]["macro_f1"],
        "report_sha256": sha256_file(report_path),
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def find_nonfinite_floats(value: Any, prefix: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            bad.extend(find_nonfinite_floats(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            bad.extend(find_nonfinite_floats(item, f"{prefix}[{index}]"))
    elif isinstance(value, float):
        if not math.isfinite(value):
            bad.append(prefix)
    return bad


def validate_command(cfg: dict[str, Any]) -> None:
    torch.set_num_threads(int(cfg["runtime"]["num_threads"]))
    aspects, sentiments = label_maps(cfg)
    output_dir = cfg_path(cfg, "paths", "output_dir")
    runs_dir = cfg_path(cfg, "paths", "runs_dir")
    tensorboard_dir = cfg_path(cfg, "paths", "tensorboard_dir")
    report_path = output_dir / "absa_report.json"
    runs_report_path = runs_dir / "absa_report.json"
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def check(name: str, condition: bool) -> None:
        checks[name] = bool(condition)
        if not condition:
            failures.append(name)

    if not report_path.exists():
        print(
            json.dumps(
                {
                    "passed": False,
                    "checks": {"report_exists": False},
                    "failures": ["report_exists"],
                },
                indent=2,
            )
        )
        raise SystemExit(1)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    check("report_exists", True)
    check(
        "runs_report_matches",
        runs_report_path.exists()
        and report_path.read_bytes() == runs_report_path.read_bytes(),
    )
    check("report_version", report.get("report_version") == "t012_absa_report_v1")
    check("report_status_completed", report.get("status") == "completed")
    check("report_task_t012", report.get("task") == "TASK 012")
    check("draft_label_caveat_present", bool(report.get("draft_label_caveat")))
    check(
        "draft_label_note_present",
        isinstance(report.get("draft_label_note"), str)
        and "assistant_draft" in report["draft_label_note"]
        and "not native-speaker" in report["draft_label_note"],
    )

    inputs_after = snapshot_inputs(cfg)
    check("inputs_match_report", inputs_after == report.get("inputs"))
    check("inputs_unchanged_during_run", bool(report.get("inputs_unchanged_during_run")))

    data = load_absa_data(cfg)
    data_summary = data["summary"]
    check("data_summary_matches", data_summary == report.get("data"))
    leakage = data_summary["leakage_guards"]
    check("leakage_split_ids_disjoint", bool(leakage["split_ids_disjoint"]))
    check("leakage_id_overlap_zero", leakage["train_validation_id_overlap"] == 0)
    check("leakage_text_overlap_zero", leakage["train_validation_exact_text_overlap"] == 0)
    for key in (
        "test_rows_loaded_into_train_dataset",
        "test_rows_loaded_into_validation_dataset",
        "test_rows_used_for_training",
        "test_rows_used_for_validation",
        "test_text_rows_loaded",
        "test_label_rows_loaded",
    ):
        check(f"leakage_{key}_zero", leakage[key] == 0)
    check("leakage_use_test_data_false", leakage["use_test_data"] is False)
    check("dataset_train_examples_2161", data_summary["dataset_examples_loaded"]["train"] == 2161)
    check(
        "dataset_validation_examples_463",
        data_summary["dataset_examples_loaded"]["validation"] == 463,
    )
    check("dataset_test_examples_zero", data_summary["dataset_examples_loaded"]["test"] == 0)
    check("label_orders_aspects", aspects == report["model_contract"]["label_orders"]["aspects"])
    check(
        "label_orders_sentiments",
        sentiments == report["model_contract"]["label_orders"]["sentiments"],
    )
    check(
        "all_used_labels_pending_review",
        data_summary["label_metadata"]["all_used_labels_pending_review"] is True
        and data_summary["label_metadata"]["all_used_labels_assistant_draft"] is True,
    )
    check(
        "train_rare_cells_documented",
        {(cell["aspect"], cell["sentiment"]) for cell in data_summary["train"]["zero_support_aspect_sentiment_cells"]}
        >= {("customer_service", "neutral"), ("delivery_experience", "neutral")},
    )
    check(
        "validation_rare_cells_documented",
        {
            (cell["aspect"], cell["sentiment"])
            for cell in data_summary["validation"]["zero_support_aspect_sentiment_cells"]
        }
        >= {("reliability", "neutral"), ("delivery_experience", "neutral")},
    )
    check("validation_product_quality_support_1", data_summary["validation"]["aspects"]["product_quality"] == 1)
    check("validation_delivery_support_3", data_summary["validation"]["aspects"]["delivery_experience"] == 3)

    tokenization = report.get("tokenization", {})
    check("tokenization_train_examples", tokenization.get("train", {}).get("examples") == 2161)
    check(
        "tokenization_validation_examples",
        tokenization.get("validation", {}).get("examples") == 463,
    )
    check("tokenization_max_length_128", tokenization.get("max_length") == 128)

    artifact_paths = {
        "data_manifest": runs_dir / "data_manifest.json",
        "train_log_history": runs_dir / "train_log_history.json",
        "epoch_metrics": runs_dir / "epoch_metrics.json",
        "validation_metrics": runs_dir / "validation_metrics.json",
        "validation_predictions": runs_dir / "validation_predictions.jsonl",
        "validation_errors": runs_dir / "validation_errors.jsonl",
        "baselines": runs_dir / "baselines.json",
        "best_state": runs_dir / "best_model.safetensors",
    }
    check("artifact_names_match", set(report.get("artifacts", {})) == set(artifact_paths))
    for name, path in artifact_paths.items():
        exists = path.exists()
        check(f"artifact_exists_{name}", exists)
        if exists:
            check(f"artifact_record_{name}", file_record(path) == report["artifacts"][name])

    checkpoint_files = directory_records(output_dir, exclude={"absa_report.json"})
    check("checkpoint_files_match", checkpoint_files == report["checkpoint"]["files"])
    check(
        "checkpoint_total_bytes_match",
        sum(item["bytes"] for item in checkpoint_files) == report["checkpoint"]["total_bytes"],
    )
    check(
        "checkpoint_directory_match",
        report["checkpoint"]["directory"] == rel_path(output_dir),
    )

    validation_metrics_path = runs_dir / "validation_metrics.json"
    baselines_path = runs_dir / "baselines.json"
    data_manifest_path = runs_dir / "data_manifest.json"
    validation_predictions_path = runs_dir / "validation_predictions.jsonl"
    validation_errors_path = runs_dir / "validation_errors.jsonl"
    train_log_path = runs_dir / "train_log_history.json"
    epoch_metrics_path = runs_dir / "epoch_metrics.json"
    validation_metrics = json.loads(validation_metrics_path.read_text(encoding="utf-8"))
    baselines = json.loads(baselines_path.read_text(encoding="utf-8"))
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    validation_predictions = [
        json.loads(line)
        for line in validation_predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    validation_errors = [
        json.loads(line)
        for line in validation_errors_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_history = json.loads(train_log_path.read_text(encoding="utf-8"))
    epoch_metrics_file = json.loads(epoch_metrics_path.read_text(encoding="utf-8"))

    check("validation_metrics_file_matches", validation_metrics == report["metrics"]["validation"])
    check("baselines_file_matches", baselines == report["metrics"]["baselines"])
    check("data_manifest_file_matches", data_manifest == report["data"])
    check(
        "validation_metrics_draft_caveat",
        bool(validation_metrics.get("draft_label_caveat")),
    )
    check(
        "validation_metrics_threshold_note",
        "same 463 validation reviews" in validation_metrics.get("threshold_tuning_note", ""),
    )

    label_map = json.loads((output_dir / "label_map.json").read_text(encoding="utf-8"))
    thresholds_payload = json.loads((output_dir / "thresholds.json").read_text(encoding="utf-8"))
    absa_config = json.loads((output_dir / "absa_config.json").read_text(encoding="utf-8"))
    check("label_map_aspects", label_map["aspect_list"] == aspects)
    check("label_map_sentiments", label_map["sentiment_list"] == sentiments)
    check(
        "label_map_aspect_indices",
        label_map["aspects"] == {aspect: idx for idx, aspect in enumerate(aspects)},
    )
    check(
        "label_map_sentiment_indices",
        label_map["sentiments"] == {sentiment: idx for idx, sentiment in enumerate(sentiments)},
    )
    check("thresholds_file_aspects", thresholds_payload["aspects"] == aspects)
    check(
        "thresholds_file_defaults_match",
        thresholds_payload["default_thresholds_list"]
        == validation_metrics["default_thresholds_list"],
    )
    check(
        "thresholds_file_tuned_match",
        thresholds_payload["tuned_thresholds_list"]
        == validation_metrics["tuned_thresholds_list"],
    )
    check("absa_config_task", absa_config["task"] == "TASK 012")
    check("absa_config_model_class", absa_config["model_class"] == "AbsaModel")
    check("absa_config_training_mode", absa_config["training_mode"] == "full_finetune")
    check("absa_config_num_aspects", absa_config["num_aspects"] == 10)
    check("absa_config_num_sentiments", absa_config["num_sentiments"] == 3)
    check("absa_config_vocab", absa_config["vocab_size"] == 70298)
    check(
        "absa_config_source_hash",
        absa_config["source_model_sha256"] == cfg["model"]["expected_model_sha256"],
    )

    default_metrics = validation_metrics["metrics_default_0_5"]
    tuned_metrics = validation_metrics["metrics_tuned"]
    default_thresholds = validation_metrics["default_thresholds_list"]
    tuned_thresholds = validation_metrics["tuned_thresholds_list"]
    check("default_thresholds_len", len(default_thresholds) == 10)
    check("tuned_thresholds_len", len(tuned_thresholds) == 10)
    check(
        "default_thresholds_all_0_5",
        all(abs(value - 0.5) < 1e-12 for value in default_thresholds),
    )
    check(
        "tuned_thresholds_in_grid",
        all(
            0.05 - 1e-9 <= value <= 0.95 + 1e-9
            for value in tuned_thresholds
        ),
    )
    check("validation_a_metrics_finite", not find_nonfinite_floats(validation_metrics))
    check("validation_a_reviews_463", default_metrics["review_count"] == 463)
    check("validation_aspect_rows_260", default_metrics["aspect"]["aspect_rows"] == 260)
    check(
        "validation_a_language_keys",
        set(default_metrics["per_language"]) == set(cfg["data"]["allowed_languages"]),
    )
    check(
        "validation_a_language_review_sum",
        sum(item["review_count"] for item in default_metrics["per_language"].values()) == 463,
    )
    for language, expected_count in cfg["data"]["expected"]["languages"]["validation"].items():
        check(
            f"validation_a_language_{language}_reviews",
            default_metrics["per_language"][language]["review_count"] == int(expected_count),
        )
    for variant_name, variant in (
        ("default", default_metrics),
        ("tuned", tuned_metrics),
    ):
        aspect_section = variant["aspect"]
        check(f"{variant_name}_aspect_micro_finite", math.isfinite(aspect_section["micro_f1"]))
        check(f"{variant_name}_aspect_macro_finite", math.isfinite(aspect_section["macro_f1"]))
        check(f"{variant_name}_aspect_rows_260", aspect_section["aspect_rows"] == 260)
        check(f"{variant_name}_aspect_reviews_463", aspect_section["review_count"] == 463)
        check(
            f"{variant_name}_aspect_support_matches_data",
            {
                aspect: aspect_section["per_aspect"][aspect]["support"]
                for aspect in aspects
            }
            == data_summary["validation"]["aspects"],
        )
        check(
            f"{variant_name}_aspect_confusion_sum",
            aspect_section["total_tp"]
            + aspect_section["total_fp"]
            + aspect_section["total_fn"]
            + aspect_section["total_tn"]
            == 463 * 10,
        )
        gold_sent = variant["sentiment"]["gold_aspect_conditioned"]
        check(
            f"{variant_name}_sentiment_confusion_sum",
            sum(sum(row) for row in gold_sent["confusion_matrix"]) == 260,
        )
        check(
            f"{variant_name}_sentiment_confusion_shape",
            len(gold_sent["confusion_matrix"]) == 3
            and all(len(row) == 3 for row in gold_sent["confusion_matrix"]),
        )
        check(
            f"{variant_name}_sentiment_per_support_sum",
            sum(item["support"] for item in gold_sent["per_sentiment"].values()) == 260,
        )
        check(
            f"{variant_name}_sentiment_per_aspect_support_sum",
            sum(item["support"] for item in gold_sent["per_aspect"].values()) == 260,
        )
        end_to_end = variant["sentiment"]["end_to_end"]
        check(
            f"{variant_name}_e2e_pair_micro_finite",
            math.isfinite(end_to_end["pair_set"]["micro_f1"]),
        )
        check(
            f"{variant_name}_e2e_pair_macro_finite",
            math.isfinite(end_to_end["pair_set"]["macro_f1"]),
        )
        for language in cfg["data"]["allowed_languages"]:
            language_metrics = variant["per_language"][language]
            check(
                f"{variant_name}_language_{language}_reviews",
                language_metrics["review_count"]
                == data_summary["validation"]["languages"][language],
            )

    validation_ids = sorted(
        record["review_id"] for record in data["records"][cfg["data"]["validation_split"]]
    )
    check("validation_predictions_count_463", len(validation_predictions) == 463)
    check(
        "validation_predictions_ids_match",
        [row["review_id"] for row in validation_predictions] == validation_ids,
    )
    split_test_ids: set[str] = set()
    split_path = cfg_path(cfg, "paths", "splits")
    with split_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") == cfg["data"]["test_split"]:
                split_test_ids.add(row["review_id"])
    check("split_test_count_463", len(split_test_ids) == 463)
    check(
        "validation_predictions_no_test_ids",
        not any(row["review_id"] in split_test_ids for row in validation_predictions),
    )

    def argmax_first(values: list[float]) -> int:
        best_index = 0
        for index in range(1, len(values)):
            if float(values[index]) > float(values[best_index]):
                best_index = index
        return best_index

    recomputed_tp = [0] * len(aspects)
    recomputed_fp = [0] * len(aspects)
    recomputed_fn = [0] * len(aspects)
    recomputed_support = [0] * len(aspects)
    recomputed_confusion = [[0] * len(sentiments) for _ in range(len(sentiments))]
    row_consistency = True
    for row in validation_predictions:
        gold_aspects = set(row["gold_aspects"])
        gold_sentiments = row["gold_sentiments"]
        aspect_probs = row["aspect_probs"]
        sentiment_probs = row["sentiment_probs"]
        if len(aspect_probs) != len(aspects) or len(sentiment_probs) != len(aspects):
            row_consistency = False
            continue
        for mode, thresholds, pred_aspects_key, pred_sentiments_key in (
            (
                "default",
                default_thresholds,
                "pred_aspects_default_0_5",
                "pred_sentiments_default_0_5",
            ),
            ("tuned", tuned_thresholds, "pred_aspects_tuned", "pred_sentiments_tuned"),
        ):
            expected_indices = [
                index
                for index, prob in enumerate(aspect_probs)
                if float(prob) >= float(thresholds[index])
            ]
            expected_aspects = [aspects[index] for index in expected_indices]
            expected_sentiments = {
                aspects[index]: sentiments[argmax_first(sentiment_probs[index])]
                for index in expected_indices
            }
            if row[pred_aspects_key] != expected_aspects:
                row_consistency = False
            if row[pred_sentiments_key] != expected_sentiments:
                row_consistency = False
        if not gold_aspects.issubset(set(aspects)):
            row_consistency = False
        for aspect in gold_aspects:
            if aspect not in gold_sentiments:
                row_consistency = False
                continue
            aspect_index = aspects.index(aspect)
            gold_sentiment_index = sentiments.index(gold_sentiments[aspect])
            predicted_sentiment_index = argmax_first(sentiment_probs[aspect_index])
            recomputed_confusion[gold_sentiment_index][predicted_sentiment_index] += 1
        for aspect_index, aspect in enumerate(aspects):
            gold = aspect in gold_aspects
            pred = bool(
                float(aspect_probs[aspect_index]) >= float(tuned_thresholds[aspect_index])
            )
            if gold:
                recomputed_support[aspect_index] += 1
            if gold and pred:
                recomputed_tp[aspect_index] += 1
            elif pred and not gold:
                recomputed_fp[aspect_index] += 1
            elif gold and not pred:
                recomputed_fn[aspect_index] += 1
    check("validation_prediction_rows_consistent", row_consistency)
    check(
        "recomputed_tuned_aspect_per_aspect",
        all(
            recomputed_tp[index] == tuned_metrics["aspect"]["per_aspect"][aspect]["tp"]
            and recomputed_fp[index] == tuned_metrics["aspect"]["per_aspect"][aspect]["fp"]
            and recomputed_fn[index] == tuned_metrics["aspect"]["per_aspect"][aspect]["fn"]
            and recomputed_support[index] == tuned_metrics["aspect"]["per_aspect"][aspect]["support"]
            for index, aspect in enumerate(aspects)
        ),
    )
    check(
        "recomputed_tuned_confusion_matrix",
        recomputed_confusion
        == tuned_metrics["sentiment"]["gold_aspect_conditioned"]["confusion_matrix"],
    )
    check(
        "recomputed_gold_conditioned_accuracy",
        abs(
            safe_div(sum(recomputed_confusion[i][i] for i in range(len(sentiments))), 260)
            - tuned_metrics["sentiment"]["gold_aspect_conditioned"]["accuracy"]
        )
        < 1e-12,
    )
    recomputed_micro_tp_sum = sum(
        tuned_metrics["aspect"]["per_aspect"][aspect]["tp"] for aspect in aspects
    )
    recomputed_micro_fp_sum = sum(
        tuned_metrics["aspect"]["per_aspect"][aspect]["fp"] for aspect in aspects
    )
    recomputed_micro_fn_sum = sum(
        tuned_metrics["aspect"]["per_aspect"][aspect]["fn"] for aspect in aspects
    )
    recomputed_micro = prf_from_counts(
        recomputed_micro_tp_sum, recomputed_micro_fp_sum, recomputed_micro_fn_sum
    )
    check(
        "recomputed_tuned_aspect_micro_f1",
        abs(recomputed_micro["f1"] - tuned_metrics["aspect"]["micro_f1"]) < 1e-12,
    )
    supported_aspect_names = [
        aspect
        for aspect in aspects
        if tuned_metrics["aspect"]["per_aspect"][aspect]["support"] > 0
    ]
    recomputed_aspect_macro = (
        sum(
            tuned_metrics["aspect"]["per_aspect"][aspect]["f1"]
            for aspect in supported_aspect_names
        )
        / len(supported_aspect_names)
    )
    check(
        "recomputed_tuned_aspect_macro_f1",
        abs(recomputed_aspect_macro - tuned_metrics["aspect"]["macro_f1"]) < 1e-12,
    )

    check("validation_errors_rows_consistent", len(validation_errors) == report["metrics"]["error_analysis"]["total_error_rows"])
    check(
        "error_summary_counts",
        all(
            report["metrics"]["error_analysis"]["counts_by_type"].get(error_type, 0)
            == sum(1 for row in validation_errors if row.get("error_type") == error_type)
            for error_type in (
                "false_negative_aspect",
                "false_positive_aspect",
                "sentiment_error",
            )
        ),
    )
    check(
        "error_examples_languages_valid",
        all(
            row.get("language") in cfg["data"]["allowed_languages"]
            for row in report["metrics"]["error_analysis"]["examples"]
        ),
    )
    check(
        "error_examples_count_bounded",
        len(report["metrics"]["error_analysis"]["examples"])
        <= 3 * int(cfg["evaluation"]["max_examples_per_error_category"]),
    )

    check("baselines_all_no_aspect_f1_zero", baselines["all_no_aspect"]["aspect_micro_f1"] == 0.0 and baselines["all_no_aspect"]["aspect_macro_f1"] == 0.0)
    train_sentiments = data_summary["train"]["sentiments"]
    majority_label = max(
        sentiments, key=lambda label: (train_sentiments[label], -sentiments.index(label))
    )
    check(
        "baselines_majority_sentiment",
        baselines["majority_sentiment"]["majority_sentiment"] == majority_label,
    )
    check(
        "baselines_majority_confusion_sum",
        sum(sum(row) for row in baselines["majority_sentiment"]["confusion_matrix"]["matrix"])
        == 260,
    )

    training = report["training"]
    selection = report["training_selection"]
    check(
        "training_epochs_bounded",
        1 <= selection["epochs_completed"] <= selection["max_epochs"],
    )
    check("selection_best_epoch_valid", 1 <= selection["best_epoch"] <= selection["epochs_completed"])
    check("selection_use_test_false", selection["use_test_data"] is False)
    check("selection_best_score_finite", math.isfinite(selection["best_selection_score"]))
    check("selection_best_val_loss_finite", math.isfinite(selection["best_val_loss"]))
    check("training_loss_weights_labels", set(training["loss_weights"]["pos_weight_used"]) == set(aspects))
    check("training_sentiment_weights_labels", set(training["loss_weights"]["sentiment_class_weight_used"]) == set(sentiments))
    check(
        "training_pos_weights_bounded",
        all(
            0 < value <= float(cfg["training"]["aspect_pos_weight_cap"]) + 1e-12
            for value in training["loss_weights"]["pos_weight_used"].values()
        ),
    )
    check(
        "training_sentiment_weights_bounded",
        all(
            0 < value <= float(cfg["training"]["sentiment_class_weight_cap"]) + 1e-12
            for value in training["loss_weights"]["sentiment_class_weight_used"].values()
        ),
    )
    check("training_timing_positive", training["timing"]["train_seconds"] > 0 and training["timing"]["total_run_seconds"] > 0)
    check("training_runtime_finite", math.isfinite(training["runtime_seconds"]))
    check("training_actual_steps_positive", training["actual_global_steps"] > 0)
    check("training_history_len", len(selection["history"]) == selection["epochs_completed"])
    check("epoch_metrics_file_len", len(epoch_metrics_file) == selection["epochs_completed"])
    check(
        "training_epoch_order",
        [entry["epoch"] for entry in selection["history"]]
        == list(range(1, selection["epochs_completed"] + 1)),
    )
    best_entry = next(
        entry for entry in selection["history"] if entry["epoch"] == selection["best_epoch"]
    )
    check(
        "selection_best_matches_history",
        abs(best_entry["selection_score"] - selection["best_selection_score"]) < 1e-9
        and abs(best_entry["val_loss"] - selection["best_val_loss"]) < 1e-9,
    )
    check(
        "training_best_reload_consistent",
        max(selection["best_reload_consistency"].values()) <= 1e-5,
    )
    check("training_epoch_history_finite", not find_nonfinite_floats(train_history))

    model_dir = cfg_path(cfg, "paths", "model_dir")
    check("model_contract_source_dir", report["model_contract"]["source_checkpoint_dir"] == rel_path(model_dir))
    check(
        "source_model_hash",
        sha256_file(model_dir / "model.safetensors") == cfg["model"]["expected_model_sha256"],
    )
    check(
        "source_tokenizer_hash",
        sha256_file(model_dir / "tokenizer.json")
        == cfg["model"]["expected_tokenizer_json_sha256"],
    )
    check(
        "source_report_hash",
        sha256_file(model_dir / "mlm_report.json")
        == cfg["model"]["expected_model_report_sha256"],
    )
    check("model_contract_vocab_70298", report["model_contract"]["vocab_size"] == 70298)
    check("model_contract_params_positive", report["model_contract"]["total_parameters"] > 0)
    check(
        "model_contract_param_sum",
        report["model_contract"]["total_parameters"]
        == report["model_contract"]["encoder_parameters"]
        + report["model_contract"]["head_parameters"],
    )
    check("model_contract_heads", report["model_contract"]["num_aspects"] == 10 and report["model_contract"]["num_sentiments"] == 3)
    check("model_contract_pooling", report["model_contract"]["pooling"] == "attention_mask_mean")
    check("model_contract_training_mode", report["model_contract"]["training_mode"] == "full_finetune")

    output_model_dir = output_dir
    output_tokenizer = AutoTokenizer.from_pretrained(str(output_model_dir), local_files_only=True)
    check("output_tokenizer_vocab_70298", len(output_tokenizer) == 70298)
    smoke = smoke_check_checkpoint(
        cfg,
        output_dir,
        reference_smoke=report["smoke_test"],
    )
    check("smoke_all_finite", bool(smoke["all_finite"]))
    check("smoke_aspect_shape", smoke["aspect_shape"] == [len(cfg["smoke_test"]["texts"]), 10])
    check(
        "smoke_sentiment_shape",
        smoke["sentiment_shape"] == [len(cfg["smoke_test"]["texts"]), 10, 3],
    )
    check("smoke_tokenizer_vocab_70298", smoke["tokenizer_vocab_size"] == 70298)
    check("smoke_config_vocab_70298", smoke["config_vocab_size"] == 70298)
    check(
        "smoke_reload_diff_bounded",
        smoke["max_abs_diff_vs_in_memory"] is not None
        and smoke["max_abs_diff_vs_in_memory"] <= 1e-6,
    )
    check(
        "smoke_report_shapes_match",
        smoke["aspect_shape"] == report["smoke_test"]["aspect_shape"]
        and smoke["sentiment_shape"] == report["smoke_test"]["sentiment_shape"],
    )

    tensorboard_info = inspect_tensorboard(tensorboard_dir, cfg)
    check("tensorboard_required_tags", bool(tensorboard_info["all_required_tags_present"]))
    check("tensorboard_matches_report", tensorboard_info == report["tensorboard"])
    check("tensorboard_event_files", len(tensorboard_info["event_files"]) > 0)

    check(
        "limitations_draft_label",
        any("assistant_draft" in item for item in report.get("limitations", [])),
    )
    check(
        "limitations_sparse_cells",
        any("product_quality" in item for item in report.get("limitations", [])),
    )
    check(
        "limitations_tuned_optimism",
        any("tuned on the same" in item for item in report.get("limitations", [])),
    )
    check(
        "limitations_no_test_eval",
        any("frozen test split was not" in item for item in report.get("limitations", [])),
    )

    output = {
        "passed": not failures,
        "checks": checks,
        "failures": failures,
        "summary": {
            "report_sha256": sha256_file(report_path),
            "best_epoch": selection["best_epoch"],
            "epochs_completed": selection["epochs_completed"],
            "aspect_micro_f1_default": default_metrics["aspect"]["micro_f1"],
            "aspect_macro_f1_default": default_metrics["aspect"]["macro_f1"],
            "aspect_macro_f1_tuned": tuned_metrics["aspect"]["macro_f1"],
            "sentiment_gold_micro_f1_default": default_metrics["sentiment"][
                "gold_aspect_conditioned"
            ]["micro_f1"],
            "sentiment_gold_macro_f1_default": default_metrics["sentiment"][
                "gold_aspect_conditioned"
            ]["macro_f1"],
            "sentiment_gold_macro_f1_tuned": tuned_metrics["sentiment"][
                "gold_aspect_conditioned"
            ]["macro_f1"],
            "sentiment_e2e_macro_f1_default": default_metrics["sentiment"][
                "end_to_end"
            ]["pair_set"]["macro_f1"],
            "sentiment_e2e_macro_f1_tuned": tuned_metrics["sentiment"]["end_to_end"][
                "pair_set"
            ]["macro_f1"],
            "smoke_vocab_dim": 70298,
            "smoke_max_abs_diff": smoke["max_abs_diff_vs_in_memory"],
            "tensorboard_tags": tensorboard_info["scalar_tags"],
            "total_checks": len(checks),
        },
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TASK 012 custom ABSA heads on adapted AfriBERTa"
    )
    parser.add_argument("command", choices=["run", "validate"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "run":
        run_command(cfg, args.overwrite)
    else:
        validate_command(cfg)


if __name__ == "__main__":
    main()
