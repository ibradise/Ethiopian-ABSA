from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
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
from torch.utils.data import Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "t011_mlm_adaptation.toml"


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


def snapshot_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    files = {
        "config": Path(cfg["_config_path"]),
        "splits": cfg_path(cfg, "paths", "splits"),
        "annotation_pool": cfg_path(cfg, "paths", "annotation_pool"),
        "external_corpus": cfg_path(cfg, "paths", "external_corpus"),
    }
    dirs = {
        "model_dir": cfg_path(cfg, "paths", "model_dir"),
        "source_tokenizer_dir": cfg_path(cfg, "paths", "source_tokenizer_dir"),
    }
    return {
        "files": {name: file_record(path) for name, path in files.items()},
        "directories": {name: directory_record(path) for name, path in dirs.items()},
    }


def verify_inputs_unchanged(before: dict[str, Any], after: dict[str, Any]) -> bool:
    return before == after


def load_training_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    split_path = cfg_path(cfg, "paths", "splits")
    pool_path = cfg_path(cfg, "paths", "annotation_pool")
    external_path = cfg_path(cfg, "paths", "external_corpus")

    split_config = cfg["data"]
    split_version = split_config["split_version"]
    split_names = ["train", "validation", "test"]
    split_ids: dict[str, list[str]] = {name: [] for name in split_names}
    split_by_id: dict[str, str] = {}

    with split_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split_version") != split_version:
                raise RuntimeError(f"unexpected split_version: {row.get('split_version')}")
            split = row.get("split")
            review_id = row.get("review_id")
            if split not in split_names:
                raise RuntimeError(f"unexpected split: {split}")
            if not review_id or review_id in split_by_id:
                raise RuntimeError(f"invalid or duplicate review_id in split manifest: {review_id}")
            split_by_id[review_id] = split
            split_ids[split].append(review_id)

    pool: dict[str, dict[str, Any]] = {}
    with pool_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            review_id = row.get("review_id")
            if not review_id or review_id in pool:
                raise RuntimeError(f"invalid or duplicate review_id in annotation pool: {review_id}")
            pool[review_id] = row

    expected_total = int(split_config["expected_total"])
    expected_pool_rows = int(split_config["expected_pool_rows"])
    if len(split_by_id) != expected_total:
        raise RuntimeError(f"expected {expected_total} split rows, found {len(split_by_id)}")
    if len(pool) != expected_pool_rows:
        raise RuntimeError(f"expected {expected_pool_rows} pool rows, found {len(pool)}")
    if set(pool) != set(split_by_id):
        raise RuntimeError("annotation pool and split manifest review IDs differ")

    for split_name in split_names:
        split_ids[split_name] = sorted(split_ids[split_name])
        expected = int(split_config["expected_counts"][split_name])
        if len(split_ids[split_name]) != expected:
            raise RuntimeError(f"expected {expected} {split_name} rows, found {len(split_ids[split_name])}")

    text_field = split_config["text_field"]
    split_texts: dict[str, list[str]] = {}
    for split_name in split_names:
        texts = []
        for review_id in split_ids[split_name]:
            text = pool[review_id].get(text_field)
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError(f"missing normalized text for {split_name} review {review_id}")
            texts.append(text)
        split_texts[split_name] = texts

    split_text_hash_lists = {
        split_name: [sha256_text(text) for text in split_texts[split_name]]
        for split_name in split_names
    }
    split_text_hash_sets = {
        split_name: set(hashes) for split_name, hashes in split_text_hash_lists.items()
    }

    id_set = {name: set(values) for name, values in split_ids.items()}
    id_overlap = {
        "train_validation": len(id_set["train"] & id_set["validation"]),
        "train_test": len(id_set["train"] & id_set["test"]),
        "validation_test": len(id_set["validation"] & id_set["test"]),
    }
    text_overlap = {
        "train_validation": len(split_text_hash_sets["train"] & split_text_hash_sets["validation"]),
        "train_test": len(split_text_hash_sets["train"] & split_text_hash_sets["test"]),
        "validation_test": len(split_text_hash_sets["validation"] & split_text_hash_sets["test"]),
    }
    if any(id_overlap.values()):
        raise RuntimeError(f"split ID overlap detected: {id_overlap}")
    if any(text_overlap.values()):
        raise RuntimeError(f"split exact-text overlap detected: {text_overlap}")

    play_text_hashes = set().union(*split_text_hash_sets.values())
    external_languages = list(split_config["external_languages"])
    quotas = {language: int(split_config["external_quotas"][language]) for language in external_languages}
    seed = int(split_config["external_seed"])

    source_counts: Counter[str] = Counter()
    source_counts_by_language: Counter[str] = Counter()
    filtered: Counter[str] = Counter()
    eligible_by_language: Counter[str] = Counter()
    candidates: dict[str, dict[str, dict[str, Any]]] = {
        language: {} for language in external_languages
    }

    with external_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            source_counts["total_rows"] += 1
            language = row.get("language")
            source_counts_by_language[str(language)] += 1
            if language not in quotas:
                filtered["unsupported_language_rows"] += 1
                continue
            text = row.get("normalized_text")
            if not isinstance(text, str) or not text.strip():
                filtered["empty_text_rows"] += 1
                continue
            text_hash = sha256_text(text)
            if text_hash in play_text_hashes:
                filtered["play_overlap_rows"] += 1
                if text_hash in split_text_hash_sets["train"]:
                    filtered["play_train_overlap_rows"] += 1
                if text_hash in split_text_hash_sets["validation"]:
                    filtered["play_validation_overlap_rows"] += 1
                if text_hash in split_text_hash_sets["test"]:
                    filtered["play_test_overlap_rows"] += 1
                continue
            eligible_by_language[language] += 1
            record_id = str(row.get("record_id"))
            record = {
                "record_id": record_id,
                "language": language,
                "text": text,
                "text_sha256": text_hash,
                "char_len": len(text),
                "source_dataset": row.get("source_dataset"),
                "source_revision": row.get("source_revision"),
                "source_split": row.get("source_split"),
                "source_id": row.get("source_id"),
                "task": row.get("task"),
            }
            existing = candidates[language].get(text_hash)
            if existing is None or (
                record["record_id"],
                str(record["source_dataset"]),
            ) < (
                existing["record_id"],
                str(existing["source_dataset"]),
            ):
                candidates[language][text_hash] = record

    unique_counts = {lang: len(candidates[lang]) for lang in external_languages}
    selected_records: list[dict[str, Any]] = []
    selected_by_language: dict[str, list[dict[str, Any]]] = {}
    for language in sorted(external_languages):
        quota = quotas[language]
        pool_lang = list(candidates[language].values())
        if len(pool_lang) < quota:
            raise RuntimeError(f"not enough eligible external texts for {language}: {len(pool_lang)} < {quota}")
        ranked = sorted(
            pool_lang,
            key=lambda rec: (
                hashlib.sha256(
                    f"{seed}:{language}:{rec['record_id']}:{rec['text_sha256']}".encode("utf-8")
                ).hexdigest(),
                rec["record_id"],
            ),
        )
        chosen = ranked[:quota]
        chosen.sort(key=lambda rec: (rec["record_id"], rec["text_sha256"]))
        selected_by_language[language] = chosen
        selected_records.extend(chosen)

    selected_records.sort(key=lambda rec: (rec["language"], rec["record_id"], rec["text_sha256"]))
    selected_text_hashes = [rec["text_sha256"] for rec in selected_records]
    selected_ids = [rec["record_id"] for rec in selected_records]
    selected_sets_by_language = {
        language: {rec["text_sha256"] for rec in selected_by_language[language]}
        for language in external_languages
    }
    external_selected_text_hashes = set(selected_text_hashes)

    external_guard = {
        "selected_play_train_overlap": len(external_selected_text_hashes & split_text_hash_sets["train"]),
        "selected_play_validation_overlap": len(
            external_selected_text_hashes & split_text_hash_sets["validation"]
        ),
        "selected_play_test_overlap": len(external_selected_text_hashes & split_text_hash_sets["test"]),
        "selected_unique_text_hashes": len(external_selected_text_hashes),
    }
    if any(
        external_guard[key] != 0
        for key in (
            "selected_play_train_overlap",
            "selected_play_validation_overlap",
            "selected_play_test_overlap",
        )
    ):
        raise RuntimeError(f"external selection overlaps Play data: {external_guard}")

    selected_by_source_dataset = Counter(
        str(rec["source_dataset"]) for rec in selected_records
    )
    selected_by_source_task = Counter(str(rec["task"]) for rec in selected_records)

    public_external_records = [
        {
            "record_id": rec["record_id"],
            "language": rec["language"],
            "text_sha256": rec["text_sha256"],
            "char_len": rec["char_len"],
            "source_dataset": rec["source_dataset"],
            "source_revision": rec["source_revision"],
            "source_split": rec["source_split"],
            "source_id": rec["source_id"],
            "task": rec["task"],
        }
        for rec in selected_records
    ]

    external_train_texts = [rec["text"] for rec in selected_records]
    train_ids = split_ids["train"]
    train_texts = split_texts["train"] + external_train_texts
    val_ids = split_ids["validation"]
    val_texts = split_texts["validation"]

    if len(train_texts) != len(train_ids) + len(external_train_texts):
        raise RuntimeError("unexpected training text count")
    if len(val_texts) != len(val_ids):
        raise RuntimeError("unexpected validation text count")

    train_id_set = set(train_ids)
    val_id_set = set(val_ids)
    test_id_set = set(split_ids["test"])
    split_ids_disjoint = not (
        (train_id_set & val_id_set) or (train_id_set & test_id_set) or (val_id_set & test_id_set)
    )
    test_rows_in_train_dataset = len(train_id_set & test_id_set)
    test_rows_in_validation_dataset = len(val_id_set & test_id_set)
    test_texts_in_train_examples = len(
        set(sha256_text(text) for text in train_texts) & split_text_hash_sets["test"]
    )
    test_texts_in_validation_examples = len(
        set(sha256_text(text) for text in val_texts) & split_text_hash_sets["test"]
    )

    leakage_guards = {
        "split_ids_disjoint": split_ids_disjoint,
        "split_exact_text_hashes_disjoint": not any(text_overlap.values()),
        "test_rows_in_train_dataset": test_rows_in_train_dataset,
        "test_rows_in_validation_dataset": test_rows_in_validation_dataset,
        "test_text_hashes_in_train_examples": test_texts_in_train_examples,
        "test_text_hashes_in_validation_examples": test_texts_in_validation_examples,
        "external_selected_play_train_overlap": external_guard["selected_play_train_overlap"],
        "external_selected_play_validation_overlap": external_guard[
            "selected_play_validation_overlap"
        ],
        "external_selected_play_test_overlap": external_guard["selected_play_test_overlap"],
        "external_selected_unique_text_hashes": external_guard["selected_unique_text_hashes"],
        "test_rows_used_for_training_or_validation": 0,
        "test_text_hashes_used_for_leakage_guard_only": True,
    }
    if (
        not split_ids_disjoint
        or test_rows_in_train_dataset
        or test_rows_in_validation_dataset
        or test_texts_in_train_examples
        or test_texts_in_validation_examples
    ):
        raise RuntimeError(f"leakage guard failed: {leakage_guards}")

    summary = {
        "split_version": split_version,
        "split_counts": {name: len(split_ids[name]) for name in split_names},
        "play_ids_sha256": {name: sha256_lines(split_ids[name]) for name in split_names},
        "play_text_hashes_sha256": {
            name: sha256_lines(split_text_hash_lists[name]) for name in split_names
        },
        "pairwise_id_overlap": id_overlap,
        "pairwise_text_overlap": text_overlap,
        "leakage_guards": leakage_guards,
        "external": {
            "source_rows_total": source_counts["total_rows"],
            "source_rows_by_language": dict(sorted(source_counts_by_language.items())),
            "filtering": dict(sorted(filtered.items())),
            "eligible_rows_by_language": dict(sorted(eligible_by_language.items())),
            "unique_candidates_by_language": dict(sorted(unique_counts.items())),
            "deduplicated_rows_by_language": {
                lang: eligible_by_language[lang] - unique_counts[lang]
                for lang in external_languages
            },
            "seed": seed,
            "quotas": quotas,
            "sample_method": "sha256_rank(seed,language,record_id,text_sha256)",
            "selected_count": len(selected_records),
            "selected_by_language": {
                lang: len(selected_by_language.get(lang, [])) for lang in external_languages
            },
            "selected_by_source_dataset": dict(sorted(selected_by_source_dataset.items())),
            "selected_by_source_task": dict(sorted(selected_by_source_task.items())),
            "selected_ids_sha256": sha256_lines(selected_ids),
            "selected_text_hashes_sha256": sha256_lines(selected_text_hashes),
            "selected_sample_sha256": sha256_lines(
                [
                    f"{rec['language']}:{rec['record_id']}:{rec['text_sha256']}"
                    for rec in selected_records
                ]
            ),
            "selected_language_text_hash_sha256": {
                lang: sha256_lines(sorted(language_hashes))
                for lang, language_hashes in selected_sets_by_language.items()
            },
        },
        "train_pool": {
            "play_train": len(split_ids["train"]),
            "external": len(external_train_texts),
            "total": len(train_texts),
        },
        "validation_examples": len(val_texts),
        "test_examples_used": 0,
    }

    return {
        "summary": summary,
        "train_ids": train_ids,
        "train_texts": train_texts,
        "validation_ids": val_ids,
        "validation_texts": val_texts,
        "external_public_records": public_external_records,
    }


def tokenize_texts(
    tokenizer,
    texts: list[str],
    max_length: int,
) -> tuple[list[dict[str, list[int]]], dict[str, Any]]:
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
        return_special_tokens_mask=True,
    )
    examples = [
        {
            "input_ids": list(encoded["input_ids"][index]),
            "attention_mask": list(encoded["attention_mask"][index]),
            "special_tokens_mask": list(encoded["special_tokens_mask"][index]),
        }
        for index in range(len(texts))
    ]
    truncated_lengths = [len(example["input_ids"]) for example in examples]
    stats = {
        "examples": len(examples),
        "max_length": max_length,
        "truncated_examples": sum(1 for length in untruncated_lengths if length > max_length),
        "max_untruncated_tokens": max(untruncated_lengths) if untruncated_lengths else 0,
        "mean_truncated_tokens": (
            sum(truncated_lengths) / len(truncated_lengths) if truncated_lengths else 0.0
        ),
        "total_truncated_tokens": sum(truncated_lengths),
        "max_truncated_tokens": max(truncated_lengths) if truncated_lengths else 0,
        "min_truncated_tokens": min(truncated_lengths) if truncated_lengths else 0,
    }
    return examples, stats


def batch_mask_digest(batches: list[dict[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for index, batch in enumerate(batches):
        digest.update(f"batch:{index}|".encode("utf-8"))
        for key in sorted(batch):
            tensor = batch[key].detach().cpu().contiguous()
            digest.update(
                f"{key}:{tuple(tensor.shape)}:{tensor.dtype}|".encode("utf-8")
            )
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def combined_mask_digest(per_seed: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for seed in sorted(per_seed, key=lambda value: int(value)):
        digest.update(f"seed:{seed}:{per_seed[str(seed)]['sha256']}\n".encode("utf-8"))
    return digest.hexdigest()


def build_fixed_validation_masks(
    cfg: dict[str, Any],
    tokenizer,
    validation_ids: list[str],
    validation_examples: list[dict[str, list[int]]],
    masks_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    evaluation_cfg = cfg["evaluation"]
    seeds = [int(seed) for seed in evaluation_cfg["masking_seeds"]]
    batch_size = int(evaluation_cfg["batch_size"])
    mlm_probability = float(evaluation_cfg["mlm_probability"])
    max_length = int(cfg["tokenization"]["max_length"])
    order = evaluation_cfg["order"]
    if order != "token_length_then_review_id":
        raise RuntimeError(f"unsupported validation ordering: {order}")

    ordered_indices = sorted(
        range(len(validation_ids)),
        key=lambda index: (len(validation_examples[index]["input_ids"]), validation_ids[index]),
    )
    ordered_examples = [validation_examples[index] for index in ordered_indices]
    ordered_ids = [validation_ids[index] for index in ordered_indices]

    masks_by_seed: dict[str, list[dict[str, torch.Tensor]]] = {}
    per_seed: dict[str, Any] = {}
    for seed in seeds:
        collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=mlm_probability,
            seed=seed,
        )
        batches: list[dict[str, torch.Tensor]] = []
        for start in range(0, len(ordered_examples), batch_size):
            batch = collator(ordered_examples[start : start + batch_size])
            clean_batch = {
                key: value.detach().to("cpu").clone()
                for key, value in batch.items()
                if key in ("input_ids", "attention_mask", "labels")
            }
            batches.append(clean_batch)
        digest = batch_mask_digest(batches)
        masked_tokens = sum(int((batch["labels"] != -100).sum().item()) for batch in batches)
        non_pad_tokens = sum(int(batch["attention_mask"].sum().item()) for batch in batches)
        empty_mask_batches = sum(
            1 for batch in batches if int((batch["labels"] != -100).sum().item()) == 0
        )
        masks_by_seed[str(seed)] = batches
        per_seed[str(seed)] = {
            "seed": seed,
            "sha256": digest,
            "batches": len(batches),
            "examples": sum(int(batch["labels"].shape[0]) for batch in batches),
            "masked_tokens": masked_tokens,
            "non_pad_tokens": non_pad_tokens,
            "masked_fraction_non_pad": (
                masked_tokens / non_pad_tokens if non_pad_tokens else 0.0
            ),
            "empty_mask_batches": empty_mask_batches,
        }

    combined = combined_mask_digest(per_seed)
    payload = {
        "seeds": seeds,
        "masks": masks_by_seed,
        "metadata": {
            "batch_size": batch_size,
            "mlm_probability": mlm_probability,
            "max_length": max_length,
            "examples": len(ordered_examples),
            "order": order,
            "order_ids_sha256": sha256_lines(ordered_ids),
        },
    }
    masks_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, masks_path)

    manifest = {
        "seeds": seeds,
        "batch_size": batch_size,
        "mlm_probability": mlm_probability,
        "max_length": max_length,
        "examples": len(ordered_examples),
        "order": order,
        "order_ids_sha256": sha256_lines(ordered_ids),
        "per_seed": per_seed,
        "combined_sha256": combined,
        "masks_file": file_record(masks_path),
    }
    write_json(manifest_path, manifest)
    return manifest


def load_fixed_validation_masks(masks_path: Path) -> dict[int, list[dict[str, torch.Tensor]]]:
    payload = torch.load(masks_path, map_location="cpu", weights_only=True)
    return {int(seed): batches for seed, batches in payload["masks"].items()}


def safe_perplexity(loss: float) -> float:
    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")


def evaluate_on_masks(model, masks: dict[int, list[dict[str, torch.Tensor]]]) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    per_seed: dict[str, Any] = {}
    weighted_loss_sum = 0.0
    weighted_tokens = 0
    try:
        for seed in sorted(masks):
            loss_sum = 0.0
            masked_tokens = 0
            non_pad_tokens = 0
            batches_used = 0
            empty_mask_batches = 0
            for batch in masks[seed]:
                labels = batch["labels"]
                count = int((labels != -100).sum().item())
                if count == 0:
                    empty_mask_batches += 1
                    continue
                with torch.no_grad():
                    outputs = model(**batch)
                loss_value = float(outputs.loss.detach().cpu().item())
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"non-finite evaluation loss at seed {seed}")
                loss_sum += loss_value * count
                masked_tokens += count
                non_pad_tokens += int(batch["attention_mask"].sum().item())
                batches_used += 1
                del outputs
            if masked_tokens == 0:
                raise RuntimeError(f"no masked tokens for validation seed {seed}")
            seed_loss = loss_sum / masked_tokens
            per_seed[str(seed)] = {
                "seed": seed,
                "loss": seed_loss,
                "perplexity": safe_perplexity(seed_loss),
                "masked_tokens": masked_tokens,
                "non_pad_tokens": non_pad_tokens,
                "batches": batches_used,
                "empty_mask_batches": empty_mask_batches,
            }
            weighted_loss_sum += loss_sum
            weighted_tokens += masked_tokens
    finally:
        model.train(was_training)

    seed_losses = [per_seed[str(seed)]["loss"] for seed in sorted(masks, key=int)]
    mean_loss = sum(seed_losses) / len(seed_losses)
    return {
        "per_seed": per_seed,
        "mean_loss": mean_loss,
        "mean_perplexity": safe_perplexity(mean_loss),
        "token_weighted_loss": weighted_loss_sum / weighted_tokens,
        "token_weighted_perplexity": safe_perplexity(weighted_loss_sum / weighted_tokens),
        "masked_tokens": weighted_tokens,
        "seeds": sorted(masks, key=int),
    }


def evaluate_metrics(model, masks: dict[int, list[dict[str, torch.Tensor]]], mask_manifest: dict[str, Any]) -> dict[str, Any]:
    result = evaluate_on_masks(model, masks)
    result["mask_combined_sha256"] = mask_manifest["combined_sha256"]
    result["masked_tokens"] = result["masked_tokens"]
    return result


class ListDataset(Dataset):
    def __init__(self, examples: list[dict[str, Any]]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.examples[index]


class FixedMaskTrainer(Trainer):
    def __init__(self, *args, fixed_masks, **kwargs):
        self.fixed_masks = fixed_masks
        self.eval_details: list[dict[str, Any]] = []
        super().__init__(*args, **kwargs)

    def training_step(self, model, inputs, num_items_in_batch=None):
        return super().training_step(model, inputs, num_items_in_batch=None)

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ) -> dict[str, float]:
        current_step = int(self.state.global_step)
        if self.eval_details and self.eval_details[-1]["step"] == current_step:
            last = self.eval_details[-1]
            return {
                f"{metric_key_prefix}_loss": last["eval_loss"],
                f"{metric_key_prefix}_perplexity": last["eval_perplexity"],
            }
        was_training = self.model.training
        try:
            result = evaluate_on_masks(self.model, self.fixed_masks)
        finally:
            self.model.train(was_training)
        self.eval_details.append(
            {
                "step": int(self.state.global_step),
                "eval_loss": result["mean_loss"],
                "eval_perplexity": result["mean_perplexity"],
                "per_seed": result["per_seed"],
            }
        )
        metrics = {
            f"{metric_key_prefix}_loss": result["mean_loss"],
            f"{metric_key_prefix}_perplexity": result["mean_perplexity"],
        }
        self.log(metrics)
        return metrics


def inspect_tensorboard(tensorboard_dir: Path) -> dict[str, Any]:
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

    train_loss_tag = "train/loss"
    eval_loss_tag = "eval/loss"
    info = {
        "directory": rel_path(tensorboard_dir),
        "event_files": [file_record(path) for path in event_files],
        "scalar_tags": scalar_tags,
        "scalar_counts": scalar_counts,
        "scalar_steps": scalar_steps,
        "has_train_loss": scalar_counts.get(train_loss_tag, 0) > 0,
        "has_eval_loss": scalar_counts.get(eval_loss_tag, 0) > 0,
        "train_loss_events": scalar_counts.get(train_loss_tag, 0),
        "eval_loss_events": scalar_counts.get(eval_loss_tag, 0),
    }
    if not info["has_train_loss"] or not info["has_eval_loss"]:
        raise RuntimeError(f"missing train/eval loss in TensorBoard scalars: {scalar_tags}")
    return info


def smoke_test_checkpoint(
    checkpoint_dir: Path,
    cfg: dict[str, Any],
    reference_model=None,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir), local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(str(checkpoint_dir), local_files_only=True)
    model.eval()
    smoke_cfg = cfg["smoke_test"]
    max_length = int(smoke_cfg["max_length"])
    texts = list(smoke_cfg["texts"])
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    with torch.no_grad():
        reloaded_logits = model(**encoded).logits.detach().cpu()
        reference_logits = (
            reference_model(**encoded).logits.detach().cpu() if reference_model is not None else None
        )
    diff = (
        float((reloaded_logits - reference_logits).abs().max().item())
        if reference_logits is not None
        else None
    )
    info = {
        "checkpoint": rel_path(checkpoint_dir),
        "max_length": max_length,
        "texts": texts,
        "input_shape": list(encoded["input_ids"].shape),
        "logits_shape": list(reloaded_logits.shape),
        "vocab_dim": int(reloaded_logits.shape[-1]),
        "dtype": str(reloaded_logits.dtype),
        "all_finite": bool(torch.isfinite(reloaded_logits).all().item()),
        "max_abs_diff_vs_in_memory": diff,
        "tokenizer_vocab_size": len(tokenizer),
        "config_vocab_size": int(model.config.vocab_size),
    }
    if info["vocab_dim"] != int(cfg["model"]["expected_vocab_size"]):
        raise RuntimeError(f"unexpected smoke vocab dimension: {info['vocab_dim']}")
    if not info["all_finite"]:
        raise RuntimeError("smoke logits are not finite")
    if reference_logits is not None and (diff is None or diff > 1e-4):
        raise RuntimeError(f"reloaded checkpoint logits differ too much: {diff}")
    return info


def check_environment(cfg: dict[str, Any]) -> None:
    expected_vocab = int(cfg["model"]["expected_vocab_size"])
    if expected_vocab != 70298:
        raise RuntimeError(f"unexpected expected_vocab_size: {expected_vocab}")
    model_dir = cfg_path(cfg, "paths", "model_dir")
    model_file = model_dir / "model.safetensors"
    tokenizer_file = model_dir / "tokenizer.json"
    if not model_file.exists() or not tokenizer_file.exists():
        raise RuntimeError(f"missing resized checkpoint files under {model_dir}")
    model_hash = sha256_file(model_file)
    tokenizer_hash = sha256_file(tokenizer_file)
    if model_hash != cfg["model"]["expected_model_sha256"]:
        raise RuntimeError(f"source model hash mismatch: {model_hash}")
    if tokenizer_hash != cfg["model"]["expected_tokenizer_json_sha256"]:
        raise RuntimeError(f"source tokenizer hash mismatch: {tokenizer_hash}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if len(tokenizer) != expected_vocab:
        raise RuntimeError(f"tokenizer length {len(tokenizer)} != {expected_vocab}")


def run_command(cfg: dict[str, Any], overwrite: bool) -> None:
    torch.set_num_threads(int(cfg["runtime"]["num_threads"]))
    check_environment(cfg)

    output_dir = cfg_path(cfg, "paths", "output_dir")
    runs_dir = cfg_path(cfg, "paths", "runs_dir")
    tensorboard_dir = cfg_path(cfg, "paths", "tensorboard_dir")
    checkpoint_dir = cfg_path(cfg, "paths", "checkpoint_dir")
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

    started_at = utc_now()
    inputs_before = snapshot_inputs(cfg)
    timing: dict[str, float] = {}

    data = load_training_inputs(cfg)
    data_summary = data["summary"]
    external_sample_path = runs_dir / "external_sample.jsonl"
    write_jsonl(external_sample_path, data["external_public_records"])
    data_manifest_path = runs_dir / "data_manifest.json"
    write_json(
        data_manifest_path,
        {
            "summary": data_summary,
            "selected_external_records": data["external_public_records"],
        },
    )
    print(
        json.dumps(
            {
                "stage": "data",
                "train_pool": data_summary["train_pool"],
                "validation": data_summary["validation_examples"],
                "external_selected": data_summary["external"]["selected_count"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    model_dir = cfg_path(cfg, "paths", "model_dir")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(str(model_dir), local_files_only=True)
    model.to(cfg["model"]["device"])
    model.eval()
    model_dtype = next(model.parameters()).dtype

    max_length = int(cfg["tokenization"]["max_length"])
    token_start = time.perf_counter()
    train_examples, train_token_stats = tokenize_texts(
        tokenizer, data["train_texts"], max_length
    )
    validation_examples, validation_token_stats = tokenize_texts(
        tokenizer, data["validation_texts"], max_length
    )
    timing["tokenization_seconds"] = time.perf_counter() - token_start
    if len(train_examples) != data_summary["train_pool"]["total"]:
        raise RuntimeError("training example count mismatch")
    if len(validation_examples) != data_summary["validation_examples"]:
        raise RuntimeError("validation example count mismatch")

    masks_path = runs_dir / cfg["evaluation"]["mask_file_name"]
    masks_manifest_path = runs_dir / cfg["evaluation"]["manifest_file_name"]
    mask_start = time.perf_counter()
    mask_manifest = build_fixed_validation_masks(
        cfg,
        tokenizer,
        data["validation_ids"],
        validation_examples,
        masks_path,
        masks_manifest_path,
    )
    timing["fixed_mask_build_seconds"] = time.perf_counter() - mask_start
    masks = load_fixed_validation_masks(masks_path)
    loaded_digest = combined_mask_digest(
        {
            str(seed): {"sha256": batch_mask_digest(batches)}
            for seed, batches in masks.items()
        }
    )
    if loaded_digest != mask_manifest["combined_sha256"]:
        raise RuntimeError("fixed validation masks failed reload digest check")

    baseline_start = time.perf_counter()
    baseline = evaluate_metrics(model, masks, mask_manifest)
    timing["baseline_eval_seconds"] = time.perf_counter() - baseline_start
    baseline_path = runs_dir / "baseline_metrics.json"
    write_json(baseline_path, baseline)
    print(
        json.dumps(
            {
                "stage": "baseline",
                "mean_loss": baseline["mean_loss"],
                "mean_perplexity": baseline["mean_perplexity"],
                "per_seed_loss": {
                    seed: values["loss"] for seed, values in baseline["per_seed"].items()
                },
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    os.environ["TENSORBOARD_LOGGING_DIR"] = str(tensorboard_dir)
    training_cfg = cfg["training"]
    max_steps = int(training_cfg["max_steps"])
    warmup_ratio = float(training_cfg["warmup_ratio"])
    warmup_steps = int(round(max_steps * warmup_ratio))
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        max_steps=max_steps,
        num_train_epochs=1,
        per_device_train_batch_size=int(training_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(training_cfg["gradient_accumulation_steps"]),
        learning_rate=float(training_cfg["learning_rate"]),
        warmup_steps=warmup_steps,
        lr_scheduler_type=training_cfg["lr_scheduler_type"],
        weight_decay=float(training_cfg["weight_decay"]),
        max_grad_norm=float(training_cfg["max_grad_norm"]),
        optim=training_cfg["optim"],
        seed=int(training_cfg["seed"]),
        data_seed=int(training_cfg["data_seed"]),
        use_cpu=True,
        eval_strategy="steps",
        eval_steps=int(training_cfg["eval_steps"]),
        save_strategy="steps",
        save_steps=int(training_cfg["save_steps"]),
        save_total_limit=int(training_cfg["save_total_limit"]),
        save_only_model=bool(training_cfg["save_only_model"]),
        load_best_model_at_end=bool(training_cfg["load_best_model_at_end"]),
        metric_for_best_model=training_cfg["metric_for_best_model"],
        greater_is_better=bool(training_cfg["greater_is_better"]),
        logging_strategy="steps",
        logging_steps=int(training_cfg["logging_steps"]),
        logging_first_step=True,
        include_num_input_tokens_seen=training_cfg["include_num_input_tokens_seen"],
        report_to=list(training_cfg["report_to"]),
        run_name="t011_mlm",
        remove_unused_columns=False,
        dataloader_num_workers=int(training_cfg["dataloader_num_workers"]),
        dataloader_pin_memory=bool(training_cfg["dataloader_pin_memory"]),
        disable_tqdm=bool(training_cfg["disable_tqdm"]),
    )
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=float(cfg["evaluation"]["mlm_probability"]),
        seed=int(training_cfg["train_mask_seed"]),
    )
    trainer = FixedMaskTrainer(
        model=model,
        args=training_args,
        train_dataset=ListDataset(train_examples),
        eval_dataset=ListDataset(validation_examples),
        data_collator=data_collator,
        processing_class=tokenizer,
        fixed_masks=masks,
    )

    train_start = time.perf_counter()
    train_result = trainer.train()
    timing["train_seconds"] = time.perf_counter() - train_start

    training_log_path = runs_dir / "trainer_log_history.json"
    write_json(training_log_path, to_builtin(trainer.state.log_history))
    eval_details_path = runs_dir / "eval_details.json"
    write_json(eval_details_path, to_builtin(trainer.eval_details))

    masks_reloaded = load_fixed_validation_masks(masks_path)
    post_start = time.perf_counter()
    post_metrics = evaluate_metrics(trainer.model, masks_reloaded, mask_manifest)
    timing["post_eval_seconds"] = time.perf_counter() - post_start
    post_path = runs_dir / "post_adaptation_metrics.json"
    write_json(post_path, post_metrics)

    if mask_manifest["combined_sha256"] != baseline["mask_combined_sha256"]:
        raise RuntimeError("baseline mask digest mismatch")
    if mask_manifest["combined_sha256"] != post_metrics["mask_combined_sha256"]:
        raise RuntimeError("post-adaptation mask digest mismatch")
    if baseline["per_seed"].keys() != post_metrics["per_seed"].keys():
        raise RuntimeError("baseline/post seed keys differ")

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.eval()
    trainer.model.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))
    smoke = smoke_test_checkpoint(output_dir, cfg, reference_model=trainer.model)

    event_info = inspect_tensorboard(tensorboard_dir)

    inputs_after = snapshot_inputs(cfg)
    inputs_unchanged = verify_inputs_unchanged(inputs_before, inputs_after)
    if not inputs_unchanged:
        raise RuntimeError("protected input files changed during the run")

    checkpoint_files = directory_records(output_dir, exclude={"mlm_report.json"})
    checkpoint_total_bytes = sum(item["bytes"] for item in checkpoint_files)

    actual_steps = int(trainer.state.global_step)
    per_device_batch = int(training_args.per_device_train_batch_size)
    grad_accum = int(training_args.gradient_accumulation_steps)
    examples_per_step = per_device_batch * grad_accum
    pool_size = data_summary["train_pool"]["total"]
    expected_steps_per_epoch = math.ceil(pool_size / examples_per_step)
    full_pool_covered = actual_steps >= expected_steps_per_epoch
    actual_examples_processed = min(actual_steps * examples_per_step, pool_size)
    epochs_completed = actual_steps / expected_steps_per_epoch
    eval_history = [
        {
            "step": int(entry["step"]),
            "eval_loss": entry["eval_loss"],
            "eval_perplexity": entry["eval_perplexity"],
        }
        for entry in trainer.eval_details
    ]
    best_checkpoint_path = getattr(trainer.state, "best_model_checkpoint", None)
    train_result_metrics = to_builtin(train_result.metrics)

    per_seed_comparison = []
    for seed in sorted(int(value) for value in baseline["per_seed"]):
        key = str(seed)
        baseline_loss = baseline["per_seed"][key]["loss"]
        post_loss = post_metrics["per_seed"][key]["loss"]
        per_seed_comparison.append(
            {
                "seed": seed,
                "baseline_loss": baseline_loss,
                "adapted_loss": post_loss,
                "delta_loss": post_loss - baseline_loss,
                "baseline_perplexity": baseline["per_seed"][key]["perplexity"],
                "adapted_perplexity": post_metrics["per_seed"][key]["perplexity"],
                "delta_perplexity": post_metrics["per_seed"][key]["perplexity"]
                - baseline["per_seed"][key]["perplexity"],
            }
        )
    delta_loss = post_metrics["mean_loss"] - baseline["mean_loss"]
    improved = bool(post_metrics["mean_loss"] < baseline["mean_loss"])
    improved_all_seeds = all(item["delta_loss"] < 0 for item in per_seed_comparison)
    relative_change = (
        (delta_loss / baseline["mean_loss"]) * 100.0 if baseline["mean_loss"] else None
    )

    report = {
        "report_version": "t011_mlm_report_v1",
        "task": "TASK 011",
        "status": "completed",
        "experiment": "AfriBERTa MLM adaptation (Step 7)",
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
            "revision": cfg["model"]["revision"],
            "model_dir": rel_path(model_dir),
            "expected_vocab_size": int(cfg["model"]["expected_vocab_size"]),
            "tokenizer_vocab_size": len(tokenizer),
            "model_class": trainer.model.__class__.__name__,
            "model_dtype": str(model_dtype),
            "model_num_parameters": sum(p.numel() for p in trainer.model.parameters()),
        },
        "data": data_summary,
        "tokenization": {
            "max_length": max_length,
            "train": train_token_stats,
            "validation": validation_token_stats,
        },
        "masking": mask_manifest,
        "training": {
            "max_steps_config": int(training_cfg["max_steps"]),
            "actual_steps": actual_steps,
            "per_device_train_batch_size": per_device_batch,
            "gradient_accumulation_steps": grad_accum,
            "examples_per_optimizer_step": examples_per_step,
            "examples_processed": actual_examples_processed,
            "training_pool_size": pool_size,
            "expected_steps_per_epoch": expected_steps_per_epoch,
            "epochs_completed": epochs_completed,
            "full_pool_covered": full_pool_covered,
            "pool_fraction_processed": actual_examples_processed / pool_size,
            "num_input_tokens_seen_non_padding": int(
                getattr(trainer.state, "num_input_tokens_seen", 0)
            ),
            "max_length": max_length,
            "learning_rate": float(training_cfg["learning_rate"]),
            "warmup_ratio": float(training_cfg["warmup_ratio"]),
            "warmup_steps": warmup_steps,
            "lr_scheduler_type": training_cfg["lr_scheduler_type"],
            "weight_decay": float(training_cfg["weight_decay"]),
            "max_grad_norm": float(training_cfg["max_grad_norm"]),
            "optim": training_cfg["optim"],
            "seed": int(training_cfg["seed"]),
            "data_seed": int(training_cfg["data_seed"]),
            "train_mask_seed": int(training_cfg["train_mask_seed"]),
            "eval_steps": int(training_cfg["eval_steps"]),
            "save_steps": int(training_cfg["save_steps"]),
            "device": str(trainer.args.device),
            "runtime_seconds": float(
                train_result_metrics.get("train_runtime", timing["train_seconds"])
            ),
            "steps_per_second": train_result_metrics.get("train_steps_per_second"),
            "samples_per_second": train_result_metrics.get("train_samples_per_second"),
            "train_loss": train_result_metrics.get("train_loss"),
            "train_results_metrics": train_result_metrics,
            "timing": timing,
            "pool_vs_processed_note": (
                f"This run covers the full {pool_size}-text pool across {actual_steps} optimizer steps "
                f"({epochs_completed:.3f} estimated epochs at {examples_per_step} examples/step, "
                f"with a partial final batch); unique examples processed are capped at {pool_size}."
                if full_pool_covered
                else f"This bounded run processes {actual_examples_processed} of {pool_size} pool texts "
                f"({actual_steps} optimizer steps x {examples_per_step} examples/step); "
                "it does not traverse the full pool."
            ),
        },
        "tensorboard": event_info,
        "model_selection": {
            "criterion": "mean fixed-mask validation loss across seeds 42, 43, 44",
            "metric_for_best_model": training_cfg["metric_for_best_model"],
            "greater_is_better": bool(training_cfg["greater_is_better"]),
            "best_metric": to_builtin(getattr(trainer.state, "best_metric", None)),
            "best_global_step": to_builtin(getattr(trainer.state, "best_global_step", None)),
            "best_model_checkpoint": rel_path(Path(best_checkpoint_path))
            if best_checkpoint_path
            else None,
            "eval_history": eval_history,
            "use_test_data": False,
        },
        "metrics": {
            "baseline": baseline,
            "post_adaptation": post_metrics,
        },
        "baseline_vs_adapted": {
            "same_masks_verified": True,
            "mask_combined_sha256": mask_manifest["combined_sha256"],
            "baseline_mean_loss": baseline["mean_loss"],
            "adapted_mean_loss": post_metrics["mean_loss"],
            "delta_loss": delta_loss,
            "relative_loss_change_percent": relative_change,
            "baseline_mean_perplexity": baseline["mean_perplexity"],
            "adapted_mean_perplexity": post_metrics["mean_perplexity"],
            "delta_perplexity": post_metrics["mean_perplexity"] - baseline["mean_perplexity"],
            "improved_validation_loss": improved,
            "improved_all_seeds": improved_all_seeds,
            "per_seed": per_seed_comparison,
        },
        "checkpoint": {
            "directory": rel_path(output_dir),
            "files": checkpoint_files,
            "total_bytes": checkpoint_total_bytes,
        },
        "smoke_test": smoke,
        "artifacts": {
            "external_sample": file_record(external_sample_path),
            "data_manifest": file_record(data_manifest_path),
            "fixed_validation_masks_manifest": file_record(masks_manifest_path),
            "fixed_validation_masks": file_record(masks_path),
            "baseline_metrics": file_record(baseline_path),
            "post_adaptation_metrics": file_record(post_path),
            "trainer_log_history": file_record(training_log_path),
            "eval_details": file_record(eval_details_path),
        },
        "limitations": [
            (
                f"This is a single-pass CPU MLM experiment over all {pool_size} texts (one epoch); "
                "it is not a hyperparameter search or multi-epoch training."
                if full_pool_covered
                else f"This is a bounded CPU MLM experiment: only {actual_examples_processed} of "
                f"{pool_size} training-pool texts were processed."
            ),
            "Validation uses only the 463 Play validation reviews with three deterministic masking seeds; results may vary with more seeds or other data splits.",
            "The external sample is auxiliary Amharic/Oromo social/benchmark text, not ABSA-labeled, and may have domain mismatch with app reviews.",
            "Truncation is capped at max_length tokens; longer reviews and external texts are truncated for this experiment.",
            "The TASK 009 tokenizer extension was selected before the TASK 010A split; that mild transductive caveat remains.",
            "No frozen test split, ABSA classification heads, ABSA evaluation, confusion matrix, or Gradio demo is included in TASK 011.",
            "No W&B logging was configured; TensorBoard is the only configured tracking integration.",
        ],
    }

    report_path = output_dir / "mlm_report.json"
    write_json(report_path, report)
    runs_report_path = runs_dir / "mlm_report.json"
    shutil.copyfile(report_path, runs_report_path)

    summary = {
        "status": "completed",
        "output_dir": rel_path(output_dir),
        "report": rel_path(report_path),
        "baseline_mean_loss": baseline["mean_loss"],
        "adapted_mean_loss": post_metrics["mean_loss"],
        "improved_validation_loss": improved,
        "examples_processed": actual_examples_processed,
        "training_pool_size": pool_size,
        "full_pool_covered": full_pool_covered,
        "epochs_completed": epochs_completed,
        "runtime_seconds": report["training"]["runtime_seconds"],
        "report_sha256": sha256_file(report_path),
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def validate_command(cfg: dict[str, Any]) -> None:
    torch.set_num_threads(int(cfg["runtime"]["num_threads"]))
    output_dir = cfg_path(cfg, "paths", "output_dir")
    runs_dir = cfg_path(cfg, "paths", "runs_dir")
    tensorboard_dir = cfg_path(cfg, "paths", "tensorboard_dir")
    report_path = output_dir / "mlm_report.json"
    runs_report_path = runs_dir / "mlm_report.json"
    checks: dict[str, bool] = {}
    failures: list[str] = []

    def check(name: str, condition: bool) -> None:
        checks[name] = bool(condition)
        if not condition:
            failures.append(name)

    check("report_exists", report_path.exists())
    if not report_path.exists():
        print(json.dumps({"passed": False, "checks": checks, "failures": failures}, indent=2))
        raise SystemExit(1)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    check("runs_report_matches", runs_report_path.exists() and report_path.read_bytes() == runs_report_path.read_bytes())
    check("report_status_completed", report.get("status") == "completed")
    check("report_task_t011", report.get("task") == "TASK 011")

    inputs_after = snapshot_inputs(cfg)
    check("inputs_match_report", inputs_after == report.get("inputs"))
    check("inputs_unchanged_during_run", bool(report.get("inputs_unchanged_during_run")))

    data = load_training_inputs(cfg)
    check("data_summary_matches", data["summary"] == report.get("data"))
    external_guard = data["summary"]["leakage_guards"]
    check("split_ids_disjoint", bool(external_guard["split_ids_disjoint"]))
    check("split_texts_disjoint", bool(external_guard["split_exact_text_hashes_disjoint"]))
    check("zero_test_rows_train", external_guard["test_rows_in_train_dataset"] == 0)
    check("zero_test_rows_validation", external_guard["test_rows_in_validation_dataset"] == 0)
    check("zero_test_texts_train", external_guard["test_text_hashes_in_train_examples"] == 0)
    check("zero_test_texts_validation", external_guard["test_text_hashes_in_validation_examples"] == 0)
    check("external_test_overlap_zero", external_guard["external_selected_play_test_overlap"] == 0)
    check("external_validation_overlap_zero", external_guard["external_selected_play_validation_overlap"] == 0)
    check("train_pool_total_6161", data["summary"]["train_pool"]["total"] == 6161)
    check("play_train_2161", data["summary"]["train_pool"]["play_train"] == 2161)
    check("external_4000", data["summary"]["train_pool"]["external"] == 4000)
    check("validation_463", data["summary"]["validation_examples"] == 463)

    external_sample_path = runs_dir / "external_sample.jsonl"
    external_rows = []
    if external_sample_path.exists():
        with external_sample_path.open(encoding="utf-8") as handle:
            external_rows = [json.loads(line) for line in handle]
    check("external_sample_file_exists", external_sample_path.exists())
    check("external_sample_count", len(external_rows) == 4000)
    if len(external_rows) == 4000:
        check(
            "external_sample_ids_sha256",
            sha256_lines([str(row["record_id"]) for row in external_rows])
            == report["data"]["external"]["selected_ids_sha256"],
        )
        check(
            "external_sample_text_sha256",
            sha256_lines([str(row["text_sha256"]) for row in external_rows])
            == report["data"]["external"]["selected_text_hashes_sha256"],
        )
        check(
            "external_sample_language_counts",
            dict(Counter(str(row["language"]) for row in external_rows)) == {"am": 2000, "om": 2000},
        )

    expected_artifact_names = [
        ("external_sample", external_sample_path),
        ("data_manifest", runs_dir / "data_manifest.json"),
        ("fixed_validation_masks_manifest", runs_dir / cfg["evaluation"]["manifest_file_name"]),
        ("fixed_validation_masks", runs_dir / cfg["evaluation"]["mask_file_name"]),
        ("baseline_metrics", runs_dir / "baseline_metrics.json"),
        ("post_adaptation_metrics", runs_dir / "post_adaptation_metrics.json"),
        ("trainer_log_history", runs_dir / "trainer_log_history.json"),
        ("eval_details", runs_dir / "eval_details.json"),
    ]
    for name, path in expected_artifact_names:
        exists = path.exists()
        check(f"artifact_exists_{name}", exists)
        if exists:
            check(f"artifact_record_{name}", file_record(path) == report["artifacts"][name])

    masks_path = runs_dir / cfg["evaluation"]["mask_file_name"]
    masks_manifest_path = runs_dir / cfg["evaluation"]["manifest_file_name"]
    mask_manifest = json.loads(masks_manifest_path.read_text(encoding="utf-8"))
    check("mask_manifest_matches_report", mask_manifest == report["masking"])
    masks = load_fixed_validation_masks(masks_path)
    recomputed_mask_digest = combined_mask_digest(
        {str(seed): {"sha256": batch_mask_digest(batches)} for seed, batches in masks.items()}
    )
    check("mask_combined_sha256", recomputed_mask_digest == mask_manifest["combined_sha256"])
    expected_seeds = sorted(int(seed) for seed in cfg["evaluation"]["masking_seeds"])
    check("mask_seeds", sorted(int(seed) for seed in masks) == expected_seeds)
    check("required_mask_seeds_42_43_44", expected_seeds == [42, 43, 44])
    check("mask_examples_463", mask_manifest["examples"] == 463)
    check(
        "mask_batches_cover_validation",
        all(
            values["examples"] == 463
            for values in mask_manifest["per_seed"].values()
        ),
    )

    baseline = report["metrics"]["baseline"]
    post = report["metrics"]["post_adaptation"]
    check("baseline_mask_hash", baseline["mask_combined_sha256"] == mask_manifest["combined_sha256"])
    check("post_mask_hash", post["mask_combined_sha256"] == mask_manifest["combined_sha256"])
    check("baseline_seeds", sorted(int(seed) for seed in baseline["per_seed"]) == expected_seeds)
    check("post_seeds", sorted(int(seed) for seed in post["per_seed"]) == expected_seeds)
    check("baseline_finite", math.isfinite(baseline["mean_loss"]) and math.isfinite(baseline["mean_perplexity"]))
    check("post_finite", math.isfinite(post["mean_loss"]) and math.isfinite(post["mean_perplexity"]))
    baseline_mean_check = sum(
        item["loss"] for item in baseline["per_seed"].values()
    ) / len(baseline["per_seed"])
    post_mean_check = sum(item["loss"] for item in post["per_seed"].values()) / len(
        post["per_seed"]
    )
    check("baseline_mean_consistent", abs(baseline_mean_check - baseline["mean_loss"]) < 1e-9)
    check("post_mean_consistent", abs(post_mean_check - post["mean_loss"]) < 1e-9)
    check(
        "improved_flag_consistent",
        bool(post["mean_loss"] < baseline["mean_loss"])
        == bool(report["baseline_vs_adapted"]["improved_validation_loss"]),
    )
    check(
        "baseline_file_matches_report",
        json.loads((runs_dir / "baseline_metrics.json").read_text(encoding="utf-8")) == baseline,
    )
    check(
        "post_file_matches_report",
        json.loads((runs_dir / "post_adaptation_metrics.json").read_text(encoding="utf-8")) == post,
    )

    training = report["training"]
    check("actual_steps_positive", training["actual_steps"] > 0)
    expected_examples = min(
        training["actual_steps"]
        * training["per_device_train_batch_size"]
        * training["gradient_accumulation_steps"],
        training["training_pool_size"],
    )
    check(
        "examples_processed_consistent",
        training["examples_processed"] == expected_examples,
    )
    check("examples_processed_bounded", training["examples_processed"] <= training["training_pool_size"])
    expected_epoch_steps = math.ceil(
        training["training_pool_size"]
        / (training["per_device_train_batch_size"] * training["gradient_accumulation_steps"])
    )
    check(
        "full_pool_steps_consistent",
        training["expected_steps_per_epoch"] == expected_epoch_steps,
    )
    check(
        "full_pool_coverage_consistent",
        training["full_pool_covered"] == (training["actual_steps"] >= expected_epoch_steps),
    )
    check("full_pool_covered", training["full_pool_covered"])
    check("full_pool_fraction_complete", training["pool_fraction_processed"] == 1.0)
    check("epochs_completed_at_least_one", training["epochs_completed"] >= 1.0)
    check("runtime_finite", math.isfinite(training["runtime_seconds"]) and training["runtime_seconds"] > 0)

    event_info = inspect_tensorboard(tensorboard_dir)
    check("tensorboard_train_loss", event_info["has_train_loss"])
    check("tensorboard_eval_loss", event_info["has_eval_loss"])
    check("tensorboard_event_files", len(event_info["event_files"]) > 0)
    check("tensorboard_report_consistent", event_info == report["tensorboard"])

    model_dir = cfg_path(cfg, "paths", "model_dir")
    source_tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    check("source_vocab_70298", len(source_tokenizer) == int(cfg["model"]["expected_vocab_size"]))
    check(
        "source_model_hash",
        sha256_file(model_dir / "model.safetensors") == cfg["model"]["expected_model_sha256"],
    )
    check(
        "source_tokenizer_hash",
        sha256_file(model_dir / "tokenizer.json") == cfg["model"]["expected_tokenizer_json_sha256"],
    )

    smoke = smoke_test_checkpoint(output_dir, cfg)
    check("smoke_vocab_70298", smoke["vocab_dim"] == 70298)
    check("smoke_all_finite", bool(smoke["all_finite"]))
    check("smoke_tokenizer_vocab_70298", smoke["tokenizer_vocab_size"] == 70298)
    check("smoke_config_vocab_70298", smoke["config_vocab_size"] == 70298)
    check("smoke_shape_matches_report", smoke["logits_shape"] == report["smoke_test"]["logits_shape"])
    check(
        "smoke_report_finite",
        bool(report["smoke_test"]["all_finite"]) and report["smoke_test"]["vocab_dim"] == 70298,
    )

    checkpoint_files_recomputed = directory_records(output_dir, exclude={"mlm_report.json"})
    check("checkpoint_files_match_report", checkpoint_files_recomputed == report["checkpoint"]["files"])
    check(
        "checkpoint_total_bytes_match",
        sum(item["bytes"] for item in checkpoint_files_recomputed)
        == report["checkpoint"]["total_bytes"],
    )

    output = {
        "passed": not failures,
        "checks": checks,
        "failures": failures,
        "summary": {
            "baseline_mean_loss": baseline["mean_loss"],
            "adapted_mean_loss": post["mean_loss"],
            "improved_validation_loss": report["baseline_vs_adapted"]["improved_validation_loss"],
            "smoke_vocab_dim": smoke["vocab_dim"],
            "tensorboard_tags": event_info["scalar_tags"],
            "report_sha256": sha256_file(report_path),
        },
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="TASK 011 bounded AfriBERTa MLM adaptation")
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
