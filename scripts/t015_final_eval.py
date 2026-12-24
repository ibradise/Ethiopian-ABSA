from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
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

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import torch
from transformers import AutoTokenizer

import t012_absa_heads as t012
from textnorm import ETHIOPIC_RE, LATIN_RE, normalize_qubee, normalize_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "t015_final_eval_demo.toml"
ALL_ASPECTS = [
    "ui",
    "transaction_speed",
    "reliability",
    "customer_service",
    "security",
    "payment_experience",
    "app_performance",
    "delivery_experience",
    "product_quality",
    "other",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def load_config(path_arg: str | None = None) -> dict[str, Any]:
    path = Path(path_arg) if path_arg else DEFAULT_CONFIG
    if not path.is_absolute():
        path = ROOT / path
    with path.open("rb") as handle:
        cfg = tomllib.load(handle)
    cfg["_config_path"] = str(path.resolve())
    return cfg


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_lines(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in sorted(values):
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def file_record(path: Path) -> dict[str, Any]:
    return {"path": rel_path(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def config_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    return {name: resolve_path(value) for name, value in cfg["paths"].items()}


def expected_input_files(cfg: dict[str, Any]) -> dict[str, Path]:
    paths = config_paths(cfg)
    checkpoint = paths["checkpoint_dir"]
    return {
        "t012_config": paths["t012_config"],
        "splits": paths["splits"],
        "annotation_pool": paths["annotation_pool"],
        "annotations": paths["annotations"],
        "audit_subset": paths["audit_subset"],
        "model": checkpoint / "model.safetensors",
        "tokenizer": checkpoint / "tokenizer.json",
        "tokenizer_config": checkpoint / "tokenizer_config.json",
        "label_map": checkpoint / "label_map.json",
        "thresholds": checkpoint / "thresholds.json",
        "absa_config": checkpoint / "absa_config.json",
        "absa_report": checkpoint / "absa_report.json",
    }


def verify_input_hashes(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    files = expected_input_files(cfg)
    records: dict[str, dict[str, Any]] = {}
    for name, expected_hash in cfg["hashes"].items():
        path = files[name]
        if not path.exists():
            raise RuntimeError(f"missing input file {name}: {path}")
        actual = sha256_file(path)
        if actual != expected_hash:
            raise RuntimeError(f"input hash mismatch for {name}: {actual} != {expected_hash}")
        records[name] = file_record(path)
    return records


def input_snapshot(cfg: dict[str, Any]) -> dict[str, Any]:
    records = verify_input_hashes(cfg)
    return {"files": records, "combined_sha256": hashlib.sha256(
        "".join(f"{name}:{item['sha256']}\n" for name, item in sorted(records.items())).encode()
    ).hexdigest()}


def load_checked_config(path_arg: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = load_config(path_arg)
    paths = config_paths(cfg)
    t012_cfg = t012.load_config(str(paths["t012_config"]))
    t012.check_environment(t012_cfg)
    verify_input_hashes(cfg)
    for key in ("splits", "annotation_pool", "annotations"):
        if resolve_path(cfg["paths"][key]) != resolve_path(t012_cfg["paths"][key]):
            raise RuntimeError(f"TASK 012 path mismatch for {key}")
    return cfg, t012_cfg


def label_maps_from_config(cfg: dict[str, Any]) -> tuple[list[str], list[str], list[str], list[str]]:
    aspects = list(cfg["labels"]["aspects"])
    sentiments = list(cfg["labels"]["sentiments"])
    confidences = list(cfg["labels"]["confidences"])
    languages = list(cfg["labels"]["languages"])
    if aspects != ALL_ASPECTS:
        raise RuntimeError("unexpected aspect ordering in TASK 015 config")
    if sentiments != ["positive", "negative", "neutral"]:
        raise RuntimeError("unexpected sentiment ordering in TASK 015 config")
    if confidences != ["high", "medium", "low"]:
        raise RuntimeError("unexpected confidence ordering in TASK 015 config")
    if languages != ["am", "om", "mixed"]:
        raise RuntimeError("unexpected language ordering in TASK 015 config")
    return aspects, sentiments, confidences, languages


def normalize_review_text(text: str) -> str:
    normalized = normalize_text(text)
    if (LATIN_RE.search(normalized) or ETHIOPIC_RE.search(normalized)) and not ETHIOPIC_RE.search(normalized):
        normalized = normalize_qubee(normalized)
    return normalized


def parse_labels(
    raw_items: Any,
    raw_text: str,
    normalized_text: str,
    aspects: list[str],
    sentiments: list[str],
    confidences: list[str],
    review_id: str,
) -> tuple[list[int], dict[int, int]]:
    if not isinstance(raw_items, list):
        raise RuntimeError(f"aspects is not a list for {review_id}")
    aspect_to_idx = {name: idx for idx, name in enumerate(aspects)}
    sentiment_to_idx = {name: idx for idx, name in enumerate(sentiments)}
    gold_aspects: list[int] = []
    gold_sentiments: dict[int, int] = {}
    seen: set[int] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            raise RuntimeError(f"invalid aspect item for {review_id}")
        aspect_name = item.get("aspect")
        sentiment_name = item.get("sentiment")
        confidence = item.get("confidence")
        evidence = item.get("evidence")
        if aspect_name not in aspect_to_idx:
            raise RuntimeError(f"unknown aspect {aspect_name} for {review_id}")
        if sentiment_name not in sentiment_to_idx:
            raise RuntimeError(f"unknown sentiment {sentiment_name} for {review_id}")
        if confidence not in confidences:
            raise RuntimeError(f"invalid confidence {confidence} for {review_id}")
        if not isinstance(evidence, str) or not evidence.strip():
            raise RuntimeError(f"missing evidence for {review_id} {aspect_name}")
        if evidence not in raw_text and evidence not in normalized_text:
            raise RuntimeError(f"evidence not in review text for {review_id} {aspect_name}")
        aspect_idx = aspect_to_idx[aspect_name]
        if aspect_idx in seen:
            raise RuntimeError(f"duplicate aspect {aspect_name} for {review_id}")
        if aspect_name == "other" and not isinstance(item.get("note"), str):
            raise RuntimeError(f"missing other note for {review_id}")
        if aspect_name == "other" and not item["note"].strip():
            raise RuntimeError(f"empty other note for {review_id}")
        seen.add(aspect_idx)
        gold_aspects.append(aspect_idx)
        gold_sentiments[aspect_idx] = sentiment_to_idx[sentiment_name]
    return sorted(gold_aspects), gold_sentiments


def label_stats(records: list[dict[str, Any]], aspects: list[str], sentiments: list[str]) -> dict[str, Any]:
    language_counts = Counter(record["language"] for record in records)
    aspect_counts = Counter()
    sentiment_counts = Counter()
    pair_counts = {aspect: {sentiment: 0 for sentiment in sentiments} for aspect in aspects}
    for record in records:
        for aspect_idx in record["gold_aspects"]:
            aspect_name = aspects[aspect_idx]
            sentiment_name = sentiments[record["gold_sentiments"][aspect_idx]]
            aspect_counts[aspect_name] += 1
            sentiment_counts[sentiment_name] += 1
            pair_counts[aspect_name][sentiment_name] += 1
    with_aspect = sum(1 for record in records if record["gold_aspects"])
    return {
        "reviews": len(records),
        "with_aspect": with_aspect,
        "no_aspect": len(records) - with_aspect,
        "aspect_rows": sum(aspect_counts.values()),
        "languages": {language: language_counts.get(language, 0) for language in sorted(set(language_counts) | {"am", "om", "mixed"})},
        "aspects": {aspect: aspect_counts.get(aspect, 0) for aspect in aspects},
        "sentiments": {sentiment: sentiment_counts.get(sentiment, 0) for sentiment in sentiments},
        "aspect_sentiment_counts": pair_counts,
    }


def load_data(cfg: dict[str, Any], t012_cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    aspects, sentiments, confidences, languages = label_maps_from_config(cfg)
    if list(t012_cfg["labels"]["aspects"]) != aspects or list(t012_cfg["labels"]["sentiments"]) != sentiments:
        raise RuntimeError("TASK 012 and TASK 015 label orders differ")
    paths = config_paths(cfg)
    split_rows = read_jsonl(paths["splits"])
    split_version = cfg["inputs"]["split_version"]
    expected_total = int(cfg["inputs"]["expected_total"])
    if len(split_rows) != expected_total:
        raise RuntimeError(f"expected {expected_total} split rows, got {len(split_rows)}")
    split_meta: dict[str, dict[str, Any]] = {}
    for row in split_rows:
        review_id = row.get("review_id")
        if row.get("split_version") != split_version or not review_id or review_id in split_meta:
            raise RuntimeError(f"invalid split row for {review_id}")
        if row.get("split") not in {"train", "validation", "test"}:
            raise RuntimeError(f"unknown split {row.get('split')} for {review_id}")
        split_meta[review_id] = row
    test_rows = sorted(
        [row for row in split_rows if row["split"] == cfg["inputs"]["test_split"]],
        key=lambda row: row["review_id"],
    )
    expected_test = int(cfg["inputs"]["expected_test_reviews"])
    if len(test_rows) != expected_test:
        raise RuntimeError(f"expected {expected_test} test rows, got {len(test_rows)}")
    test_ids = {row["review_id"] for row in test_rows}
    test_languages = Counter(row["language"] for row in test_rows)
    expected_languages = cfg["inputs"]["expected_test_languages"]
    for language in languages:
        if test_languages.get(language, 0) != int(expected_languages[language]):
            raise RuntimeError(f"test language count mismatch for {language}")
    test_with_aspect = sum(bool(row.get("has_aspect")) for row in test_rows)
    if test_with_aspect != int(cfg["inputs"]["expected_test_with_aspect"]):
        raise RuntimeError(f"test with_aspect mismatch: {test_with_aspect}")
    if len(test_rows) - test_with_aspect != int(cfg["inputs"]["expected_test_no_aspect"]):
        raise RuntimeError("test no_aspect mismatch")

    pool_rows = read_jsonl(paths["annotation_pool"])
    if len(pool_rows) != expected_total:
        raise RuntimeError(f"expected {expected_total} pool rows, got {len(pool_rows)}")
    pool_by_id: dict[str, dict[str, Any]] = {}
    for row in pool_rows:
        review_id = row.get("review_id")
        if not review_id or review_id in pool_by_id or review_id not in split_meta:
            raise RuntimeError(f"invalid pool row for {review_id}")
        meta = split_meta[review_id]
        if row.get("language") != meta["language"] or row.get("application") != meta["application"]:
            raise RuntimeError(f"pool metadata mismatch for {review_id}")
        if not isinstance(row.get("normalized_text"), str) or not row["normalized_text"].strip():
            raise RuntimeError(f"missing normalized_text for {review_id}")
        if not isinstance(row.get("review_text"), str):
            raise RuntimeError(f"missing review_text for {review_id}")
        pool_by_id[review_id] = row
    if set(pool_by_id) != set(split_meta):
        raise RuntimeError("pool IDs do not match split manifest IDs")
    if not test_ids <= set(pool_by_id):
        raise RuntimeError("test IDs missing from annotation pool")

    annotation_rows = read_jsonl(paths["annotations"])
    if len(annotation_rows) != expected_total:
        raise RuntimeError(f"expected {expected_total} annotation rows, got {len(annotation_rows)}")
    annotations_by_id: dict[str, dict[str, Any]] = {}
    for row in annotation_rows:
        review_id = row.get("review_id")
        if not review_id or review_id in annotations_by_id or review_id not in split_meta:
            raise RuntimeError(f"invalid annotation row for {review_id}")
        annotations_by_id[review_id] = row
    if set(annotations_by_id) != set(split_meta):
        raise RuntimeError("annotation IDs do not match split manifest IDs")
    expected_meta = (
        t012_cfg["data"]["expected_annotator"],
        t012_cfg["data"]["expected_annotation_version"],
        t012_cfg["data"]["expected_review_status"],
    )
    full_records: list[dict[str, Any]] = []
    for split_row in test_rows:
        review_id = split_row["review_id"]
        pool_row = pool_by_id[review_id]
        annotation = annotations_by_id[review_id]
        if (
            annotation.get("annotator"),
            annotation.get("annotation_version"),
            annotation.get("review_status"),
        ) != expected_meta:
            raise RuntimeError(f"unexpected draft label metadata for {review_id}")
        if annotation.get("application") != split_row["application"] or annotation.get("language") != split_row["language"]:
            raise RuntimeError(f"annotation metadata mismatch for {review_id}")
        gold_aspects, gold_sentiments = parse_labels(
            annotation.get("aspects"),
            pool_row["review_text"],
            pool_row["normalized_text"],
            aspects,
            sentiments,
            confidences,
            review_id,
        )
        if bool(gold_aspects) != bool(split_row.get("has_aspect")):
            raise RuntimeError(f"has_aspect mismatch for {review_id}")
        full_records.append(
            {
                "review_id": review_id,
                "application": split_row["application"],
                "language": split_row["language"],
                "raw_text": pool_row["review_text"],
                "text": pool_row["normalized_text"],
                "gold_aspects": tuple(gold_aspects),
                "gold_sentiments": gold_sentiments,
            }
        )

    audit_rows = read_jsonl(paths["audit_subset"])
    if len(audit_rows) != int(cfg["inputs"]["expected_audit_subset_rows"]):
        raise RuntimeError("audit subset row count mismatch")
    audit_ids: set[str] = set()
    audited_records: list[dict[str, Any]] = []
    unsure_ids: list[str] = []
    for row in audit_rows:
        review_id = row.get("review_id")
        if not review_id or review_id in audit_ids or review_id not in test_ids:
            raise RuntimeError(f"invalid audit subset row for {review_id}")
        audit_ids.add(review_id)
        if not isinstance(row.get("verified_for_metrics"), bool):
            raise RuntimeError(f"invalid verified_for_metrics for {review_id}")
        if not row["verified_for_metrics"]:
            unsure_ids.append(review_id)
            continue
        pool_row = pool_by_id[review_id]
        gold_aspects, gold_sentiments = parse_labels(
            row.get("aspects"),
            pool_row["review_text"],
            pool_row["normalized_text"],
            aspects,
            sentiments,
            confidences,
            review_id,
        )
        if bool(gold_aspects) != bool(row.get("has_aspect")):
            raise RuntimeError(f"audit has_aspect mismatch for {review_id}")
        audited_records.append(
            {
                "review_id": review_id,
                "application": split_meta[review_id]["application"],
                "language": split_meta[review_id]["language"],
                "raw_text": pool_row["review_text"],
                "text": pool_row["normalized_text"],
                "gold_aspects": tuple(gold_aspects),
                "gold_sentiments": gold_sentiments,
                "audit_sheet_index": row["sheet_index"],
                "review_decision": row["review_decision"],
                "reviewer_id": row["reviewer_id"],
            }
        )
    audited_records.sort(key=lambda record: record["review_id"])
    if len(audited_records) != int(cfg["inputs"]["expected_audit_verified_rows"]):
        raise RuntimeError("audited verified row count mismatch")
    if len(unsure_ids) != int(cfg["inputs"]["expected_audit_unsure_rows"]):
        raise RuntimeError("audited unsure row count mismatch")
    verified_languages = Counter(record["language"] for record in audited_records)
    for language in languages:
        if verified_languages.get(language, 0) != int(cfg["inputs"]["expected_audit_verified_languages"][language]):
            raise RuntimeError(f"audited verified language count mismatch for {language}")

    summary = {
        "split_version": split_version,
        "split_rows_total": len(split_rows),
        "test_split": cfg["inputs"]["test_split"],
        "test_reviews": len(full_records),
        "test_languages": {language: test_languages.get(language, 0) for language in languages},
        "test_with_aspect": test_with_aspect,
        "test_no_aspect": len(full_records) - test_with_aspect,
        "test_ids_sha256": sha256_lines(list(test_ids)),
        "full_draft_label_stats": label_stats(full_records, aspects, sentiments),
        "audit_subset_rows": len(audit_rows),
        "audit_verified_rows": len(audited_records),
        "audit_unsure_rows": len(unsure_ids),
        "audit_unsure_review_ids": sorted(unsure_ids),
        "audit_verified_languages": {language: verified_languages.get(language, 0) for language in languages},
        "audit_verified_label_stats": label_stats(audited_records, aspects, sentiments),
    }
    return full_records, audited_records, summary


def load_runtime(cfg: dict[str, Any], t012_cfg: dict[str, Any]) -> dict[str, Any]:
    aspects, sentiments, _confidences, _languages = label_maps_from_config(cfg)
    paths = config_paths(cfg)
    checkpoint_dir = paths["checkpoint_dir"]
    label_map = json.loads((checkpoint_dir / "label_map.json").read_text(encoding="utf-8"))
    absa_config = json.loads((checkpoint_dir / "absa_config.json").read_text(encoding="utf-8"))
    thresholds_payload = json.loads((checkpoint_dir / "thresholds.json").read_text(encoding="utf-8"))
    expected_aspects = {name: idx for idx, name in enumerate(aspects)}
    expected_sentiments = {name: idx for idx, name in enumerate(sentiments)}
    if label_map.get("aspect_list") != aspects or label_map.get("aspects") != expected_aspects:
        raise RuntimeError("checkpoint aspect label map mismatch")
    if label_map.get("sentiment_list") != sentiments or label_map.get("sentiments") != expected_sentiments:
        raise RuntimeError("checkpoint sentiment label map mismatch")
    if absa_config.get("num_aspects") != len(aspects) or absa_config.get("num_sentiments") != len(sentiments):
        raise RuntimeError("checkpoint ABSA head dimensions mismatch")
    if int(absa_config.get("vocab_size", 0)) != int(t012_cfg["model"]["expected_vocab_size"]):
        raise RuntimeError("checkpoint vocabulary size mismatch")
    if absa_config.get("model_class") != "AbsaModel" or absa_config.get("task") != "TASK 012":
        raise RuntimeError("unexpected checkpoint task/model contract")
    if thresholds_payload.get("aspects") != aspects:
        raise RuntimeError("checkpoint threshold aspect order mismatch")
    default_value = float(cfg["thresholds"]["default_value"])
    tuned_expected = [float(cfg["thresholds"]["tuned"][aspect]) for aspect in aspects]
    if float(thresholds_payload.get("default_threshold_value", -1.0)) != default_value:
        raise RuntimeError("checkpoint default threshold mismatch")
    if thresholds_payload.get("default_thresholds_list") != [default_value] * len(aspects):
        raise RuntimeError("checkpoint default threshold list mismatch")
    tuned_from_payload = [float(thresholds_payload["tuned_thresholds"][aspect]) for aspect in aspects]
    if any(abs(a - b) > 1e-12 for a, b in zip(tuned_from_payload, tuned_expected)):
        raise RuntimeError("checkpoint tuned threshold values mismatch")
    if any(abs(float(a) - b) > 1e-12 for a, b in zip(thresholds_payload.get("tuned_thresholds_list", []), tuned_expected)):
        raise RuntimeError("checkpoint tuned threshold list mismatch")
    if any(float(value) < 0.0 or float(value) > 1.0 for value in [default_value] + tuned_expected):
        raise RuntimeError("threshold out of range")

    torch.set_num_threads(int(t012_cfg["runtime"]["num_threads"]))
    model = t012.build_absa_model(t012_cfg)
    t012.load_model_state(model, checkpoint_dir / "model.safetensors")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir), local_files_only=True)
    if len(tokenizer) != int(t012_cfg["model"]["expected_vocab_size"]):
        raise RuntimeError(f"checkpoint tokenizer length mismatch: {len(tokenizer)}")
    max_length = int(t012_cfg["tokenization"]["max_length"])
    return {
        "model": model,
        "tokenizer": tokenizer,
        "max_length": max_length,
        "default_thresholds": [default_value] * len(aspects),
        "tuned_thresholds": tuned_expected,
        "thresholds_payload": thresholds_payload,
        "absa_config": absa_config,
        "label_map": label_map,
        "t012_cfg": t012_cfg,
    }


def predict_records(
    model: torch.nn.Module,
    tokenizer,
    records: list[dict[str, Any]],
    max_length: int,
    batch_size: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    texts = [record["text"] for record in records]
    untruncated = tokenizer(
        texts,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_attention_mask=False,
    )["input_ids"]
    lengths = [len(value) for value in untruncated]
    truncated_lengths = [min(length, max_length) for length in lengths]
    token_stats = {
        "examples": len(records),
        "max_length": max_length,
        "truncated_examples": sum(1 for length in lengths if length > max_length),
        "max_untruncated_tokens": max(lengths) if lengths else 0,
        "min_untruncated_tokens": min(lengths) if lengths else 0,
        "mean_truncated_tokens": (sum(truncated_lengths) / len(truncated_lengths)) if truncated_lengths else 0.0,
        "total_truncated_tokens": sum(truncated_lengths),
    }
    device = next(model.parameters()).device
    probabilities: dict[str, dict[str, Any]] = {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            encoded = tokenizer(
                [record["text"] for record in chunk],
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
                return_attention_mask=True,
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            aspect_probs = torch.sigmoid(outputs["aspect_logits"])
            sentiment_probs = torch.softmax(outputs["sentiment_logits"], dim=-1)
            if not torch.isfinite(aspect_probs).all().item() or not torch.isfinite(sentiment_probs).all().item():
                raise RuntimeError("non-finite model probabilities")
            aspect_values = aspect_probs.detach().cpu().tolist()
            sentiment_values = sentiment_probs.detach().cpu().tolist()
            for index, record in enumerate(chunk):
                probabilities[record["review_id"]] = {
                    "aspect_probs": [float(value) for value in aspect_values[index]],
                    "sentiment_probs": [
                        [float(value) for value in row]
                        for row in sentiment_values[index]
                    ],
                }
    if len(probabilities) != len(records):
        raise RuntimeError("prediction count mismatch")
    return probabilities, token_stats


def attach_probabilities(
    records: list[dict[str, Any]],
    probabilities: dict[str, dict[str, Any]],
    aspects: list[str],
    sentiments: list[str],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for record in records:
        probability = probabilities.get(record["review_id"])
        if probability is None:
            raise RuntimeError(f"missing prediction for {record['review_id']}")
        aspect_probs = probability["aspect_probs"]
        sentiment_probs = probability["sentiment_probs"]
        if len(aspect_probs) != len(aspects):
            raise RuntimeError("aspect probability length mismatch")
        if len(sentiment_probs) != len(aspects) or any(len(row) != len(sentiments) for row in sentiment_probs):
            raise RuntimeError("sentiment probability shape mismatch")
        item = dict(record)
        item["aspect_probs"] = aspect_probs
        item["sentiment_probs"] = sentiment_probs
        output.append(item)
    return output


def evaluate_view(
    view_name: str,
    records: list[dict[str, Any]],
    probabilities: dict[str, dict[str, Any]],
    runtime: dict[str, Any],
    train_records: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    aspects, sentiments, _confidences, languages = label_maps_from_config(cfg)
    with_probs = attach_probabilities(records, probabilities, aspects, sentiments)
    default_thresholds = runtime["default_thresholds"]
    tuned_thresholds = runtime["tuned_thresholds"]
    max_examples = int(cfg["evaluation"]["max_examples_per_error_category"])
    default_metrics = t012.compute_metrics(with_probs, default_thresholds, aspects, sentiments, True)
    tuned_metrics = t012.compute_metrics(with_probs, tuned_thresholds, aspects, sentiments, True)
    prediction_rows = t012.make_prediction_rows(
        with_probs, aspects, sentiments, default_thresholds, tuned_thresholds
    )
    errors: dict[str, dict[str, Any]] = {}
    for mode, thresholds in (("default_0_5", default_thresholds), ("tuned", tuned_thresholds)):
        rows = t012.build_error_rows(with_probs, thresholds, aspects, sentiments)
        summary = t012.summarize_errors(rows, max_examples, languages)
        errors[mode] = {"rows": rows, "summary": summary}
    baseline_records = t012.build_baselines(
        with_probs, aspects, sentiments, train_records, default_thresholds
    )
    return {
        "view": view_name,
        "review_count": len(records),
        "label_stats": label_stats(records, aspects, sentiments),
        "metrics_default_0_5": default_metrics,
        "metrics_tuned": tuned_metrics,
        "baselines": baseline_records,
        "prediction_rows": prediction_rows,
        "errors": errors,
    }


def summary_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "aspect_micro_f1": metrics["aspect"]["micro_f1"],
        "aspect_macro_f1": metrics["aspect"]["macro_f1"],
        "gold_sentiment_accuracy": metrics["sentiment"]["gold_aspect_conditioned"]["accuracy"],
        "gold_sentiment_macro_f1": metrics["sentiment"]["gold_aspect_conditioned"]["macro_f1"],
        "pair_micro_f1": metrics["sentiment"]["end_to_end"]["pair_set"]["micro_f1"],
        "pair_macro_f1": metrics["sentiment"]["end_to_end"]["pair_set"]["macro_f1"],
    }


def run(cfg: dict[str, Any], t012_cfg: dict[str, Any], overwrite: bool) -> None:
    paths = config_paths(cfg)
    output_dir = paths["output_dir"]
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise RuntimeError(f"output directory already exists: {output_dir}; pass --overwrite")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    overall_start = time.perf_counter()
    inputs_before = input_snapshot(cfg)
    t012.check_environment(t012_cfg)
    full_records, audited_records, data_summary = load_data(cfg, t012_cfg)
    runtime = load_runtime(cfg, t012_cfg)
    aspects, sentiments, _confidences, _languages = label_maps_from_config(cfg)
    base_data = t012.load_absa_data(t012_cfg)
    train_records = base_data["records"][t012_cfg["data"]["train_split"]]
    inference_start = time.perf_counter()
    probabilities, token_stats = predict_records(
        runtime["model"],
        runtime["tokenizer"],
        full_records,
        runtime["max_length"],
        int(cfg["evaluation"]["batch_size"]),
    )
    inference_seconds = time.perf_counter() - inference_start
    full_eval = evaluate_view("full_test_draft", full_records, probabilities, runtime, train_records, cfg)
    audited_eval = evaluate_view(
        "audited_student_verified_subset",
        audited_records,
        probabilities,
        runtime,
        train_records,
        cfg,
    )

    full_metrics_path = output_dir / "full_test_draft_metrics.json"
    audited_metrics_path = output_dir / "audited_verified_metrics.json"
    full_predictions_path = output_dir / "full_test_draft_predictions.jsonl"
    audited_predictions_path = output_dir / "audited_verified_predictions.jsonl"
    error_paths: dict[str, Path] = {}
    for view_slug, view_eval in (("full_test_draft", full_eval), ("audited_verified", audited_eval)):
        for mode in ("default_0_5", "tuned"):
            error_path = output_dir / f"{view_slug}_errors_{mode}.jsonl"
            write_jsonl(error_path, view_eval["errors"][mode]["rows"])
            error_paths[f"{view_slug}_{mode}"] = error_path
    write_jsonl(full_predictions_path, full_eval["prediction_rows"])
    write_jsonl(audited_predictions_path, audited_eval["prediction_rows"])
    write_json(
        full_metrics_path,
        {
            "view": full_eval["view"],
            "label_stats": full_eval["label_stats"],
            "metrics_default_0_5": full_eval["metrics_default_0_5"],
            "metrics_tuned": full_eval["metrics_tuned"],
            "baselines": full_eval["baselines"],
            "error_analysis": {
                mode: full_eval["errors"][mode]["summary"] for mode in ("default_0_5", "tuned")
            },
        },
    )
    write_json(
        audited_metrics_path,
        {
            "view": audited_eval["view"],
            "label_stats": audited_eval["label_stats"],
            "metrics_default_0_5": audited_eval["metrics_default_0_5"],
            "metrics_tuned": audited_eval["metrics_tuned"],
            "baselines": audited_eval["baselines"],
            "error_analysis": {
                mode: audited_eval["errors"][mode]["summary"] for mode in ("default_0_5", "tuned")
            },
        },
    )

    report = {
        "report_version": "t015_final_evaluation_v1",
        "task": "TASK 015",
        "status": "completed",
        "experiment": "Frozen-test evaluation of TASK 012 custom ABSA heads",
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "command": " ".join(sys.argv),
        "config": {key: value for key, value in cfg.items() if not key.startswith("_")},
        "config_record": file_record(Path(cfg["_config_path"])),
        "environment": t012.environment_info(t012_cfg),
        "model_contract": {
            "checkpoint_dir": rel_path(paths["checkpoint_dir"]),
            "checkpoint_files": verify_input_hashes(cfg),
            "task": "TASK 012",
            "source_task": t012_cfg["model"]["source_task"],
            "model_id": t012_cfg["model"]["model_id"],
            "max_length": runtime["max_length"],
            "label_map": runtime["label_map"],
            "absa_config": runtime["absa_config"],
            "thresholds": {
                "default_value": float(cfg["thresholds"]["default_value"]),
                "default_thresholds": {aspect: float(runtime["default_thresholds"][idx]) for idx, aspect in enumerate(aspects)},
                "tuned_thresholds": {aspect: float(runtime["tuned_thresholds"][idx]) for idx, aspect in enumerate(aspects)},
                "tuning_note": "Validation-tuned thresholds came from TASK 012 validation; no threshold was tuned on test in TASK 015.",
            },
        },
        "data": data_summary,
        "inference": {
            "seconds": inference_seconds,
            "batch_size": int(cfg["evaluation"]["batch_size"]),
            "tokenization": token_stats,
        },
        "label_views": {
            "full_test_draft": {
                "label_source": rel_path(paths["annotations"]),
                "label_status": "assistant_draft / pending_review",
                "draft_label_caveat": True,
                "review_count": full_eval["review_count"],
                "label_stats": full_eval["label_stats"],
                "summary_metrics": {
                    "default_0_5": summary_metrics(full_eval["metrics_default_0_5"]),
                    "tuned": summary_metrics(full_eval["metrics_tuned"]),
                },
                "metrics_default_0_5": full_eval["metrics_default_0_5"],
                "metrics_tuned": full_eval["metrics_tuned"],
                "baselines": full_eval["baselines"],
                "error_analysis": {
                    mode: full_eval["errors"][mode]["summary"] for mode in ("default_0_5", "tuned")
                },
            },
            "audited_student_verified_subset": {
                "label_source": rel_path(paths["audit_subset"]),
                "label_status": "single-student audit; not native-speaker gold",
                "student_audit_caveat": True,
                "reviewer_id": "student_01",
                "review_count": audited_eval["review_count"],
                "excluded_unsure_count": int(cfg["inputs"]["expected_audit_unsure_rows"]),
                "excluded_unsure_review_ids": data_summary["audit_unsure_review_ids"],
                "label_stats": audited_eval["label_stats"],
                "summary_metrics": {
                    "default_0_5": summary_metrics(audited_eval["metrics_default_0_5"]),
                    "tuned": summary_metrics(audited_eval["metrics_tuned"]),
                },
                "metrics_default_0_5": audited_eval["metrics_default_0_5"],
                "metrics_tuned": audited_eval["metrics_tuned"],
                "baselines": audited_eval["baselines"],
                "error_analysis": {
                    mode: audited_eval["errors"][mode]["summary"] for mode in ("default_0_5", "tuned")
                },
            },
        },
        "limitations": [
            "Full 463-review test metrics use assistant_draft / pending_review labels, not native-speaker ground truth.",
            "The 54-row student-audited verified subset is from one student reviewer, hard-case-enriched, and not native-speaker gold; 6 unsure rows are excluded.",
            "TASK 013 flagged product_quality labeling ambiguity; student and draft labels must not be treated as authoritative gold.",
            "The 403 non-audited test labels remain AI drafts; no native-speaker gold labels exist.",
            "Trained/hyperparameter choices and threshold tuning were done only on TASK 012 train/validation; test labels were not used to tune model parameters or thresholds.",
            "Tuned-threshold metrics inherit optimism from selecting thresholds on TASK 012 validation, even though no test labels were used for tuning.",
            "The model predicts aspects and sentiments only; it does not produce evidence spans.",
            "No retrained model or AI second-pass revision exists: TASK 014 was cancelled due token budget and its changes were removed.",
            "CPU-only inference and max_length truncation apply; long reviews may lose tail content.",
        ],
        "artifacts": {
            "full_test_draft_metrics": rel_path(full_metrics_path),
            "audited_verified_metrics": rel_path(audited_metrics_path),
            "full_test_draft_predictions": rel_path(full_predictions_path),
            "audited_verified_predictions": rel_path(audited_predictions_path),
            **{f"errors_{key}": rel_path(path) for key, path in error_paths.items()},
        },
    }
    report_path = output_dir / "final_evaluation_report.json"
    write_json(report_path, report)

    inputs_after = input_snapshot(cfg)
    if inputs_before != inputs_after:
        raise RuntimeError("protected input files changed during evaluation")
    output_paths = [report_path, full_metrics_path, audited_metrics_path, full_predictions_path, audited_predictions_path] + list(error_paths.values())
    manifest = {
        "task": "TASK 015",
        "status": "completed",
        "created_at_utc": utc_now(),
        "config": file_record(Path(cfg["_config_path"])),
        "inputs": inputs_before,
        "inputs_unchanged_during_run": True,
        "model_contract": report["model_contract"],
        "data": data_summary,
        "inference": report["inference"],
        "outputs": {path.name: file_record(path) for path in output_paths},
        "limitations": report["limitations"],
    }
    write_json(output_dir / "manifest.json", manifest)
    print(json.dumps({
        "status": "completed",
        "output_dir": rel_path(output_dir),
        "full_test_draft": report["label_views"]["full_test_draft"]["summary_metrics"],
        "audited_student_verified_subset": report["label_views"]["audited_student_verified_subset"]["summary_metrics"],
        "inference_seconds": inference_seconds,
        "token_truncated_examples": token_stats["truncated_examples"],
    }, ensure_ascii=False, indent=2))
    del runtime, probabilities, full_eval, audited_eval
    gc.collect()


def check_outputs(cfg: dict[str, Any], t012_cfg: dict[str, Any]) -> dict[str, Any]:
    paths = config_paths(cfg)
    output_dir = paths["output_dir"]
    report_path = output_dir / "final_evaluation_report.json"
    manifest_path = output_dir / "manifest.json"
    failures: list[str] = []
    if not report_path.exists() or not manifest_path.exists():
        raise RuntimeError(f"missing TASK 015 outputs under {output_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if manifest.get("task") != "TASK 015" or manifest.get("status") != "completed":
        failures.append("manifest task/status")
    if report.get("task") != "TASK 015" or report.get("status") != "completed":
        failures.append("report task/status")
    if sha256_file(Path(cfg["_config_path"])) != manifest["config"]["sha256"]:
        failures.append("config hash changed")
    try:
        current = input_snapshot(cfg)
        if current != manifest["inputs"]:
            failures.append("input snapshot mismatch")
    except Exception as exc:
        failures.append(f"input verification failed: {exc}")
    t012.check_environment(t012_cfg)
    for name, record in manifest["outputs"].items():
        path = output_dir / name
        if not path.exists():
            failures.append(f"missing output {name}")
        elif sha256_file(path) != record["sha256"]:
            failures.append(f"output hash mismatch {name}")
    full = report.get("label_views", {}).get("full_test_draft", {})
    audited = report.get("label_views", {}).get("audited_student_verified_subset", {})
    if full.get("review_count") != 463:
        failures.append("full test review count")
    if audited.get("review_count") != 54 or audited.get("excluded_unsure_count") != 6:
        failures.append("audited subset counts")
    if full.get("draft_label_caveat") is not True or audited.get("student_audit_caveat") is not True:
        failures.append("label caveat flags")
    for view in (full, audited):
        for key, metrics in view.get("summary_metrics", {}).items():
            for metric_name, value in metrics.items():
                if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    failures.append(f"non-finite metric {key}.{metric_name}")
    for view_name, view, metrics_filename, errors_prefix in (
        ("full_test_draft", full, "full_test_draft_metrics.json", "full_test_draft"),
        ("audited_student_verified_subset", audited, "audited_verified_metrics.json", "audited_verified"),
    ):
        detail_path = output_dir / metrics_filename
        if not detail_path.exists():
            failures.append(f"missing detailed metrics {metrics_filename}")
            continue
        detail = json.loads(detail_path.read_text(encoding="utf-8"))
        if detail.get("view") != view_name:
            failures.append(f"view mismatch in {metrics_filename}")
        for mode in ("default_0_5", "tuned"):
            summary = view.get("error_analysis", {}).get(mode, {})
            if detail.get("error_analysis", {}).get(mode, {}).get("total_error_rows") != summary.get("total_error_rows"):
                failures.append(f"error summary mismatch {view_name} {mode}")
            error_path = output_dir / f"{errors_prefix}_errors_{mode}.jsonl"
            error_rows = read_jsonl(error_path) if error_path.exists() else []
            if len(error_rows) != summary.get("total_error_rows"):
                failures.append(f"error row count mismatch {view_name} {mode}")
    if not report.get("limitations"):
        failures.append("missing limitations")
    result = {
        "passed": not failures,
        "failures": failures,
        "output_dir": rel_path(output_dir),
        "full_test_draft": full.get("summary_metrics"),
        "audited_student_verified_subset": audited.get("summary_metrics"),
        "config_sha256": manifest["config"]["sha256"],
        "outputs_verified": len(manifest.get("outputs", {})),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)
    return result


def validate_inputs(cfg: dict[str, Any], t012_cfg: dict[str, Any]) -> dict[str, Any]:
    verify_input_hashes(cfg)
    t012.check_environment(t012_cfg)
    _full_records, _audited_records, summary = load_data(cfg, t012_cfg)
    runtime = load_runtime(cfg, t012_cfg)
    result = {
        "status": "validated",
        "test_reviews": summary["test_reviews"],
        "audit_verified_rows": summary["audit_verified_rows"],
        "audit_unsure_rows": summary["audit_unsure_rows"],
        "tokenizer_vocab_size": len(runtime["tokenizer"]),
        "default_thresholds": runtime["default_thresholds"],
        "tuned_thresholds": runtime["tuned_thresholds"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="TASK 015 frozen-test evaluation")
    parser.add_argument("command", choices=["validate", "run", "check"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg, t012_cfg = load_checked_config(args.config)
    if args.command == "validate":
        validate_inputs(cfg, t012_cfg)
    elif args.command == "run":
        run(cfg, t012_cfg, args.overwrite)
    else:
        check_outputs(cfg, t012_cfg)


if __name__ == "__main__":
    main()
