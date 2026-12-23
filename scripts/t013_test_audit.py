from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "t013_test_audit.toml"
TEMPLATE_PATH = ROOT / "scripts" / "t013_test_audit_template.html"
ASPECT_KEYS = ("aspect", "sentiment", "evidence", "confidence", "note")
DECISIONS = ("approved", "corrected", "unsure")
SELECTION_GROUPS = (
    "mandatory_low_confidence_and_rare_aspect",
    "mandatory_low_confidence",
    "mandatory_rare_aspect",
    "core_no_aspect",
)
TOP_RESPONSE_KEYS = {
    "schema_version",
    "task",
    "sample_version",
    "sample_sha256",
    "reviewer_id",
    "reviewer_languages",
    "reviewer_role",
    "exported_at",
    "decisions",
}
DECISION_KEYS = {"review_id", "decision", "aspects", "reviewer_note"}


class AuditError(Exception):
    pass


def load_config(config_arg: str | None = None) -> dict[str, Any]:
    path = Path(config_arg) if config_arg else DEFAULT_CONFIG
    if not path.is_absolute():
        path = ROOT / path
    with path.open("rb") as handle:
        cfg = tomllib.load(handle)
    cfg["_config_path"] = str(path.resolve())
    return cfg


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return path


def cfg_path(cfg: dict[str, Any], *keys: str) -> Path:
    value: Any = cfg
    for key in keys:
        value = value[key]
    return resolve_path(value)


def rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": rel_path(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def bytes_record(path: Path, data: bytes) -> dict[str, Any]:
    return {
        "path": rel_path(path),
        "bytes": len(data),
        "sha256": sha256_bytes(data),
    }


def json_text(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def jsonl_text(rows: list[dict[str, Any]]) -> str:
    return "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows
    )


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AuditError(f"{rel_path(path)}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise AuditError(f"{rel_path(path)}:{line_no}: row is not a JSON object")
            rows.append(value)
    return rows


def verify_spec_file(spec: dict[str, Any]) -> Path:
    path = resolve_path(spec["path"])
    if not path.exists():
        raise AuditError(f"Missing required input: {spec['path']}")
    actual = sha256_file(path)
    if actual != spec["sha256"]:
        raise AuditError(
            f"Protected input hash mismatch for {spec['path']}: expected {spec['sha256']}, got {actual}"
        )
    line_count = sum(1 for _ in path.open("rb"))
    if line_count != int(spec["lines"]):
        raise AuditError(
            f"Protected input line-count mismatch for {spec['path']}: expected {spec['lines']}, got {line_count}"
        )
    return path


def seeded_rank(seed: int, purpose: str, review_id: str) -> tuple[str, str]:
    return (
        hashlib.sha256(f"{seed}:{purpose}:{review_id}".encode("utf-8")).hexdigest(),
        review_id,
    )


def canonical_aspect(aspect: dict[str, Any]) -> dict[str, Any]:
    return {
        "aspect": aspect["aspect"],
        "sentiment": aspect["sentiment"],
        "evidence": aspect["evidence"],
        "confidence": aspect["confidence"],
        "note": str(aspect.get("note", "")).strip(),
    }


def canonical_order(aspects: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rank = {name: index for index, name in enumerate(cfg["labels"]["aspects"])}
    return sorted(
        (canonical_aspect(aspect) for aspect in aspects),
        key=lambda aspect: (rank.get(aspect["aspect"], len(rank)), aspect["aspect"]),
    )


def aspect_map(aspects: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    return {aspect["aspect"]: canonical_aspect(aspect) for aspect in aspects}


def aspects_equal(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> bool:
    return aspect_map(left) == aspect_map(right)


def validate_aspects(
    raw_aspects: Any,
    review_text: str,
    normalized_text: str,
    cfg: dict[str, Any],
    context: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    normalized: list[dict[str, Any]] = []
    if not isinstance(raw_aspects, list):
        return [], [f"{context}: aspects must be a list"]
    allowed_aspects = set(cfg["labels"]["aspects"])
    allowed_sentiments = set(cfg["labels"]["sentiments"])
    allowed_confidences = set(cfg["labels"]["confidences"])
    seen: set[str] = set()
    for index, aspect in enumerate(raw_aspects):
        prefix = f"{context}: aspects[{index}]"
        if not isinstance(aspect, dict):
            errors.append(f"{prefix} must be an object")
            continue
        missing = [key for key in ("aspect", "sentiment", "evidence", "confidence") if key not in aspect]
        if missing:
            errors.append(f"{prefix} missing field(s): {', '.join(missing)}")
            continue
        unknown = sorted(set(aspect) - set(ASPECT_KEYS))
        if unknown:
            errors.append(f"{prefix} unknown field(s): {', '.join(unknown)}")
            continue
        aspect_name = aspect.get("aspect")
        sentiment = aspect.get("sentiment")
        evidence = aspect.get("evidence")
        confidence = aspect.get("confidence")
        note_value = aspect.get("note", "")
        aspect_errors_before = len(errors)
        if not isinstance(aspect_name, str) or aspect_name not in allowed_aspects:
            errors.append(f"{prefix}: invalid aspect {aspect_name!r}")
        if not isinstance(sentiment, str) or sentiment not in allowed_sentiments:
            errors.append(f"{prefix}: invalid sentiment {sentiment!r}")
        if not isinstance(confidence, str) or confidence not in allowed_confidences:
            errors.append(f"{prefix}: invalid confidence {confidence!r}")
        if not isinstance(evidence, str):
            errors.append(f"{prefix}: evidence must be a string")
        elif not evidence.strip():
            errors.append(f"{prefix}: evidence must be non-empty")
        elif evidence not in review_text and evidence not in normalized_text:
            errors.append(f"{prefix}: evidence is not an exact substring of original or normalized text")
        if not isinstance(note_value, str):
            errors.append(f"{prefix}: note must be a string")
            note = ""
        else:
            note = note_value.strip()
        if isinstance(aspect_name, str) and aspect_name == "other" and not note:
            errors.append(f"{prefix}: note is required when aspect is 'other'")
        if isinstance(aspect_name, str):
            if aspect_name in seen:
                errors.append(f"{prefix}: duplicate aspect {aspect_name!r}")
            seen.add(aspect_name)
        if len(errors) == aspect_errors_before:
            normalized.append(
                {
                    "aspect": aspect_name,
                    "sentiment": sentiment,
                    "evidence": evidence,
                    "confidence": confidence,
                    "note": note,
                }
            )
    return normalized, errors


def load_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = {
        key: verify_spec_file(cfg["inputs"][key])
        for key in ("annotations", "pool", "splits", "guidelines")
    }
    annotation_rows = read_jsonl(paths["annotations"])
    pool_rows = read_jsonl(paths["pool"])
    split_rows = read_jsonl(paths["splits"])

    def index_rows(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        for row in rows:
            review_id = row.get("review_id")
            if not isinstance(review_id, str) or not review_id:
                raise AuditError(f"{label}: missing review_id")
            if review_id in indexed:
                raise AuditError(f"{label}: duplicate review_id {review_id}")
            indexed[review_id] = row
        return indexed

    annotations = index_rows(annotation_rows, "annotations")
    pool = index_rows(pool_rows, "pool")
    splits = index_rows(split_rows, "splits")
    if not (set(annotations) == set(pool) == set(splits)):
        raise AuditError("Input review_id sets do not match across annotations, pool, and splits")

    audit_cfg = cfg["audit"]
    target_split = audit_cfg["target_split"]
    test_ids = sorted(review_id for review_id, row in splits.items() if row.get("split") == target_split)
    if len(test_ids) != int(audit_cfg["expected_target_reviews"]):
        raise AuditError(
            f"Expected {audit_cfg['expected_target_reviews']} {target_split} reviews, got {len(test_ids)}"
        )

    draft_aspects: dict[str, list[dict[str, Any]]] = {}
    language_counts: Counter[str] = Counter()
    with_aspect = 0
    errors: list[str] = []
    for review_id in test_ids:
        annotation = annotations[review_id]
        pool_row = pool[review_id]
        split_row = splits[review_id]
        context = f"test review {review_id}"
        if annotation.get("annotator") != "assistant_draft":
            errors.append(f"{context}: expected annotator assistant_draft")
        if annotation.get("annotation_version") != "absa_v1":
            errors.append(f"{context}: expected annotation_version absa_v1")
        if annotation.get("review_status") != "pending_review":
            errors.append(f"{context}: expected review_status pending_review")
        if split_row.get("split_version") != audit_cfg["split_version"]:
            errors.append(f"{context}: unexpected split_version {split_row.get('split_version')!r}")
        for field in ("application", "language"):
            if not (
                annotation.get(field) is not None
                and annotation.get(field) == pool_row.get(field) == split_row.get(field)
            ):
                errors.append(f"{context}: mismatched {field} across input files")
        for field in ("review_text", "normalized_text"):
            if not isinstance(pool_row.get(field), str):
                errors.append(f"{context}: pool {field} must be a string")
        if any(error.startswith(context + ":") for error in errors):
            continue
        normalized, aspect_errors = validate_aspects(
            annotation.get("aspects"),
            pool_row["review_text"],
            pool_row["normalized_text"],
            cfg,
            context,
        )
        if aspect_errors:
            errors.extend(aspect_errors)
            continue
        if split_row.get("has_aspect") is not bool(normalized):
            errors.append(f"{context}: split has_aspect does not match draft aspects")
            continue
        draft_aspects[review_id] = normalized
        language_counts[annotation["language"]] += 1
        if normalized:
            with_aspect += 1

    if errors:
        preview = "\n".join(errors[:20])
        more = f"\n... and {len(errors) - 20} more" if len(errors) > 20 else ""
        raise AuditError(f"Source validation failed for test split:\n{preview}{more}")

    expected_test = audit_cfg["expected_test"]
    expected_languages = expected_test["languages"]
    if dict(language_counts) != expected_languages:
        raise AuditError(
            f"Test language counts mismatch: expected {expected_languages}, got {dict(language_counts)}"
        )
    if with_aspect != int(expected_test["with_aspect"]):
        raise AuditError(
            f"Test with-aspect count mismatch: expected {expected_test['with_aspect']}, got {with_aspect}"
        )
    if len(test_ids) - with_aspect != int(expected_test["no_aspect"]):
        raise AuditError(
            f"Test no-aspect count mismatch: expected {expected_test['no_aspect']}, got {len(test_ids) - with_aspect}"
        )

    return {
        "paths": paths,
        "annotations": annotations,
        "pool": pool,
        "splits": splits,
        "test_ids": test_ids,
        "draft_aspects": draft_aspects,
    }


def build_sample(cfg: dict[str, Any], inputs: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    audit_cfg = cfg["audit"]
    expected_test = audit_cfg["expected_test"]
    sampling = audit_cfg["sampling"]
    language_order = list(audit_cfg["language_order"])
    test_ids = inputs["test_ids"]
    draft_aspects = inputs["draft_aspects"]
    annotations = inputs["annotations"]
    seed = int(audit_cfg["seed"])
    rare_aspects = sorted(sampling["rare_aspects"])

    low_confidence_ids = sorted(
        review_id
        for review_id in test_ids
        if any(aspect["confidence"] == "low" for aspect in draft_aspects[review_id])
    )
    rare_aspect_ids = sorted(
        review_id
        for review_id in test_ids
        if any(aspect["aspect"] in rare_aspects for aspect in draft_aspects[review_id])
    )
    overlap_ids = sorted(set(low_confidence_ids) & set(rare_aspect_ids))
    mandatory_ids = sorted(set(low_confidence_ids) | set(rare_aspect_ids))

    if len(low_confidence_ids) != int(expected_test["low_confidence_reviews"]):
        raise AuditError(
            f"Low-confidence review count mismatch: expected {expected_test['low_confidence_reviews']}, got {len(low_confidence_ids)}"
        )
    if len(rare_aspect_ids) != int(expected_test["rare_aspect_reviews"]):
        raise AuditError(
            f"Rare-aspect review count mismatch: expected {expected_test['rare_aspect_reviews']}, got {len(rare_aspect_ids)}"
        )
    if len(overlap_ids) != int(expected_test["low_confidence_rare_overlap"]):
        raise AuditError(
            f"Low-confidence/rare overlap mismatch: expected {expected_test['low_confidence_rare_overlap']}, got {len(overlap_ids)}"
        )
    if len(mandatory_ids) != int(expected_test["mandatory_reviews"]):
        raise AuditError(
            f"Mandatory review count mismatch: expected {expected_test['mandatory_reviews']}, got {len(mandatory_ids)}"
        )

    quotas = sampling["core_no_aspect_quotas"]
    if set(quotas) != set(language_order):
        raise AuditError("core_no_aspect_quotas must define exactly the configured language_order")
    mandatory_set = set(mandatory_ids)
    no_aspect_by_language = {
        language: sorted(
            review_id
            for review_id in test_ids
            if review_id not in mandatory_set
            and not draft_aspects[review_id]
            and annotations[review_id]["language"] == language
        )
        for language in language_order
    }
    core_ids: list[str] = []
    for language in language_order:
        quota = int(quotas[language])
        candidates = no_aspect_by_language[language]
        if len(candidates) < quota:
            raise AuditError(f"Not enough no-aspect {language} test reviews for quota {quota}")
        ranked = sorted(
            candidates,
            key=lambda review_id: seeded_rank(seed, f"core_no_aspect:{language}", review_id),
        )
        core_ids.extend(ranked[:quota])
    expected_core = int(audit_cfg["sample_size"]) - len(mandatory_ids)
    if len(core_ids) != expected_core:
        raise AuditError(f"Core sample count mismatch: expected {expected_core}, got {len(core_ids)}")

    selected_ids = set(mandatory_ids) | set(core_ids)
    if len(selected_ids) != int(audit_cfg["sample_size"]):
        raise AuditError("Selected sample size does not match configured sample_size")
    ordered_ids = sorted(selected_ids, key=lambda review_id: seeded_rank(seed, "sheet_order", review_id))

    low_set = set(low_confidence_ids)
    rare_set = set(rare_aspect_ids)
    core_set = set(core_ids)
    sample_rows: list[dict[str, Any]] = []
    for sheet_index, review_id in enumerate(ordered_ids, 1):
        annotation = annotations[review_id]
        reasons: list[str] = []
        if review_id in low_set:
            reasons.append("low_confidence")
        if review_id in rare_set:
            matching = sorted(
                {aspect["aspect"] for aspect in draft_aspects[review_id] if aspect["aspect"] in rare_aspects}
            )
            reasons.extend(f"rare_aspect:{aspect}" for aspect in matching)
        if review_id in core_set:
            reasons.append("core_no_aspect_stratified")
            group = "core_no_aspect"
        elif review_id in low_set and review_id in rare_set:
            group = "mandatory_low_confidence_and_rare_aspect"
        elif review_id in low_set:
            group = "mandatory_low_confidence"
        else:
            group = "mandatory_rare_aspect"
        sample_rows.append(
            {
                "sheet_index": sheet_index,
                "review_id": review_id,
                "application": annotation["application"],
                "language": annotation["language"],
                "draft_has_aspect": bool(draft_aspects[review_id]),
                "draft_aspect_count": len(draft_aspects[review_id]),
                "selection_group": group,
                "selection_reasons": reasons,
            }
        )

    language_counts = Counter(row["language"] for row in sample_rows)
    group_counts = Counter(row["selection_group"] for row in sample_rows)
    with_aspect_count = sum(1 for row in sample_rows if row["draft_has_aspect"])
    if dict(language_counts) != sampling["expected_sample_languages"]:
        raise AuditError(
            f"Sample language counts mismatch: expected {sampling['expected_sample_languages']}, got {dict(language_counts)}"
        )
    if with_aspect_count != int(sampling["expected_sample_with_aspect"]):
        raise AuditError(
            f"Sample with-aspect count mismatch: expected {sampling['expected_sample_with_aspect']}, got {with_aspect_count}"
        )
    if len(sample_rows) - with_aspect_count != int(sampling["expected_sample_no_aspect"]):
        raise AuditError(
            f"Sample no-aspect count mismatch: expected {sampling['expected_sample_no_aspect']}, got {len(sample_rows) - with_aspect_count}"
        )

    info = {
        "counts": {
            "sample_size": len(sample_rows),
            "by_language": {language: language_counts.get(language, 0) for language in language_order},
            "by_selection_group": {group: group_counts.get(group, 0) for group in SELECTION_GROUPS},
            "with_aspect": with_aspect_count,
            "no_aspect": len(sample_rows) - with_aspect_count,
            "mandatory_reviews": len(mandatory_ids),
            "core_no_aspect_reviews": len(core_ids),
            "low_confidence_reviews": len(low_confidence_ids),
            "rare_aspect_reviews": len(rare_aspect_ids),
            "low_confidence_rare_overlap": len(overlap_ids),
            "draft_aspect_rows": sum(len(draft_aspects[review_id]) for review_id in ordered_ids),
        },
        "sampling": {
            "seed": seed,
            "rare_aspects": rare_aspects,
            "core_no_aspect_quotas": {language: int(quotas[language]) for language in language_order},
            "low_confidence_counts": dict(
                sorted(Counter(annotations[rid]["language"] for rid in low_confidence_ids).items())
            ),
            "rare_aspect_counts": dict(
                sorted(Counter(annotations[rid]["language"] for rid in rare_aspect_ids).items())
            ),
            "overlap_counts": dict(
                sorted(Counter(annotations[rid]["language"] for rid in overlap_ids).items())
            ),
        },
    }
    return sample_rows, info


def build_worksheet_data(
    cfg: dict[str, Any],
    inputs: dict[str, Any],
    sample_rows: list[dict[str, Any]],
    sample_sha256: str,
) -> dict[str, Any]:
    audit_cfg = cfg["audit"]
    rows: list[dict[str, Any]] = []
    for sample_row in sample_rows:
        review_id = sample_row["review_id"]
        pool_row = inputs["pool"][review_id]
        rows.append(
            {
                "sheet_index": sample_row["sheet_index"],
                "review_id": review_id,
                "application": sample_row["application"],
                "language": sample_row["language"],
                "review_text": pool_row["review_text"],
                "normalized_text": pool_row["normalized_text"],
                "draft_aspects": deepcopy(inputs["draft_aspects"][review_id]),
            }
        )
    return {
        "schema_version": audit_cfg["sheet_schema_version"],
        "task": audit_cfg["task"],
        "sample_version": audit_cfg["sample_version"],
        "sample_sha256": sample_sha256,
        "reviewer_id": audit_cfg["reviewer_id"],
        "reviewer_role": audit_cfg["reviewer_role"],
        "reviewer_languages": list(audit_cfg["reviewer_languages"]),
        "aspects": list(cfg["labels"]["aspects"]),
        "sentiments": list(cfg["labels"]["sentiments"]),
        "confidences": list(cfg["labels"]["confidences"]),
        "rows": rows,
    }


def validate_worksheet_data(
    data: dict[str, Any],
    cfg: dict[str, Any],
    sample_rows: list[dict[str, Any]],
) -> list[str]:
    errors: list[str] = []
    expected_top = {
        "schema_version",
        "task",
        "sample_version",
        "sample_sha256",
        "reviewer_id",
        "reviewer_role",
        "reviewer_languages",
        "aspects",
        "sentiments",
        "confidences",
        "rows",
    }
    if not isinstance(data, dict):
        return ["worksheet data must be an object"]
    if set(data) != expected_top:
        errors.append(f"worksheet top-level keys mismatch: {sorted(set(data) ^ expected_top)}")
    rows = data.get("rows")
    if not isinstance(rows, list) or len(rows) != len(sample_rows):
        errors.append("worksheet rows count mismatch")
        return errors
    allowed_row_keys = {
        "sheet_index",
        "review_id",
        "application",
        "language",
        "review_text",
        "normalized_text",
        "draft_aspects",
    }
    allowed_aspect_keys = set(ASPECT_KEYS)
    for index, (data_row, sample_row) in enumerate(zip(rows, sample_rows)):
        if not isinstance(data_row, dict):
            errors.append(f"worksheet row {index} is not an object")
            continue
        if set(data_row) != allowed_row_keys:
            errors.append(f"worksheet row {index} has unexpected keys: {sorted(set(data_row) ^ allowed_row_keys)}")
        if data_row.get("review_id") != sample_row["review_id"]:
            errors.append(f"worksheet row {index} review_id mismatch")
        if data_row.get("sheet_index") != sample_row["sheet_index"]:
            errors.append(f"worksheet row {index} sheet_index mismatch")
        aspects = data_row.get("draft_aspects")
        if not isinstance(aspects, list):
            errors.append(f"worksheet row {index} draft_aspects is not a list")
            continue
        for aspect_index, aspect in enumerate(aspects):
            if not isinstance(aspect, dict) or set(aspect) != allowed_aspect_keys:
                errors.append(f"worksheet row {index} aspect {aspect_index} has unexpected keys")
    return errors


def render_worksheet(data: dict[str, Any]) -> str:
    if not TEMPLATE_PATH.exists():
        raise AuditError(f"Missing worksheet template: {rel_path(TEMPLATE_PATH)}")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    if template.count("__AUDIT_DATA_JSON__") != 1:
        raise AuditError("Worksheet template must contain exactly one __AUDIT_DATA_JSON__ placeholder")
    return template.replace("__AUDIT_DATA_JSON__", payload)


def build_sample_manifest(
    cfg: dict[str, Any],
    inputs: dict[str, Any],
    sample_rows: list[dict[str, Any]],
    sample_info: dict[str, Any],
    sample_text: str,
    worksheet_text: str,
) -> dict[str, Any]:
    audit_cfg = cfg["audit"]
    sample_path = cfg_path(cfg, "outputs", "sample")
    worksheet_path = cfg_path(cfg, "outputs", "worksheet")
    sample_bytes = sample_text.encode("utf-8")
    worksheet_bytes = worksheet_text.encode("utf-8")
    return {
        "task": audit_cfg["task"],
        "audit_version": audit_cfg["audit_version"],
        "sample_version": audit_cfg["sample_version"],
        "split_version": audit_cfg["split_version"],
        "target_split": audit_cfg["target_split"],
        "seed": int(audit_cfg["seed"]),
        "sample_size": int(audit_cfg["sample_size"]),
        "selection_method": "deterministic SHA-256 ranking without replacement",
        "mandatory_rules": {
            "low_confidence": "any draft aspect has confidence low",
            "rare_aspects": list(audit_cfg["sampling"]["rare_aspects"]),
            "core_no_aspect": "fixed-seed stratified selection from remaining no-aspect test reviews",
            "no_aspect_quotas": dict(audit_cfg["sampling"]["core_no_aspect_quotas"]),
        },
        "counts": sample_info["counts"],
        "diagnostics": sample_info["sampling"],
        "inputs": {
            "annotations": file_record(inputs["paths"]["annotations"]),
            "pool": file_record(inputs["paths"]["pool"]),
            "splits": file_record(inputs["paths"]["splits"]),
            "guidelines": file_record(inputs["paths"]["guidelines"]),
            "config": file_record(Path(cfg["_config_path"])),
        },
        "artifacts": {
            "sample": bytes_record(sample_path, sample_bytes),
            "worksheet": bytes_record(worksheet_path, worksheet_bytes),
        },
        "sample_sha256": sha256_bytes(sample_bytes),
    }


def prepare_artifacts(cfg: dict[str, Any], inputs: dict[str, Any] | None = None) -> dict[str, Any]:
    if inputs is None:
        inputs = load_inputs(cfg)
    sample_rows, sample_info = build_sample(cfg, inputs)
    sample_text = jsonl_text(sample_rows)
    sample_sha256 = sha256_text(sample_text)
    worksheet_data = build_worksheet_data(cfg, inputs, sample_rows, sample_sha256)
    worksheet_errors = validate_worksheet_data(worksheet_data, cfg, sample_rows)
    if worksheet_errors:
        raise AuditError("Worksheet data validation failed:\n" + "\n".join(worksheet_errors[:20]))
    worksheet_text = render_worksheet(worksheet_data)
    sample_manifest = build_sample_manifest(
        cfg,
        inputs,
        sample_rows,
        sample_info,
        sample_text,
        worksheet_text,
    )
    sample_manifest_text = json_text(sample_manifest)
    return {
        "inputs": inputs,
        "sample_rows": sample_rows,
        "sample_info": sample_info,
        "sample_text": sample_text,
        "sample_sha256": sample_sha256,
        "worksheet_data": worksheet_data,
        "worksheet_text": worksheet_text,
        "sample_manifest": sample_manifest,
        "sample_manifest_text": sample_manifest_text,
    }


def prepared_file_specs(cfg: dict[str, Any], prepared: dict[str, Any]) -> list[tuple[Path, str]]:
    return [
        (cfg_path(cfg, "outputs", "sample"), prepared["sample_text"]),
        (cfg_path(cfg, "outputs", "sample_manifest"), prepared["sample_manifest_text"]),
        (cfg_path(cfg, "outputs", "worksheet"), prepared["worksheet_text"]),
    ]


def require_prepared_files(cfg: dict[str, Any], prepared: dict[str, Any]) -> None:
    for path, expected_text in prepared_file_specs(cfg, prepared):
        if not path.exists():
            raise AuditError(f"Prepared artifact missing: {rel_path(path)}; run prepare first")
        actual = path.read_bytes()
        expected = expected_text.encode("utf-8")
        if actual != expected:
            raise AuditError(f"Prepared artifact is stale or modified: {rel_path(path)}; run prepare")


def validate_response_payload(
    response: Any,
    cfg: dict[str, Any],
    inputs: dict[str, Any],
    sample_rows: list[dict[str, Any]],
    sample_sha256: str,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    if not isinstance(response, dict):
        return None, ["response must be a JSON object"]
    audit_cfg = cfg["audit"]
    missing_top = sorted(TOP_RESPONSE_KEYS - set(response))
    extra_top = sorted(set(response) - TOP_RESPONSE_KEYS)
    if missing_top:
        errors.append("response missing top-level field(s): " + ", ".join(missing_top))
    if extra_top:
        errors.append("response has unknown top-level field(s): " + ", ".join(extra_top))
    if response.get("schema_version") != audit_cfg["response_schema_version"]:
        errors.append("response schema_version mismatch")
    if response.get("task") != audit_cfg["task"]:
        errors.append("response task mismatch")
    if response.get("sample_version") != audit_cfg["sample_version"]:
        errors.append("response sample_version mismatch")
    if response.get("sample_sha256") != sample_sha256:
        errors.append("response sample_sha256 mismatch")
    if response.get("reviewer_id") != audit_cfg["reviewer_id"]:
        errors.append("response reviewer_id mismatch")
    if response.get("reviewer_role") != audit_cfg["reviewer_role"]:
        errors.append("response reviewer_role mismatch")
    expected_languages = list(audit_cfg["reviewer_languages"])
    if response.get("reviewer_languages") != expected_languages:
        errors.append("response reviewer_languages mismatch")
    exported_at = response.get("exported_at")
    if not isinstance(exported_at, str) or not exported_at.strip():
        errors.append("response exported_at must be a non-empty timestamp string")
        exported_at_value = ""
    else:
        exported_at_value = exported_at.strip()
        try:
            parsed_time = datetime.fromisoformat(exported_at_value.replace("Z", "+00:00"))
            if parsed_time.tzinfo is None:
                errors.append("response exported_at must include a timezone")
        except ValueError:
            errors.append("response exported_at is not a valid ISO-8601 timestamp")

    raw_decisions = response.get("decisions")
    sample_by_id = {row["review_id"]: row for row in sample_rows}
    normalized_by_id: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()
    if not isinstance(raw_decisions, list):
        errors.append("response decisions must be a list")
        raw_decisions = []
    if len(raw_decisions) != len(sample_rows):
        errors.append(f"response decisions count must be {len(sample_rows)}, got {len(raw_decisions)}")

    for index, raw_decision in enumerate(raw_decisions):
        context = f"decisions[{index}]"
        if not isinstance(raw_decision, dict):
            errors.append(f"{context} must be an object")
            continue
        missing_decision = sorted(DECISION_KEYS - set(raw_decision))
        extra_decision = sorted(set(raw_decision) - DECISION_KEYS)
        if missing_decision:
            errors.append(f"{context} missing field(s): {', '.join(missing_decision)}")
        if extra_decision:
            errors.append(f"{context} has unknown field(s): {', '.join(extra_decision)}")
        if missing_decision or extra_decision:
            continue
        review_id = raw_decision.get("review_id")
        if not isinstance(review_id, str) or review_id not in sample_by_id:
            errors.append(f"{context}: unknown or invalid review_id {review_id!r}")
            continue
        if review_id in seen_ids:
            errors.append(f"{context}: duplicate review_id {review_id}")
            continue
        seen_ids.add(review_id)
        decision = raw_decision.get("decision")
        if decision not in DECISIONS:
            errors.append(f"{context}: invalid decision {decision!r}")
            continue
        reviewer_note = raw_decision.get("reviewer_note")
        if not isinstance(reviewer_note, str):
            errors.append(f"{context}: reviewer_note must be a string")
            reviewer_note = ""
        if len(reviewer_note) > 2000:
            errors.append(f"{context}: reviewer_note exceeds 2000 characters")
        pool_row = inputs["pool"][review_id]
        normalized_aspects, aspect_errors = validate_aspects(
            raw_decision.get("aspects"),
            pool_row["review_text"],
            pool_row["normalized_text"],
            cfg,
            f"{context} ({review_id})",
        )
        if aspect_errors:
            errors.extend(aspect_errors)
            continue
        draft_aspects = inputs["draft_aspects"][review_id]
        same_as_draft = aspects_equal(normalized_aspects, draft_aspects)
        if decision == "approved" and not same_as_draft:
            errors.append(f"{context} ({review_id}): approved aspects must match the draft labels")
        if decision == "corrected" and same_as_draft:
            errors.append(f"{context} ({review_id}): corrected aspects must differ from the draft labels")
        normalized_by_id[review_id] = {
            "review_id": review_id,
            "decision": decision,
            "aspects": normalized_aspects,
            "reviewer_note": reviewer_note.strip(),
        }

    expected_ids = [row["review_id"] for row in sample_rows]
    missing_ids = [review_id for review_id in expected_ids if review_id not in seen_ids]
    if missing_ids:
        errors.append(f"response missing {len(missing_ids)} sample review(s): {', '.join(missing_ids[:10])}")

    if errors:
        return None, errors
    return (
        {
            "schema_version": audit_cfg["response_schema_version"],
            "task": audit_cfg["task"],
            "sample_version": audit_cfg["sample_version"],
            "sample_sha256": sample_sha256,
            "reviewer_id": audit_cfg["reviewer_id"],
            "reviewer_languages": expected_languages,
            "reviewer_role": audit_cfg["reviewer_role"],
            "exported_at": exported_at_value,
            "decisions": [normalized_by_id[review_id] for review_id in expected_ids],
        },
        [],
    )


def change_categories(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> list[str]:
    before_map = aspect_map(before)
    after_map = aspect_map(after)
    categories: set[str] = set()
    for aspect_name in sorted(set(before_map) & set(after_map)):
        left = before_map[aspect_name]
        right = after_map[aspect_name]
        if left["sentiment"] != right["sentiment"]:
            categories.add("sentiment_changed")
        if left["evidence"] != right["evidence"]:
            categories.add("evidence_changed")
        if left["confidence"] != right["confidence"]:
            categories.add("confidence_changed")
        if left["note"] != right["note"]:
            categories.add("note_changed")
    removed = [aspect_name for aspect_name in before_map if aspect_name not in after_map]
    added = [aspect_name for aspect_name in after_map if aspect_name not in before_map]
    for left_name in list(removed):
        for right_name in list(added):
            if (
                before_map[left_name]["evidence"] == after_map[right_name]["evidence"]
                and before_map[left_name]["sentiment"] == after_map[right_name]["sentiment"]
            ):
                categories.add("aspect_remapped")
                removed.remove(left_name)
                added.remove(right_name)
                break
    if removed:
        categories.add("aspect_removed")
    if added:
        categories.add("aspect_added")
    return sorted(categories) if categories else ["no_change"]


def make_stats(
    cfg: dict[str, Any],
    prepared: dict[str, Any],
    normalized_response: dict[str, Any],
    records: list[dict[str, Any]],
    response_bytes: bytes,
) -> dict[str, Any]:
    audit_cfg = cfg["audit"]
    language_order = list(audit_cfg["language_order"])

    def decision_counts(records_subset: list[dict[str, Any]]) -> dict[str, int]:
        counts = Counter(record["decision"] for record in records_subset)
        verified = sum(1 for record in records_subset if record["verified"])
        return {
            "sample": len(records_subset),
            "approved": counts.get("approved", 0),
            "corrected": counts.get("corrected", 0),
            "unsure": counts.get("unsure", 0),
            "verified_for_metrics": verified,
        }

    by_language: dict[str, Any] = {}
    for language in language_order:
        records_language = [record for record in records if record["sample"]["language"] == language]
        verified_language = [record for record in records_language if record["verified"]]
        by_language[language] = {
            **decision_counts(records_language),
            "draft_aspect_rows": sum(len(record["draft_aspects"]) for record in records_language),
            "final_aspect_rows": sum(len(record["final_aspects"]) for record in records_language),
            "verified_final_aspect_rows": sum(len(record["final_aspects"]) for record in verified_language),
            "changed_rows": sum(1 for record in records_language if record["categories"] != ["no_change"]),
        }

    by_group: dict[str, Any] = {}
    for group in SELECTION_GROUPS:
        records_group = [record for record in records if record["sample"]["selection_group"] == group]
        by_group[group] = decision_counts(records_group)

    category_counts: Counter[str] = Counter()
    for record in records:
        for category in record["categories"]:
            category_counts[category] += 1
    draft_aspects_all = [aspect for record in records for aspect in record["draft_aspects"]]
    final_aspects_all = [aspect for record in records for aspect in record["final_aspects"]]
    verified_records = [record for record in records if record["verified"]]
    verified_final_aspects = [aspect for record in verified_records for aspect in record["final_aspects"]]
    draft_with_aspect = sum(1 for record in records if record["draft_aspects"])
    final_with_aspect = sum(1 for record in records if record["final_aspects"])
    verified_with_aspect = sum(1 for record in verified_records if record["final_aspects"])
    notes_present = sum(1 for record in normalized_response["decisions"] if record["reviewer_note"])

    return {
        "task": audit_cfg["task"],
        "audit_version": audit_cfg["audit_version"],
        "sample_version": audit_cfg["sample_version"],
        "reviewer_id": audit_cfg["reviewer_id"],
        "reviewer_role": audit_cfg["reviewer_role"],
        "reviewer_languages": list(audit_cfg["reviewer_languages"]),
        "sample_sha256": prepared["sample_sha256"],
        "response_sha256": sha256_bytes(response_bytes),
        "response_exported_at": normalized_response["exported_at"],
        "decisions": decision_counts(records),
        "by_language": by_language,
        "by_selection_group": by_group,
        "aspect_presence": {
            "draft_with_aspect": draft_with_aspect,
            "draft_no_aspect": len(records) - draft_with_aspect,
            "final_with_aspect": final_with_aspect,
            "final_no_aspect": len(records) - final_with_aspect,
            "verified_with_aspect": verified_with_aspect,
            "verified_no_aspect": len(verified_records) - verified_with_aspect,
        },
        "aspect_rows": {
            "draft_total": len(draft_aspects_all),
            "final_total": len(final_aspects_all),
            "verified_final_total": len(verified_final_aspects),
            "draft_by_aspect": dict(sorted(Counter(aspect["aspect"] for aspect in draft_aspects_all).items())),
            "final_by_aspect": dict(sorted(Counter(aspect["aspect"] for aspect in final_aspects_all).items())),
            "verified_final_by_aspect": dict(
                sorted(Counter(aspect["aspect"] for aspect in verified_final_aspects).items())
            ),
            "draft_by_sentiment": dict(sorted(Counter(aspect["sentiment"] for aspect in draft_aspects_all).items())),
            "final_by_sentiment": dict(sorted(Counter(aspect["sentiment"] for aspect in final_aspects_all).items())),
        },
        "change_category_counts": dict(sorted(category_counts.items())),
        "reviewer_notes_present": notes_present,
        "limitations": [
            "Single student reviewer; no independent second review, adjudication, or inter-annotator agreement.",
            "Sample is enriched for low-confidence and rare-aspect cases; not a prevalence-representative error estimate for all 463 test reviews.",
            "Unsure rows remain unverified and are excluded from verified_for_metrics statistics.",
            "Optional reviewer_note fields are for audit context only and are not model labels.",
        ],
        "sample_manifest_sha256": sha256_text(json_text(prepared["sample_manifest"])),
        "schema_notes": {
            "verified_definition": "decision in {approved, corrected}; unsure is excluded",
            "audit_scope": "single student audit of 60 test reviews; not native-speaker gold_v1",
        },
    }


def make_final_manifest(
    cfg: dict[str, Any],
    inputs: dict[str, Any],
    prepared: dict[str, Any],
    normalized_response: dict[str, Any],
    response_bytes: bytes,
    artifact_texts: dict[str, str],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    artifact_path_keys = {
        "sample": cfg_path(cfg, "outputs", "sample"),
        "sample_manifest": cfg_path(cfg, "outputs", "sample_manifest"),
        "worksheet": cfg_path(cfg, "outputs", "worksheet"),
        "response": cfg_path(cfg, "outputs", "response"),
        "reviewed_subset": cfg_path(cfg, "outputs", "reviewed_subset"),
        "changelog": cfg_path(cfg, "outputs", "changelog"),
        "stats": cfg_path(cfg, "outputs", "stats"),
    }
    artifact_bytes = {
        "sample": prepared["sample_text"].encode("utf-8"),
        "sample_manifest": prepared["sample_manifest_text"].encode("utf-8"),
        "worksheet": prepared["worksheet_text"].encode("utf-8"),
        "response": response_bytes,
        **{key: text.encode("utf-8") for key, text in artifact_texts.items()},
    }
    artifacts = {
        name: bytes_record(artifact_path_keys[name], data)
        for name, data in artifact_bytes.items()
    }
    decisions = Counter(record["decision"] for record in records)
    return {
        "task": cfg["audit"]["task"],
        "audit_version": cfg["audit"]["audit_version"],
        "sample_version": cfg["audit"]["sample_version"],
        "reviewer_id": cfg["audit"]["reviewer_id"],
        "reviewer_role": cfg["audit"]["reviewer_role"],
        "reviewer_languages": list(cfg["audit"]["reviewer_languages"]),
        "status": "student_review_built",
        "inputs": {
            "annotations": file_record(inputs["paths"]["annotations"]),
            "pool": file_record(inputs["paths"]["pool"]),
            "splits": file_record(inputs["paths"]["splits"]),
            "guidelines": file_record(inputs["paths"]["guidelines"]),
            "config": file_record(Path(cfg["_config_path"])),
            "script": file_record(Path(__file__).resolve()),
            "template": file_record(TEMPLATE_PATH),
        },
        "artifacts": artifacts,
        "response": {
            "exported_at": normalized_response["exported_at"],
            "decision_counts": {
                "approved": decisions.get("approved", 0),
                "corrected": decisions.get("corrected", 0),
                "unsure": decisions.get("unsure", 0),
            },
            "verified_for_metrics": sum(1 for record in records if record["verified"]),
        },
        "sample_sha256": prepared["sample_sha256"],
    }


def build_response_derived(
    cfg: dict[str, Any],
    prepared: dict[str, Any],
    normalized_response: dict[str, Any],
    response_bytes: bytes,
) -> dict[str, Any]:
    audit_cfg = cfg["audit"]
    inputs = prepared["inputs"]
    sample_rows = prepared["sample_rows"]
    decision_by_id = {row["review_id"]: row for row in normalized_response["decisions"]}
    exported_at = normalized_response["exported_at"]

    subset_rows: list[dict[str, Any]] = []
    changelog_rows: list[dict[str, Any]] = []
    record_rows: list[dict[str, Any]] = []
    for sample_row in sample_rows:
        review_id = sample_row["review_id"]
        decision_row = decision_by_id[review_id]
        decision = decision_row["decision"]
        draft_aspects = canonical_order(inputs["draft_aspects"][review_id], cfg)
        final_aspects = canonical_order(decision_row["aspects"], cfg)
        categories = change_categories(draft_aspects, final_aspects)
        reviewer_note = decision_row["reviewer_note"]
        verified = decision != "unsure"
        subset_rows.append(
            {
                "sheet_index": sample_row["sheet_index"],
                "review_id": review_id,
                "application": sample_row["application"],
                "language": sample_row["language"],
                "aspects": final_aspects,
                "has_aspect": bool(final_aspects),
                "audit_version": audit_cfg["audit_version"],
                "sample_version": audit_cfg["sample_version"],
                "reviewer_id": audit_cfg["reviewer_id"],
                "review_decision": decision,
                "review_status": f"student_{decision}",
                "verified_for_metrics": verified,
                "reviewed_at": exported_at,
                "reviewer_note": reviewer_note,
                "draft_annotation_version": "absa_v1",
                "draft_review_status": "pending_review",
            }
        )
        changelog_rows.append(
            {
                "sheet_index": sample_row["sheet_index"],
                "review_id": review_id,
                "language": sample_row["language"],
                "selection_group": sample_row["selection_group"],
                "decision": decision,
                "verified_for_metrics": verified,
                "change_categories": categories,
                "draft_aspect_count": len(draft_aspects),
                "final_aspect_count": len(final_aspects),
                "draft_aspects": draft_aspects,
                "final_aspects": final_aspects,
                "reviewer_note": reviewer_note,
            }
        )
        record_rows.append(
            {
                "sample": sample_row,
                "draft_aspects": draft_aspects,
                "final_aspects": final_aspects,
                "decision": decision,
                "verified": verified,
                "categories": categories,
            }
        )

    stats = make_stats(cfg, prepared, normalized_response, record_rows, response_bytes)
    texts = {
        "reviewed_subset": jsonl_text(subset_rows),
        "changelog": jsonl_text(changelog_rows),
        "stats": json_text(stats),
    }
    manifest = make_final_manifest(
        cfg,
        inputs,
        prepared,
        normalized_response,
        response_bytes,
        texts,
        record_rows,
    )
    texts["manifest"] = json_text(manifest)
    return {
        "texts": texts,
        "normalized_response": normalized_response,
        "stats_obj": stats,
    }


def run_prepare(cfg: dict[str, Any]) -> dict[str, Any]:
    prepared = prepare_artifacts(cfg)
    for path, text in prepared_file_specs(cfg, prepared):
        write_text(path, text)
    return {
        "status": "prepared",
        "sample_size": len(prepared["sample_rows"]),
        "sample_path": rel_path(cfg_path(cfg, "outputs", "sample")),
        "sample_manifest_path": rel_path(cfg_path(cfg, "outputs", "sample_manifest")),
        "worksheet_path": rel_path(cfg_path(cfg, "outputs", "worksheet")),
        "sample_sha256": prepared["sample_sha256"],
        "counts": prepared["sample_info"]["counts"],
    }


def load_response_file(path: Path) -> tuple[Any, bytes]:
    if not path.exists():
        raise AuditError(f"Response file not found: {path}")
    raw = path.read_bytes()
    try:
        response = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditError(f"Response file is not valid UTF-8 JSON: {exc}") from exc
    return response, raw


def run_validate_response(cfg: dict[str, Any], response_arg: str | None) -> dict[str, Any]:
    prepared = prepare_artifacts(cfg)
    require_prepared_files(cfg, prepared)
    response_path = resolve_path(response_arg) if response_arg else cfg_path(cfg, "outputs", "response")
    response, _ = load_response_file(response_path)
    normalized, errors = validate_response_payload(
        response,
        cfg,
        prepared["inputs"],
        prepared["sample_rows"],
        prepared["sample_sha256"],
    )
    if errors:
        raise AuditError("Response validation failed:\n" + "\n".join(errors[:50]))
    counts = Counter(decision["decision"] for decision in normalized["decisions"])
    return {
        "status": "valid",
        "response_path": rel_path(response_path),
        "sample_size": len(prepared["sample_rows"]),
        "decisions": {
            "approved": counts.get("approved", 0),
            "corrected": counts.get("corrected", 0),
            "unsure": counts.get("unsure", 0),
            "verified_for_metrics": counts.get("approved", 0) + counts.get("corrected", 0),
        },
    }


def run_build(cfg: dict[str, Any], response_arg: str | None) -> dict[str, Any]:
    prepared = prepare_artifacts(cfg)
    require_prepared_files(cfg, prepared)
    source_response_path = resolve_path(response_arg) if response_arg else cfg_path(cfg, "outputs", "response")
    response, response_bytes = load_response_file(source_response_path)
    normalized, errors = validate_response_payload(
        response,
        cfg,
        prepared["inputs"],
        prepared["sample_rows"],
        prepared["sample_sha256"],
    )
    if errors:
        raise AuditError("Response validation failed:\n" + "\n".join(errors[:50]))
    destination_response = cfg_path(cfg, "outputs", "response")
    destination_response.parent.mkdir(parents=True, exist_ok=True)
    if source_response_path.resolve() != destination_response.resolve():
        destination_response.write_bytes(response_bytes)
    derived = build_response_derived(cfg, prepared, normalized, response_bytes)
    for key in ("reviewed_subset", "changelog", "stats", "manifest"):
        write_text(cfg_path(cfg, "outputs", key), derived["texts"][key])
    return {
        "status": "built",
        "sample_size": len(prepared["sample_rows"]),
        "decisions": derived["stats_obj"]["decisions"],
        "response_path": rel_path(destination_response),
        "reviewed_subset_path": rel_path(cfg_path(cfg, "outputs", "reviewed_subset")),
        "changelog_path": rel_path(cfg_path(cfg, "outputs", "changelog")),
        "stats_path": rel_path(cfg_path(cfg, "outputs", "stats")),
        "manifest_path": rel_path(cfg_path(cfg, "outputs", "manifest")),
        "sample_sha256": prepared["sample_sha256"],
    }


def run_check(cfg: dict[str, Any]) -> dict[str, Any]:
    prepared = prepare_artifacts(cfg)
    errors: list[str] = []
    prepared_status: dict[str, str] = {}
    for label, (path, expected_text) in zip(
        ("sample", "sample_manifest", "worksheet"),
        prepared_file_specs(cfg, prepared),
    ):
        if not path.exists():
            errors.append(f"Prepared artifact missing: {rel_path(path)}")
            prepared_status[label] = "missing"
            continue
        if path.read_bytes() != expected_text.encode("utf-8"):
            errors.append(f"Prepared artifact mismatch: {rel_path(path)}")
            prepared_status[label] = "mismatch"
        else:
            prepared_status[label] = "ok"
    worksheet_data = prepared["worksheet_data"]
    worksheet_errors = validate_worksheet_data(worksheet_data, cfg, prepared["sample_rows"])
    if worksheet_errors:
        errors.extend(worksheet_errors)
    worksheet_text = prepared["worksheet_text"]
    if "http://" in worksheet_text or "https://" in worksheet_text:
        errors.append("Worksheet contains an external URL")
    leak_tokens = ("prediction", "predicted", "logit", "threshold", "selection_group", "selection_reasons")
    embedded = json.dumps(worksheet_data, ensure_ascii=False)
    for token in leak_tokens:
        if token in embedded:
            errors.append(f"Worksheet embedded data contains forbidden leak token: {token}")

    response_path = cfg_path(cfg, "outputs", "response")
    derived_paths = {
        key: cfg_path(cfg, "outputs", key)
        for key in ("reviewed_subset", "changelog", "stats", "manifest")
    }
    if response_path.exists():
        response, response_bytes = load_response_file(response_path)
        normalized, response_errors = validate_response_payload(
            response,
            cfg,
            prepared["inputs"],
            prepared["sample_rows"],
            prepared["sample_sha256"],
        )
        if response_errors:
            errors.extend(response_errors)
            state = "response_invalid"
        else:
            derived = build_response_derived(cfg, prepared, normalized, response_bytes)
            for key, path in derived_paths.items():
                if not path.exists():
                    errors.append(f"Derived artifact missing: {rel_path(path)}")
                    continue
                if path.read_bytes() != derived["texts"][key].encode("utf-8"):
                    errors.append(f"Derived artifact mismatch: {rel_path(path)}")
            state = "student_review_built" if not errors else "student_review_errors"
    else:
        stale = [rel_path(path) for path in derived_paths.values() if path.exists()]
        if stale:
            errors.append("Derived artifacts exist without a response: " + ", ".join(stale))
        state = "prepared_awaiting_student_review" if not errors else "preparing_errors"

    result = {
        "status": state,
        "sample_size": len(prepared["sample_rows"]),
        "prepared_artifacts": prepared_status,
        "protected_inputs": "ok",
        "student_response": "present" if response_path.exists() else "pending",
        "errors": errors,
    }
    if errors:
        raise AuditError(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TASK 013 single-reviewer test audit tooling")
    parser.add_argument("command", choices=["prepare", "validate-response", "build", "check"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--response", default=None)
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.command == "prepare":
            result = run_prepare(cfg)
        elif args.command == "validate-response":
            result = run_validate_response(cfg, args.response)
        elif args.command == "build":
            result = run_build(cfg, args.response)
        else:
            result = run_check(cfg)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except AuditError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
