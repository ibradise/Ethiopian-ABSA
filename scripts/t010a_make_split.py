from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "t010a_split.toml"
ASPECTS = (
    "app_performance",
    "customer_service",
    "delivery_experience",
    "other",
    "payment_experience",
    "product_quality",
    "reliability",
    "security",
    "transaction_speed",
    "ui",
)
SENTIMENTS = ("negative", "neutral", "positive")
CONFIDENCE = ("high", "low", "medium")
LANGUAGES = ("am", "mixed", "om")


def load_config(config_path: str | None = None) -> tuple[dict, Path]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not path.is_absolute():
        path = ROOT / path
    with path.open("rb") as handle:
        return tomllib.load(handle), path


def cfg_path(cfg: dict, key: str) -> Path:
    path = Path(cfg["paths"][key])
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


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"invalid JSON in {path}:{line_number}: {exc}") from exc
    return rows


def largest_remainder(total: int, ratios: list[float]) -> list[int]:
    raw = [total * ratio for ratio in ratios]
    floors = [int(math.floor(value)) for value in raw]
    remaining = total - sum(floors)
    order = sorted(
        range(len(ratios)),
        key=lambda index: (-(raw[index] - floors[index]), index),
    )
    for index in order[:remaining]:
        floors[index] += 1
    return floors


def validate_taxonomy(ann: dict, records: list[dict]) -> None:
    if ann["language"] not in LANGUAGES:
        raise SystemExit(f"unknown language for {ann['review_id']}: {ann['language']}")
    if not isinstance(ann.get("aspects"), list):
        raise SystemExit(f"aspects is not a list for {ann['review_id']}")
    for item in ann["aspects"]:
        if item.get("aspect") not in ASPECTS:
            raise SystemExit(f"unknown aspect for {ann['review_id']}: {item.get('aspect')}")
        if item.get("sentiment") not in SENTIMENTS:
            raise SystemExit(
                f"unknown sentiment for {ann['review_id']}: {item.get('sentiment')}"
            )
        if item.get("confidence") not in CONFIDENCE:
            raise SystemExit(
                f"unknown confidence for {ann['review_id']}: {item.get('confidence')}"
            )


def load_sources(cfg: dict) -> tuple[list[dict], dict]:
    ann_path = cfg_path(cfg, "annotations")
    pool_path = cfg_path(cfg, "pool")
    ann_rows = load_jsonl(ann_path)
    pool_rows = load_jsonl(pool_path)

    ann_by_id = {}
    for row in ann_rows:
        review_id = row.get("review_id")
        if not isinstance(review_id, str) or not review_id:
            raise SystemExit("annotation row with missing review_id")
        if review_id in ann_by_id:
            raise SystemExit(f"duplicate annotation review_id: {review_id}")
        ann_by_id[review_id] = row

    pool_by_id = {}
    for row in pool_rows:
        review_id = row.get("review_id")
        if not isinstance(review_id, str) or not review_id:
            raise SystemExit("pool row with missing review_id")
        if review_id in pool_by_id:
            raise SystemExit(f"duplicate pool review_id: {review_id}")
        pool_by_id[review_id] = row

    if set(ann_by_id) != set(pool_by_id):
        missing_in_pool = sorted(set(ann_by_id) - set(pool_by_id))
        missing_in_ann = sorted(set(pool_by_id) - set(ann_by_id))
        raise SystemExit(
            "annotation/pool mismatch: "
            f"missing_in_pool={len(missing_in_pool)} missing_in_annotations={len(missing_in_ann)}"
        )

    records = []
    for review_id in sorted(ann_by_id):
        ann = ann_by_id[review_id]
        pool = pool_by_id[review_id]
        validate_taxonomy(ann, records)
        if ann["language"] != pool.get("language"):
            raise SystemExit(f"language mismatch for {review_id}")
        if ann["application"] != pool.get("application"):
            raise SystemExit(f"application mismatch for {review_id}")
        normalized_text = pool.get("normalized_text")
        if not isinstance(normalized_text, str) or not normalized_text:
            raise SystemExit(f"missing normalized_text for {review_id}")
        aspects = ann["aspects"]
        labels = {
            f"language:{ann['language']}",
            f"has_aspect:{'yes' if aspects else 'no'}",
        }
        for item in aspects:
            labels.add(f"aspect:{item['aspect']}")
            labels.add(f"aspect_sentiment:{item['aspect']}:{item['sentiment']}")
        records.append(
            {
                "review_id": review_id,
                "application": ann["application"],
                "language": ann["language"],
                "normalized_text": normalized_text,
                "aspects": aspects,
                "has_aspect": bool(aspects),
                "labels": sorted(labels),
            }
        )

    source_info = {
        "annotations": {
            "path": rel_path(ann_path),
            "sha256": sha256_file(ann_path),
            "rows": len(ann_rows),
        },
        "pool": {
            "path": rel_path(pool_path),
            "sha256": sha256_file(pool_path),
            "rows": len(pool_rows),
        },
    }
    return records, source_info


def build_groups(records: list[dict]) -> list[dict]:
    by_text = defaultdict(list)
    for index, record in enumerate(records):
        by_text[record["normalized_text"]].append(index)

    groups = []
    for text, indexes in sorted(
        by_text.items(),
        key=lambda item: (min(records[index]["review_id"] for index in item[1]), item[0]),
    ):
        members = sorted(indexes, key=lambda index: records[index]["review_id"])
        label_counts = Counter()
        for index in members:
            for label in records[index]["labels"]:
                label_counts[label] += 1
        groups.append(
            {
                "members": members,
                "size": len(members),
                "label_counts": dict(sorted(label_counts.items())),
            }
        )
    return groups


def assign_groups(
    groups: list[dict],
    targets: list[int],
    ratios: list[float],
    seed: int,
) -> list[int]:
    label_totals = Counter()
    for group in groups:
        for label, count in group["label_counts"].items():
            label_totals[label] += count

    desired = {
        label: largest_remainder(total, ratios)
        for label, total in sorted(label_totals.items())
    }
    by_label = defaultdict(list)
    for group_id, group in enumerate(groups):
        for label in group["label_counts"]:
            by_label[label].append(group_id)

    split_count = len(targets)
    assigned_total = [0] * split_count
    assigned_label = {
        label: [0] * split_count for label in label_totals
    }
    remaining_label_counts = dict(label_totals)
    unassigned = set(range(len(groups)))
    group_split = [-1] * len(groups)
    rng = random.Random(seed)

    while unassigned:
        active_labels = [
            label
            for label in sorted(remaining_label_counts)
            if remaining_label_counts[label] > 0
        ]
        if not active_labels:
            raise RuntimeError("unassigned groups remain but no active labels")
        minimum = min(remaining_label_counts[label] for label in active_labels)
        tied = [
            label
            for label in active_labels
            if remaining_label_counts[label] == minimum
        ]
        chosen_label = rng.choice(tied)
        candidates = [
            group_id
            for group_id in by_label[chosen_label]
            if group_id in unassigned
        ]
        if not candidates:
            raise RuntimeError(f"no unassigned groups for label {chosen_label}")
        rng.shuffle(candidates)

        for group_id in candidates:
            if group_id not in unassigned:
                continue
            group = groups[group_id]
            size = group["size"]
            best_split = None
            best_key = None
            for split_index in range(split_count):
                if assigned_total[split_index] + size > targets[split_index]:
                    continue
                score = 0.0
                for label, count in group["label_counts"].items():
                    score += count * (
                        desired[label][split_index]
                        - assigned_label[label][split_index]
                    ) / targets[split_index]
                projected_fill = (assigned_total[split_index] + size) / targets[split_index]
                key = (score, -projected_fill, -split_index)
                if best_key is None or key > best_key:
                    best_key = key
                    best_split = split_index
            if best_split is None:
                raise RuntimeError(f"no split has capacity for group {group_id}")
            group_split[group_id] = best_split
            assigned_total[best_split] += size
            for label, count in group["label_counts"].items():
                assigned_label[label][best_split] += count
                remaining_label_counts[label] -= count
            unassigned.remove(group_id)

    if assigned_total != targets:
        raise RuntimeError(f"split capacities not filled: {assigned_total} != {targets}")
    return group_split


def build_split_map(
    records: list[dict],
    groups: list[dict],
    targets: list[int],
    ratios: list[float],
    seed: int,
) -> dict[str, int]:
    group_split = assign_groups(groups, targets, ratios, seed)
    split_by_id = {}
    for group_id, group in enumerate(groups):
        split_index = group_split[group_id]
        for record_index in group["members"]:
            split_by_id[records[record_index]["review_id"]] = split_index
    if len(split_by_id) != len(records):
        raise RuntimeError("split map does not cover every review")
    return split_by_id


def build_manifest(
    records: list[dict],
    split_by_id: dict[str, int],
    split_names: list[str],
    version: str,
) -> list[dict]:
    order = {name: index for index, name in enumerate(split_names)}
    rows = []
    for record in records:
        split_name = split_names[split_by_id[record["review_id"]]]
        rows.append(
            {
                "application": record["application"],
                "has_aspect": record["has_aspect"],
                "language": record["language"],
                "review_id": record["review_id"],
                "split": split_name,
                "split_version": version,
            }
        )
    rows.sort(key=lambda row: (order[row["split"]], row["review_id"]))
    return rows


def build_checks(
    cfg: dict,
    records: list[dict],
    groups: list[dict],
    manifest: list[dict],
    split_by_id: dict[str, int],
    split_names: list[str],
    targets: list[int],
) -> tuple[dict, int]:
    review_ids = [row["review_id"] for row in manifest]
    counts = {name: 0 for name in split_names}
    for row in manifest:
        counts[row["split"]] += 1

    ids_by_split = {
        name: {row["review_id"] for row in manifest if row["split"] == name}
        for name in split_names
    }
    text_splits = defaultdict(set)
    for record in records:
        text_splits[record["normalized_text"]].add(split_by_id[record["review_id"]])
    duplicate_groups = sum(1 for group in groups if group["size"] > 1)

    ids_disjoint = True
    for i, left in enumerate(split_names):
        for right in split_names[i + 1 :]:
            if ids_by_split[left] & ids_by_split[right]:
                ids_disjoint = False

    expected_counts = cfg["validation"]["expected_counts"]
    expected_total = int(cfg["validation"]["expected_total"])
    frozen_splits = list(cfg["split"]["frozen_splits"])

    checks = {
        "annotation_rows_match_expected_total": len(records) == expected_total,
        "manifest_rows_match_expected_total": len(manifest) == expected_total,
        "manifest_review_ids_unique": len(review_ids) == len(set(review_ids)),
        "every_annotation_covered_exactly_once": set(review_ids)
        == {record["review_id"] for record in records},
        "counts_match_targets": counts
        == {name: targets[index] for index, name in enumerate(split_names)},
        "counts_match_config_expected": all(
            counts.get(name) == int(expected_counts[name]) for name in split_names
        )
        and set(expected_counts) == set(split_names),
        "no_review_id_cross_split": ids_disjoint,
        "no_normalized_text_cross_split": all(
            len(splits) == 1 for splits in text_splits.values()
        ),
        "duplicate_text_groups_kept_together": all(
            len({split_by_id[records[index]["review_id"]] for index in group["members"]}) == 1
            for group in groups
            if group["size"] > 1
        ),
        "test_marked_frozen": "test" in frozen_splits and counts.get("test", 0) > 0,
    }
    return checks, duplicate_groups


def build_stats(
    cfg: dict,
    config_path: Path,
    records: list[dict],
    groups: list[dict],
    manifest: list[dict],
    split_by_id: dict[str, int],
    split_names: list[str],
    targets: list[int],
    source_info: dict,
    checks: dict,
    duplicate_groups: int,
    manifest_text: str,
) -> dict:
    ratios = [float(value) for value in cfg["split"]["ratios"]]
    apps = sorted({record["application"] for record in records})
    counts = {name: 0 for name in split_names}
    languages = {
        name: {language: 0 for language in sorted(LANGUAGES)} for name in split_names
    }
    has_aspect = {
        name: {"no_aspect": 0, "with_aspect": 0} for name in split_names
    }
    aspects = {
        name: {aspect: 0 for aspect in sorted(ASPECTS)} for name in split_names
    }
    sentiments = {
        name: {sentiment: 0 for sentiment in sorted(SENTIMENTS)}
        for name in split_names
    }
    confidence = {
        name: {level: 0 for level in sorted(CONFIDENCE)} for name in split_names
    }
    applications = {
        name: {app: 0 for app in apps} for name in split_names
    }
    aspect_sentiments = {
        name: {
            aspect: {sentiment: 0 for sentiment in sorted(SENTIMENTS)}
            for aspect in sorted(ASPECTS)
        }
        for name in split_names
    }

    for record in records:
        split_name = split_names[split_by_id[record["review_id"]]]
        counts[split_name] += 1
        languages[split_name][record["language"]] += 1
        applications[split_name][record["application"]] += 1
        if record["has_aspect"]:
            has_aspect[split_name]["with_aspect"] += 1
        else:
            has_aspect[split_name]["no_aspect"] += 1
        for item in record["aspects"]:
            aspect = item["aspect"]
            sentiment = item["sentiment"]
            level = item["confidence"]
            aspects[split_name][aspect] += 1
            sentiments[split_name][sentiment] += 1
            confidence[split_name][level] += 1
            aspect_sentiments[split_name][aspect][sentiment] += 1

    stats = {
        "aspect_sentiments": aspect_sentiments,
        "aspects": aspects,
        "applications": applications,
        "aspects_present_by_split": {
            name: sum(1 for value in aspects[name].values() if value > 0)
            for name in split_names
        },
        "checks": checks,
        "confidence": confidence,
        "config": {
            "path": rel_path(config_path),
            "sha256": sha256_file(config_path),
        },
        "counts": counts,
        "frozen_splits": list(cfg["split"]["frozen_splits"]),
        "has_aspect": has_aspect,
        "languages": languages,
        "manifest": {
            "path": rel_path(cfg_path(cfg, "manifest")),
            "rows": len(manifest),
            "sha256": sha256_text(manifest_text),
        },
        "normalized_text_duplicate_groups": duplicate_groups,
        "ratios": ratios,
        "seed": int(cfg["split"]["seed"]),
        "sentiments": sentiments,
        "source": source_info,
        "split_names": list(split_names),
        "split_version": cfg["split"]["version"],
        "target_counts": {
            name: targets[index] for index, name in enumerate(split_names)
        },
        "test_policy": (
            "Test split is frozen for final evaluation only. Do not use it for "
            "tokenizer or vocabulary choices, MLM adaptation, hyperparameter "
            "tuning, or model selection."
        ),
    }
    return stats


def serialize_manifest(rows: list[dict]) -> str:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in rows
    )


def serialize_stats(stats: dict) -> str:
    return json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def build_outputs(cfg: dict, config_path: Path) -> tuple[str, str]:
    split_names = list(cfg["split"]["names"])
    ratios = [float(value) for value in cfg["split"]["ratios"]]
    if len(split_names) != len(ratios) or not math.isclose(sum(ratios), 1.0):
        raise SystemExit("split names/ratios are invalid")
    if split_names != ["train", "validation", "test"]:
        raise SystemExit(f"unexpected split names: {split_names}")

    records, source_info = load_sources(cfg)
    groups = build_groups(records)
    targets = largest_remainder(len(records), ratios)
    split_by_id = build_split_map(
        records, groups, targets, ratios, int(cfg["split"]["seed"])
    )
    manifest = build_manifest(
        records, split_by_id, split_names, cfg["split"]["version"]
    )
    checks, duplicate_groups = build_checks(
        cfg, records, groups, manifest, split_by_id, split_names, targets
    )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"split validation checks failed: {failed}")

    manifest_text = serialize_manifest(manifest)
    stats = build_stats(
        cfg,
        config_path,
        records,
        groups,
        manifest,
        split_by_id,
        split_names,
        targets,
        source_info,
        checks,
        duplicate_groups,
        manifest_text,
    )
    stats_text = serialize_stats(stats)
    return manifest_text, stats_text


def check_deterministic(cfg: dict, config_path: Path) -> tuple[str, str]:
    first = build_outputs(cfg, config_path)
    second = build_outputs(cfg, config_path)
    if first != second:
        raise SystemExit("non-deterministic split output detected on repeated build")
    return first


def cmd_make(args) -> None:
    cfg, config_path = load_config(args.config)
    manifest_text, stats_text = check_deterministic(cfg, config_path)
    manifest_path = cfg_path(cfg, "manifest")
    stats_path = cfg_path(cfg, "stats")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(manifest_text, encoding="utf-8")
    stats_path.write_text(stats_text, encoding="utf-8")
    stats = json.loads(stats_text)
    counts = stats["counts"]
    print(
        f"wrote {stats['manifest']['rows']} rows: "
        f"train={counts['train']} validation={counts['validation']} test={counts['test']}"
    )
    print(f"wrote {rel_path(manifest_path)}")
    print(f"wrote {rel_path(stats_path)}")


def cmd_validate(args) -> None:
    cfg, config_path = load_config(args.config)
    manifest_path = cfg_path(cfg, "manifest")
    stats_path = cfg_path(cfg, "stats")
    if not manifest_path.exists() or not stats_path.exists():
        raise SystemExit("split outputs do not exist; run the make command first")
    expected_manifest, expected_stats = check_deterministic(cfg, config_path)
    existing_manifest = manifest_path.read_text(encoding="utf-8")
    existing_stats = stats_path.read_text(encoding="utf-8")
    if existing_manifest != expected_manifest:
        raise SystemExit("manifest does not match deterministic recomputation")
    if existing_stats != expected_stats:
        raise SystemExit("stats do not match deterministic recomputation")
    stats = json.loads(existing_stats)
    counts = stats["counts"]
    print(
        f"validation OK: {stats['manifest']['rows']} rows; "
        f"train={counts['train']} validation={counts['validation']} test={counts['test']}; "
        f"checks={len(stats['checks'])} passed"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate the TASK 010A ABSA split")
    parser.add_argument("--config", help="path to split TOML config")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("make", help="create the split manifest and stats")
    subparsers.add_parser("validate", help="validate existing split artifacts")
    args = parser.parse_args()
    if args.command == "make":
        cmd_make(args)
    else:
        cmd_validate(args)


if __name__ == "__main__":
    main()
