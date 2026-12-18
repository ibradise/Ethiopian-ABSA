"""TASK 008 helpers: build the annotation pool, merge batches, validate labels.

Usage:
    python scripts/t008_annotation_tools.py make-pool
    python scripts/t008_annotation_tools.py merge --batches DIR
    python scripts/t008_annotation_tools.py validate
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REVIEWS = ROOT / "data/processed/play/reviews.jsonl"
OUT_DIR = ROOT / "data/annotation"
POOL = OUT_DIR / "annotation_pool.jsonl"
ANNOTATIONS = OUT_DIR / "absa_annotations.jsonl"
FLAT = OUT_DIR / "absa_annotations.tsv"
STATS = OUT_DIR / "annotation_stats.json"

TARGET_LANGS = ("am", "mixed", "om")
ASPECTS = [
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
SENTIMENTS = {"positive", "negative", "neutral"}
CONFIDENCE = {"high", "medium", "low"}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def dump_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_pool():
    rows = [r for r in load_jsonl(REVIEWS) if r["language"] in TARGET_LANGS]
    order = {lang: i for i, lang in enumerate(TARGET_LANGS)}
    rows.sort(key=lambda r: (order[r["language"]], r["review_id"]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pool = [
        {
            "review_id": r["review_id"],
            "application": r["application"],
            "language": r["language"],
            "review_text": r["review_text"],
            "normalized_text": r["normalized_text"],
        }
        for r in rows
    ]
    dump_jsonl(POOL, pool)
    counts = Counter(r["language"] for r in pool)
    print(f"wrote {len(pool)} reviews to {POOL} ({dict(sorted(counts.items()))})")


def merge(batches_dir):
    pool = list(load_jsonl(POOL))
    order = {r["review_id"]: i for i, r in enumerate(pool)}
    seen = {}
    for path in sorted(Path(batches_dir).glob("*.jsonl")):
        for rec in load_jsonl(path):
            rid = rec.get("review_id")
            if rid in seen:
                raise SystemExit(f"duplicate review_id {rid} in {path}")
            if rid not in order:
                raise SystemExit(f"unknown review_id {rid} in {path}")
            seen[rid] = rec
    merged = [seen[r["review_id"]] for r in pool if r["review_id"] in seen]
    dump_jsonl(ANNOTATIONS, merged)
    missing = len(pool) - len(merged)
    print(f"merged {len(merged)}/{len(pool)} reviews -> {ANNOTATIONS}; missing={missing}")
    if missing:
        sys.exit(1)


def validate():
    pool = list(load_jsonl(POOL))
    by_id = {r["review_id"]: r for r in pool}
    errors = []
    rows = list(load_jsonl(ANNOTATIONS))
    seen = set()
    stats_lang = defaultdict(Counter)
    aspect_counts = Counter()
    sentiment_counts = Counter()
    aspect_sentiment = defaultdict(Counter)
    confidence_counts = Counter()
    low_conf_reviews = 0
    aspect_rows = 0

    for rec in rows:
        rid = rec.get("review_id")
        if rid not in by_id:
            errors.append(f"unknown review_id {rid}")
            continue
        if rid in seen:
            errors.append(f"duplicate review_id {rid}")
            continue
        seen.add(rid)
        src = by_id[rid]
        if rec.get("application") != src["application"] or rec.get("language") != src["language"]:
            errors.append(f"{rid}: metadata mismatch")
        if rec.get("annotator") != "assistant_draft":
            errors.append(f"{rid}: annotator must be assistant_draft")
        if rec.get("annotation_version") != "absa_v1":
            errors.append(f"{rid}: annotation_version must be absa_v1")
        if rec.get("review_status") != "pending_review":
            errors.append(f"{rid}: review_status must be pending_review")
        aspects = rec.get("aspects")
        if not isinstance(aspects, list):
            errors.append(f"{rid}: aspects must be a list")
            continue
        stats_lang[src["language"]]["reviews"] += 1
        if not aspects:
            stats_lang[src["language"]]["no_aspect"] += 1
        else:
            stats_lang[src["language"]]["with_aspect"] += 1
        seen_aspects = set()
        low = False
        for a in aspects:
            if not isinstance(a, dict):
                errors.append(f"{rid}: aspect entry must be object")
                continue
            asp = a.get("aspect")
            sent = a.get("sentiment")
            ev = a.get("evidence")
            conf = a.get("confidence")
            if asp not in ASPECTS:
                errors.append(f"{rid}: bad aspect {asp!r}")
                continue
            if asp in seen_aspects:
                errors.append(f"{rid}: duplicate aspect {asp}")
            seen_aspects.add(asp)
            if sent not in SENTIMENTS:
                errors.append(f"{rid}: bad sentiment {sent!r} for {asp}")
            if conf not in CONFIDENCE:
                errors.append(f"{rid}: bad confidence {conf!r} for {asp}")
            if not isinstance(ev, str) or not ev.strip():
                errors.append(f"{rid}: missing evidence for {asp}")
            elif ev not in src["review_text"] and ev not in src["normalized_text"]:
                errors.append(f"{rid}: evidence not found in text for {asp}: {ev!r}")
            if asp == "other" and not str(a.get("note", "")).strip():
                errors.append(f"{rid}: aspect 'other' needs a note")
            aspect_rows += 1
            aspect_counts[asp] += 1
            sentiment_counts[sent] += 1
            aspect_sentiment[asp][sent] += 1
            confidence_counts[conf] += 1
            if conf == "low":
                low = True
        if low:
            low_conf_reviews += 1

    missing = [r["review_id"] for r in pool if r["review_id"] not in seen]
    if missing:
        errors.append(f"missing {len(missing)} reviews (e.g. {missing[:5]})")

    if errors:
        print(f"INVALID: {len(errors)} error(s)")
        for e in errors[:30]:
            print(" -", e)
        sys.exit(1)

    with open(FLAT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["review_id", "application", "language", "aspect", "sentiment",
                    "evidence", "confidence", "note"])
        for rec in sorted(rows, key=lambda r: [r["review_id"]]):
            src = by_id[rec["review_id"]]
            if not rec["aspects"]:
                w.writerow([rec["review_id"], src["application"], src["language"],
                            "none", "none", "", "", ""])
            for a in rec["aspects"]:
                w.writerow([rec["review_id"], src["application"], src["language"],
                            a["aspect"], a["sentiment"], a["evidence"], a["confidence"],
                            a.get("note", "")])

    stats = {
        "reviews": len(rows),
        "reviews_with_aspect": sum(1 for r in rows if r["aspects"]),
        "reviews_no_aspect": sum(1 for r in rows if not r["aspects"]),
        "aspect_rows": aspect_rows,
        "languages": {lang: dict(stats_lang[lang]) for lang in TARGET_LANGS},
        "aspect_counts": dict(sorted(aspect_counts.items())),
        "sentiment_counts": dict(sorted(sentiment_counts.items())),
        "aspect_sentiment": {
            a: dict(sorted(c.items())) for a, c in sorted(aspect_sentiment.items())
        },
        "confidence_counts": dict(sorted(confidence_counts.items())),
        "low_confidence_reviews": low_conf_reviews,
    }
    with open(STATS, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"VALID: {len(rows)} reviews, {aspect_rows} aspect rows, "
          f"no_aspect={stats['reviews_no_aspect']}, low_conf_reviews={low_conf_reviews}")
    print(f"wrote {FLAT} and {STATS}")


def validate_batch(input_path, annotations_path):
    pool = list(load_jsonl(input_path))
    by_id = {r["review_id"]: r for r in pool}
    errors = []
    seen = set()
    for rec in load_jsonl(annotations_path):
        rid = rec.get("review_id")
        if rid not in by_id:
            errors.append(f"unknown review_id {rid}")
            continue
        if rid in seen:
            errors.append(f"duplicate review_id {rid}")
            continue
        seen.add(rid)
        src = by_id[rid]
        if rec.get("application") != src["application"] or rec.get("language") != src["language"]:
            errors.append(f"{rid}: metadata mismatch")
        if rec.get("annotator") != "assistant_draft":
            errors.append(f"{rid}: annotator must be assistant_draft")
        if rec.get("annotation_version") != "absa_v1":
            errors.append(f"{rid}: annotation_version must be absa_v1")
        if rec.get("review_status") != "pending_review":
            errors.append(f"{rid}: review_status must be pending_review")
        aspects = rec.get("aspects")
        if not isinstance(aspects, list):
            errors.append(f"{rid}: aspects must be list")
            continue
        seen_aspects = set()
        for a in aspects:
            asp, sent = a.get("aspect"), a.get("sentiment")
            ev, conf = a.get("evidence"), a.get("confidence")
            if asp not in ASPECTS:
                errors.append(f"{rid}: bad aspect {asp!r}")
            if asp in seen_aspects:
                errors.append(f"{rid}: duplicate aspect {asp}")
            seen_aspects.add(asp)
            if sent not in SENTIMENTS:
                errors.append(f"{rid}: bad sentiment {sent!r}")
            if conf not in CONFIDENCE:
                errors.append(f"{rid}: bad confidence {conf!r}")
            if not isinstance(ev, str) or not ev.strip():
                errors.append(f"{rid}: missing evidence")
            elif ev not in src["review_text"] and ev not in src["normalized_text"]:
                errors.append(f"{rid}: evidence not found: {ev!r}")
            if asp == "other" and not str(a.get("note", "")).strip():
                errors.append(f"{rid}: other needs note")
    missing = [r["review_id"] for r in pool if r["review_id"] not in seen]
    if missing:
        errors.append(f"missing {len(missing)} reviews")
    if errors:
        print(f"BATCH INVALID: {len(errors)} error(s)")
        for e in errors[:25]:
            print(" -", e)
        sys.exit(1)
    print(f"BATCH OK: {len(seen)} reviews validated")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make-pool")
    m = sub.add_parser("merge")
    m.add_argument("--batches", required=True)
    sub.add_parser("validate")
    vb = sub.add_parser("validate-batch")
    vb.add_argument("--input", required=True)
    vb.add_argument("--annotations", required=True)
    args = parser.parse_args()
    if args.cmd == "make-pool":
        make_pool()
    elif args.cmd == "merge":
        merge(args.batches)
    elif args.cmd == "validate":
        validate()
    elif args.cmd == "validate-batch":
        validate_batch(args.input, args.annotations)


if __name__ == "__main__":
    main()
