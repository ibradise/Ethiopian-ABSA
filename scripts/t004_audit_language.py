"""Language-ID audit helper for Stage 2.

--make   : draw a deterministic stratified sample from
           data/processed/play/reviews.jsonl and write a TSV with an empty
           'manual' column.
--score  : read the filled TSV and report per-class precision/recall/F1 and
           overall accuracy.

Usage:
    python scripts/t004_audit_language.py --make
    python scripts/t004_audit_language.py --score
"""

import argparse
import csv
import json
import random
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["am", "om", "en", "mixed", "unknown"]


def audit_paths(cfg):
    processed = ROOT / cfg["paths"]["processed_dir"]
    return (
        processed / "lid_audit_sample.tsv",
        processed / "lid_audit_labeled.tsv",
        processed / "lid_audit_metrics.json",
    )


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def make_sample(cfg):
    sample_path, _, _ = audit_paths(cfg)
    rows = list(load_jsonl(ROOT / cfg["paths"]["processed_dir"] / "reviews.jsonl"))
    rng = random.Random(cfg["seed"])
    per_class = cfg["audit_sample_size"] // len(LABELS)
    by_lang = defaultdict(list)
    for r in rows:
        by_lang[r["language"]].append(r)
    sample = []
    for lang in LABELS:
        pool = sorted(by_lang.get(lang, []), key=lambda r: r["review_id"])
        take = min(per_class, len(pool))
        sample.extend(rng.sample(pool, take))
    sample.sort(key=lambda r: (r["language"], r["review_id"]))
    with open(sample_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["idx", "review_id", "predicted", "manual", "text"])
        for i, r in enumerate(sample, 1):
            text = r["normalized_text"].replace("\t", " ").replace("\n", " ")
            w.writerow([i, r["review_id"], r["language"], "", text])
    print(f"wrote {len(sample)} rows to {sample_path}")


def score(cfg):
    _, labeled_path, metrics_path = audit_paths(cfg)
    rows = []
    with open(labeled_path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("manual"):
                rows.append(r)
    if not rows:
        raise SystemExit("no labeled rows found")
    per_class = defaultdict(Counter)
    correct = 0
    for r in rows:
        pred, gold = r["predicted"], r["manual"]
        per_class[gold]["support"] += 1
        if pred == gold:
            correct += 1
            per_class[gold]["tp"] += 1
        else:
            per_class[pred]["fp"] += 1
            per_class[gold][pred] += 1
    metrics = {}
    for label in LABELS:
        tp = per_class[label]["tp"]
        fp = per_class[label]["fp"]
        support = per_class[label]["support"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[label] = {
            "support": support, "tp": tp, "fp": fp,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        }
    result = {
        "rows": len(rows),
        "accuracy": round(correct / len(rows), 3),
        "per_class": metrics,
        "confusion": {
            f"{gold}->{pred}": n
            for gold in LABELS for pred in LABELS
            if (n := per_class[gold][pred])
        },
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


def rescore(cfg):
    _, labeled_path, _ = audit_paths(cfg)
    from textnorm import detect_language as detect
    by_id = {r["review_id"]: r for r in load_jsonl(
        ROOT / cfg["paths"]["processed_dir"] / "reviews.jsonl")}
    rows = []
    with open(labeled_path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            src = by_id.get(r["review_id"])
            if src is None:
                continue
            r["predicted"] = detect(src["normalized_text"], cfg)
            rows.append(r)
    with open(labeled_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "review_id", "predicted", "manual", "text"],
                           delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    score(cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/t004_cleaning.toml")
    parser.add_argument("--make", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    with open(ROOT / args.config, "rb") as f:
        cfg = tomllib.load(f)
    if args.make:
        make_sample(cfg)
    if args.score:
        score(cfg)
    if args.rescore:
        rescore(cfg)
    if not (args.make or args.score or args.rescore):
        parser.error("choose --make or --score")


if __name__ == "__main__":
    main()
