"""Stage 1 (external): fetch pinned Amharic/Oromo benchmark datasets.

Downloads raw files from Hugging Face at a pinned commit, verifies row counts,
filters to Amharic/Oromo, and builds a normalized, deduplicated external corpus
for tokenizer/MLM use. Raw payloads and the derived corpus are not tracked by
git; manifests and checksums are.

Usage:
    python scripts/t005_fetch_external.py
    python scripts/t005_fetch_external.py --refresh
    python scripts/t005_fetch_external.py --verify
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
import tomllib
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from textnorm import (
    ETHIOPIC_RE,
    LATIN_RE,
    is_noise,
    normalize_qubee,
    normalize_text,
)

ROOT = Path(__file__).resolve().parent.parent
NAMESPACE = uuid.UUID("2f7c1d94-6b3a-4e58-8d0f-7a91c3e5b642")
USER_AGENT = "ethiopian-absa/1.0 (course project; external data fetch)"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_checksums(path):
    sums = {}
    p = Path(path)
    if not p.exists():
        return sums
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        sums[name.strip()] = digest
    return sums


def source_url(ds, remote_path):
    if ds.get("source", "huggingface") == "github":
        return f"https://raw.githubusercontent.com/{ds['repo_id']}/{ds['revision']}/{remote_path}"
    return f"https://huggingface.co/datasets/{ds['repo_id']}/resolve/{ds['revision']}/{remote_path}"


def download_file(ds, remote_path, dest, force, old_sums):
    rel = dest.relative_to(ROOT).as_posix()
    if dest.exists() and not force:
        digest = sha256_file(dest)
        if old_sums.get(rel) == digest:
            return digest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = source_url(ds, remote_path)
    last_error = None
    for attempt in range(4):
        req = Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urlopen(req, timeout=300) as resp, open(dest, "wb") as f:
                head = resp.read(64)
                if head.startswith(b"version https://git-lfs"):
                    raise SystemExit(f"LFS pointer received for {remote_path}; add a fetcher for LFS files")
                f.write(head)
                shutil.copyfileobj(resp, f)
            return sha256_file(dest)
        except (TimeoutError, OSError) as exc:
            last_error = exc
            if dest.exists():
                dest.unlink()
            if attempt < 3:
                time.sleep(2 * (attempt + 1))
    raise SystemExit(f"download failed for {remote_path}: {last_error}")


def read_table(path, fmt):
    sep = "\t" if fmt == "tsv" else ","
    try:
        return pd.read_csv(
            path, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8"
        )
    except Exception as exc:  # noqa: BLE001 - surface the file and cause
        raise SystemExit(f"failed to parse {path}: {exc}")


def check_columns(df, path, required):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing}; found {list(df.columns)}")


def extract_labels(row, ds):
    if ds.get("label_fields"):
        labels = {}
        for name in ds["label_fields"]:
            value = str(row[name]).strip()
            labels[name] = int(value) if value.lstrip("-").isdigit() else value
        return labels
    if ds.get("label_field"):
        return {"label": row[ds["label_field"]]}
    return None


def normalized(text):
    out = normalize_text(text)
    if LATIN_RE.search(out) or ETHIOPIC_RE.search(out):
        out = normalize_qubee(out) if not ETHIOPIC_RE.search(out) else out
    return out


def fetch_file(ds, f, cfg, run_id, force, old_sums):
    slug = ds["slug"]
    revision = ds["revision"]
    config = f["config"]
    split = f["split"]
    suffix = Path(f["path"]).suffix
    dest = ROOT / cfg["paths"]["raw_dir"] / slug / config / f"{split}{suffix}"

    digest = download_file(ds, f["path"], dest, force, old_sums)
    df = read_table(dest, ds["format"])

    required = [ds["text_field"]]
    for key in ("id_field", "label_field", "language_field"):
        if ds.get(key):
            required.append(ds[key])
    required.extend(ds.get("label_fields", []))
    check_columns(df, dest, required)

    raw_rows = len(df)
    if raw_rows != f["expected_rows"]:
        yield ("row_mismatch", slug, config, split, raw_rows, f["expected_rows"])

    raw_lang_counts = Counter()
    target_counts = Counter()
    kept_counts = Counter()
    records = []
    drops = []
    language_field = ds.get("language_field")
    language_map = {k.lower(): v for k, v in ds.get("language_map", {}).items()}

    for idx, row in enumerate(df.to_dict("records")):
        text = str(row[ds["text_field"]])
        if language_field:
            source_lang = str(row[language_field]).strip().lower()
            raw_lang_counts[source_lang] += 1
            language = language_map.get(source_lang)
            if language is None:
                continue
        else:
            language = f["language"]
            raw_lang_counts[language] = raw_rows

        source_id = str(row[ds["id_field"]]) if ds.get("id_field") else f"{split}:{idx}"
        record_id = str(uuid.uuid5(NAMESPACE, f"{slug}:{config}:{split}:{source_id}"))
        target_counts[language] += 1
        norm = normalized(text)
        reason = is_noise(norm, cfg["min_chars"])
        if reason:
            drops.append({
                "record_id": record_id,
                "source_dataset": ds["repo_id"],
                "source_config": config,
                "source_split": split,
                "dropped_reason": reason,
                "duplicate_of": None,
                "normalized_text": norm,
            })
            continue

        kept_counts[language] += 1
        records.append({
            "record_id": record_id,
            "text": text,
            "normalized_text": norm,
            "language": language,
            "source_dataset": ds["repo_id"],
            "source_revision": revision,
            "source_config": config,
            "source_split": split,
            "source_id": source_id,
            "task": ds["task"],
            "labels": extract_labels(row, ds),
            "license": ds["license"],
            "normalization_version": cfg["normalization_version"],
            "external_fetch_run_id": run_id,
        })

    expected_kept = {k: int(v) for k, v in f["expected_kept"].items()}
    if dict(target_counts) != expected_kept:
        yield ("kept_mismatch", slug, config, split, dict(target_counts), expected_kept)

    entry = {
        "config": config,
        "split": split,
        "path": f["path"],
        "file": dest.relative_to(ROOT).as_posix(),
        "sha256": digest,
        "bytes": dest.stat().st_size,
        "rows": raw_rows,
        "language_counts": dict(sorted(raw_lang_counts.items())),
        "target": dict(sorted(target_counts.items())),
        "kept": dict(sorted(kept_counts.items())),
    }
    yield ("data", entry, records, drops)


def build_corpus(cfg, run_id, fetched_datasets):
    precedence = {ds["slug"]: ds["precedence"] for ds in cfg["datasets"]}
    repo_slug = {ds["repo_id"]: ds["slug"] for ds in cfg["datasets"]}

    records = []
    dropped = []
    for item in fetched_datasets:
        records.extend(item["records"])
        dropped.extend(item["drops"])

    records.sort(key=lambda r: (
        precedence[repo_slug[r["source_dataset"]]],
        r["source_dataset"],
        r["source_config"],
        r["source_split"],
        r["source_id"],
    ))

    seen = {}
    kept = []
    overlap = Counter()
    for rec in records:
        norm = rec["normalized_text"]
        if norm in seen:
            winner = seen[norm]
            dropped.append({
                "record_id": rec["record_id"],
                "source_dataset": rec["source_dataset"],
                "source_config": rec["source_config"],
                "source_split": rec["source_split"],
                "dropped_reason": "duplicate_text",
                "duplicate_of": winner["record_id"],
                "normalized_text": norm,
            })
            overlap[(winner["source_dataset"], rec["source_dataset"])] += 1
            continue
        seen[norm] = rec
        kept.append(rec)

    kept.sort(key=lambda r: r["record_id"])
    dropped.sort(key=lambda d: d["record_id"])

    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    with open(ROOT / cfg["paths"]["corpus"], "w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    with open(ROOT / cfg["paths"]["dropped"], "w", encoding="utf-8") as f:
        for d in dropped:
            f.write(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n")

    return kept, dropped, overlap


def write_outputs(cfg, run_id, config_hash, fetched_datasets, kept, dropped, overlap,
                  checksums, mismatches):
    manifests_dir = ROOT / cfg["paths"]["manifest_dir"]
    manifests_dir.mkdir(parents=True, exist_ok=True)
    for item in fetched_datasets:
        manifest = {
            "slug": item["slug"],
            "dataset": item["repo_id"],
            "revision": item["revision"],
            "license": item["license"],
            "task": item["task"],
            "fetch_version": cfg["fetch_version"],
            "fetch_run_id": run_id,
            "fetched_at": item["fetched_at"],
            "raw_rows": sum(e["rows"] for e in item["files"]),
            "target_rows": sum(sum(e["target"].values()) for e in item["files"]),
            "kept_before_dedupe": sum(sum(e["kept"].values()) for e in item["files"]),
            "files": item["files"],
        }
        with open(manifests_dir / f"{item['slug']}.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False, sort_keys=True)

    sums_path = ROOT / cfg["paths"]["checksums"]
    sums_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sums_path, "w", encoding="utf-8") as f:
        for name in sorted(checksums):
            f.write(f"{checksums[name]}  {name}\n")

    dropped_reasons = Counter(d["dropped_reason"] for d in dropped)
    raw_lang = Counter()
    for item in fetched_datasets:
        for entry in item["files"]:
            raw_lang.update(entry["language_counts"])
    kept_lang = Counter(rec["language"] for rec in kept)

    stats = {
        "external_fetch_run_id": run_id,
        "fetch_version": cfg["fetch_version"],
        "config_hash": config_hash,
        "normalization_version": cfg["normalization_version"],
        "built_at": datetime.now(timezone.utc).isoformat(),
        "raw_rows": sum(item["manifest_raw_rows"] for item in fetched_datasets),
        "target_rows": sum(sum(sum(e["target"].values()) for e in item["files"])
                           for item in fetched_datasets),
        "kept_before_dedupe": sum(sum(sum(e["kept"].values()) for e in item["files"])
                                  for item in fetched_datasets),
        "kept_rows": len(kept),
        "dropped_rows": len(dropped),
        "dropped_by_reason": dict(sorted(dropped_reasons.items())),
        "source_language_counts": dict(sorted(raw_lang.items())),
        "kept_language_counts": dict(sorted(kept_lang.items())),
        "overlap_duplicates": [
            {"kept_dataset": a, "duplicate_dataset": b, "count": n}
            for (a, b), n in sorted(overlap.items())
        ],
        "count_mismatches": mismatches,
        "datasets": {
            item["slug"]: {
                "dataset": item["repo_id"],
                "revision": item["revision"],
                "license": item["license"],
                "task": item["task"],
                "raw_rows": item["manifest_raw_rows"],
                "target_rows": sum(sum(e["target"].values()) for e in item["files"]),
                "kept_before_dedupe": sum(sum(e["kept"].values()) for e in item["files"]),
            }
            for item in fetched_datasets
        },
    }
    with open(ROOT / cfg["paths"]["stats"], "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False, sort_keys=True)
    return stats


def verify(cfg):
    sums = load_checksums(ROOT / cfg["paths"]["checksums"])
    problems = []
    for ds in cfg["datasets"]:
        for f in ds["files"]:
            suffix = Path(f["path"]).suffix
            dest = ROOT / cfg["paths"]["raw_dir"] / ds["slug"] / f["config"] / f"{f['split']}{suffix}"
            rel = dest.relative_to(ROOT).as_posix()
            if not dest.exists():
                problems.append(f"missing raw file: {rel}")
                continue
            digest = sha256_file(dest)
            if sums.get(rel) != digest:
                problems.append(f"checksum mismatch: {rel}")
                continue
            df = read_table(dest, ds["format"])
            if len(df) != f["expected_rows"]:
                problems.append(
                    f"row count: {rel} expected {f['expected_rows']} got {len(df)}"
                )
    if problems:
        raise SystemExit("External data verification failed:\n  " + "\n  ".join(problems))
    print(f"verify OK: {len(sums)} files match checksums and expected row counts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/t005_external.toml")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--allow-count-drift", action="store_true")
    args = parser.parse_args()

    cfg_path = ROOT / args.config
    cfg = load_config(cfg_path)
    config_hash = hashlib.sha256(cfg_path.read_bytes()).hexdigest()

    if args.verify:
        verify(cfg)
        return

    revisions = ":".join(sorted({ds["revision"] for ds in cfg["datasets"]}))
    run_id = str(uuid.uuid5(NAMESPACE, f"{config_hash}:{revisions}:{cfg['fetch_version']}"))

    old_sums = load_checksums(ROOT / cfg["paths"]["checksums"])
    checksums = {}
    fetched_datasets = []
    mismatches = []

    for ds in cfg["datasets"]:
        files = []
        records = []
        drops = []
        for f in ds["files"]:
            result = list(fetch_file(ds, f, cfg, run_id, args.refresh, old_sums))
            for item in result:
                if item[0] == "data":
                    _, entry, recs, drp = item
                    files.append(entry)
                    checksums[entry["file"]] = entry["sha256"]
                    records.extend(recs)
                    drops.extend(drp)
                else:
                    kind, slug, config, split, got, expected = item
                    msg = f"{kind} {slug}/{config}/{split}: got {got} expected {expected}"
                    mismatches.append(msg)

        fetched_datasets.append({
            "slug": ds["slug"],
            "repo_id": ds["repo_id"],
            "revision": ds["revision"],
            "license": ds["license"],
            "task": ds["task"],
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "files": files,
            "records": records,
            "drops": drops,
            "manifest_raw_rows": sum(e["rows"] for e in files),
        })
        print(f"{ds['slug']}: files={len(files)} target_rows={sum(sum(e['target'].values()) for e in files)}")

    if mismatches:
        print("count mismatches:", file=sys.stderr)
        for msg in mismatches:
            print(f"  {msg}", file=sys.stderr)
        if not args.allow_count_drift:
            raise SystemExit("aborting: adjust --allow-count-drift only if drift is understood")

    kept, dropped, overlap = build_corpus(cfg, run_id, fetched_datasets)
    stats = write_outputs(cfg, run_id, config_hash, fetched_datasets, kept, dropped,
                          overlap, checksums, mismatches)

    print(f"run_id={run_id}")
    print(f"raw={stats['raw_rows']} target={stats['target_rows']} "
          f"kept_before_dedupe={stats['kept_before_dedupe']} kept={stats['kept_rows']} "
          f"dropped={stats['dropped_rows']}")
    print(f"languages_kept={stats['kept_language_counts']}")
    print(f"dropped_by_reason={stats['dropped_by_reason']}")
    print(f"overlap_duplicates={stats['overlap_duplicates']}")


if __name__ == "__main__":
    main()
