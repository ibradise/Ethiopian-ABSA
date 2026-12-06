"""Stage 2: normalization, cleaning, and language identification.

Reads the immutable raw Play Store dataset, writes a derived dataset to
``data/processed/``. Raw files are never modified; input checksums are verified
against ``data/raw/play/SHA256SUMS`` before processing.

Usage:
    python scripts/build_processed.py
    python scripts/build_processed.py --config configs/stage2.toml
"""

import argparse
import hashlib
import json
import re
import tomllib
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMESPACE = uuid.UUID("6f2b8a7e-3c1d-4b4e-9a7c-0f5d2e8b4a61")

ETHIOPIC_PUNCT = {
    "\u1362": ".", "\u1363": ",", "\u1364": ";", "\u1365": ":",
    "\u1366": ":", "\u1367": "?", "\u1368": "...", "\u1360": "",
}
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u2060"), None)
URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
SPACE_RE = re.compile(r"\s+")
LATIN_RE = re.compile(r"[A-Za-z]")
ETHIOPIC_RE = re.compile(r"[\u1200-\u137F]")
LATIN_WORD_RE = re.compile(r"[a-z']+")

HOMOPHONE_SERIES = [
    ("ሀሁሂሃሄህሆ", ["ሐሑሒሓሔሕሖ", "ኀኁኂኃኄኅኆ", "ኸኹኺኻኼኽኾ"]),
    ("ሰሱሲሳሴስሶ", ["ሠሡሢሣሤሥሦ"]),
    ("ጸጹጺጻጼጽጾ", ["ፀፁፂፃፄፅፆ"]),
    ("አኡኢኣኤእኦ", ["ዐዑዒዓዔዕዖ"]),
    ("ገጉጊጋጌግጎ", ["ጐ጑ጒጓጔጕ጖"]),
]

_HOMOPHONE_MAP = {}
for canonical, variants in HOMOPHONE_SERIES:
    for variant in variants:
        for src, dst in zip(variant, canonical):
            _HOMOPHONE_MAP[src] = dst

APOSTROPHES = dict.fromkeys(map(ord, "\u2018\u2019\u02bc\u0060\u00b4"), "'")
QUOTES = dict.fromkeys(map(ord, "\u201c\u201d"), '"')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def verify_raw(raw_dir, checksums_path):
    sums = {}
    for line in Path(checksums_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        sums[name.strip()] = digest
    problems = []
    for name, expected in sums.items():
        p = Path(raw_dir) / name
        if not p.exists():
            problems.append(f"missing raw file: {name}")
        elif sha256_file(p) != expected:
            problems.append(f"checksum mismatch: {name}")
    if problems:
        raise SystemExit("Raw data verification failed:\n  " + "\n  ".join(problems))
    return sums


def normalize_text(text):
    if not text:
        return ""
    out = text.translate(ZERO_WIDTH)
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    out = URL_RE.sub(" ", out)
    out = MENTION_RE.sub(" ", out)
    out = "".join(ETHIOPIC_PUNCT.get(ch, ch) for ch in out)
    out = out.translate(APOSTROPHES)
    out = out.translate(QUOTES)
    # homophone normalization (vowel order preserved)
    out = "".join(_HOMOPHONE_MAP.get(ch, ch) for ch in out)
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\n{2,}", "\n", out)
    out = SPACE_RE.sub(" ", out).strip()
    return out


def normalize_qubee(text):
    """Latin-script (Qubee/transliteration) normalization."""
    out = text.lower()
    out = out.replace("#", " ")
    out = re.sub(r"([a-z])\1{2,}", r"\1\1", out)  # 3+ repeats -> 2
    out = re.sub(r"[ ]+", " ", out)
    return out.strip()


def letter_counts(text):
    return len(ETHIOPIC_RE.findall(text)), len(LATIN_RE.findall(text))


def detect_language(text, cfg):
    """Return one of am, om, en, mixed, unknown."""
    lang_cfg = cfg["language_id"]
    weights = lang_cfg["weights"]
    eth, lat = letter_counts(text)
    total = eth + lat
    if total == 0:
        return "unknown"
    eth_ratio = eth / total
    if eth and eth_ratio >= lang_cfg["ethiopic_am_ratio"]:
        return "am"
    if eth and eth_ratio >= lang_cfg["ethiopic_mixed_min"]:
        return "mixed"
    if eth >= lang_cfg["mixed_min_ethiopic"] and lat > eth:
        return "mixed"

    words = LATIN_WORD_RE.findall(text.lower())
    if not words:
        return "unknown"
    word_set = set(words)
    om_set = set(lang_cfg["markers_om"])
    am_set = set(lang_cfg["markers_am_translit"])
    en_set = set(lang_cfg["markers_en"])
    om_hits = sum(1 for w in word_set if w in om_set)
    am_hits = sum(1 for w in word_set if w in am_set)
    en_hits = sum(1 for w in word_set if w in en_set)
    om_suffix = sum(
        1 for w in word_set
        if len(w) > 4 and any(w.endswith(s) for s in cfg["language_id"]["om_suffixes"])
    )
    scores = {
        "om": om_hits * weights["om"] + om_suffix,
        "am": am_hits * weights["am_translit"],
        "en": en_hits * weights["en"],
    }
    best = max(scores, key=scores.get)
    if scores[best] < cfg["min_latin_score"]:
        return "unknown"
    others = [s for k, s in scores.items() if k != best]
    if others and scores[best] <= 1.25 * max(others) and max(others) >= cfg["min_latin_score"]:
        return "mixed"
    return best


def is_noise(text, min_chars):
    if not text or len(text) < min_chars:
        return "empty_after_clean"
    if not ETHIOPIC_RE.search(text) and not LATIN_RE.search(text):
        return "no_letters"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage2.toml")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    config_hash = hashlib.sha256((ROOT / args.config).read_bytes()).hexdigest()
    raw_dir = ROOT / cfg["paths"]["raw_dir"]
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_sums = verify_raw(raw_dir, ROOT / cfg["paths"]["raw_checksums"])
    combined = hashlib.sha256()
    for name in sorted(raw_sums):
        combined.update(f"{name}:{raw_sums[name]}\n".encode())
    build_id = str(uuid.uuid5(NAMESPACE, f"{config_hash}:{combined.hexdigest()}"))

    rows = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))

    kept = []
    dropped = []
    seen_text = set()
    for rec in rows:
        norm = normalize_text(rec.get("review_text") or "")
        if LATIN_RE.search(norm) or ETHIOPIC_RE.search(norm):
            norm = normalize_qubee(norm) if not ETHIOPIC_RE.search(norm) else norm
        reason = is_noise(norm, cfg["min_chars"])
        if reason:
            dropped.append({"review_id": rec.get("review_id"), "dropped_reason": reason,
                            "normalized_text": norm})
            continue
        if norm in seen_text:
            dropped.append({"review_id": rec.get("review_id"),
                            "dropped_reason": "duplicate_text",
                            "normalized_text": norm})
            continue
        seen_text.add(norm)
        language = detect_language(norm, cfg)
        out = dict(rec)
        out["normalized_text"] = norm
        out["language"] = language
        out["normalization_version"] = cfg["normalization_version"]
        out["processing_run_id"] = build_id
        out["source_run_ids"] = rec.get("collection_run_id")
        kept.append(out)

    kept.sort(key=lambda r: (r.get("review_date") or "", r.get("review_id") or ""))
    dropped.sort(key=lambda r: (r.get("review_id") or "", r.get("dropped_reason") or ""))

    reviews_path = processed_dir / "reviews.jsonl"
    dropped_path = processed_dir / "dropped.jsonl"
    with open(reviews_path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with open(dropped_path, "w", encoding="utf-8") as f:
        for r in dropped:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    lang_counts = {}
    for r in kept:
        lang_counts[r["language"]] = lang_counts.get(r["language"], 0) + 1
    drop_counts = {}
    for r in dropped:
        drop_counts[r["dropped_reason"]] = drop_counts.get(r["dropped_reason"], 0) + 1

    stats = {
        "processing_run_id": build_id,
        "config_hash": config_hash,
        "config_file": args.config,
        "normalization_version": cfg["normalization_version"],
        "raw_checksums": raw_sums,
        "raw_records": len(rows),
        "kept_records": len(kept),
        "dropped_records": len(dropped),
        "dropped_by_reason": drop_counts,
        "language_counts": lang_counts,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(processed_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False, sort_keys=True)

    print(f"build_id={build_id}")
    print(f"raw={len(rows)} kept={len(kept)} dropped={len(dropped)}")
    print(f"languages={lang_counts}")
    print(f"dropped_by_reason={drop_counts}")


if __name__ == "__main__":
    main()
