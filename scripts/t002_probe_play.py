import json
import time
import csv
from pathlib import Path
import re

from google_play_scraper import Sort, reviews

APPS = {
    "telebirr": "cn.tydic.ethiopay",
    "cbe": "com.combanketh.mobilebanking",
    "cbebirr_plus": "prod.cbe.birr",
    "beu_delivery": "com.xmt.beu.applite",
    "zmall": "com.zmall.user",
}

VARIANTS = [
    {"storefront": "et", "lang": "am", "count": 199},
    {"storefront": "et", "lang": "en", "count": 199},
    {"storefront": "us", "lang": "en", "count": 100},
]

OROMO_KEYWORDS = [
    "kan", "waan", "jedhu", "ta'e", "dhufu", "galata", "oda", "qabna",
    "naannoo", "koree", "namni", "akkan", "yeroon", "dheeratta",
    "bittaa", "walii", "gargaarsa", "hundaa", "irraa", "nuuf",
]
ENGLISH_WORDS = {
    "the", "is", "and", "to", "of", "it", "this", "app", "very", "not",
    "please", "good", "but", "for", "i", "my", "you", "update", "when",
}

ETHIOPIC_RE = re.compile(r"[\u1200-\u137F]")

RAW_DIR = Path("data/raw/probe")
RAW_DIR.mkdir(parents=True, exist_ok=True)


def classify(text):
    if not text or not text.strip():
        return "empty"
    if ETHIOPIC_RE.search(text):
        return "amharic"
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if not words:
        return "other"
    oromo_hits = sum(1 for w in words if w in OROMO_KEYWORDS)
    english_hits = sum(1 for w in words if w in ENGLISH_WORDS)
    if oromo_hits >= 2 and oromo_hits >= english_hits:
        return "afaan_oromoo_likely"
    if english_hits >= 2:
        return "english_likely"
    return "latin_unknown"


def probe(app_name, app_id, variant):
    result, _ = reviews(
        app_id,
        lang=variant["lang"],
        country=variant["storefront"],
        sort=Sort.NEWEST,
        count=variant["count"],
    )
    fname = RAW_DIR / f"{app_name}_{variant['storefront']}_{variant['lang']}.jsonl"
    rows = []
    with fname.open("w", encoding="utf-8") as f:
        for r in result:
            rec = {
                "review_id": r.get("reviewId"),
                "review_text": r.get("content") or "",
                "rating": r.get("score"),
                "review_date": str(r.get("at")),
                "app_version": r.get("reviewCreatedVersion"),
                "thumbs_up": r.get("thumbsUpCount"),
                "application": app_name,
                "platform": "google_play",
                "storefront": variant["storefront"],
                "storefront_lang": variant["lang"],
            }
            rec["detected_language"] = classify(rec["review_text"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rows.append(rec)
    return rows


def main():
    summary = {}
    for app_name, app_id in APPS.items():
        for variant in VARIANTS:
            time.sleep(2.0)
            try:
                rows = probe(app_name, app_id, variant)
            except Exception as e:
                print(f"ERROR {app_name} {variant}: {e}")
                continue
            counts = {}
            for r in rows:
                counts[r["detected_language"]] = counts.get(r["detected_language"], 0) + 1
            summary[f"{app_name}|{variant['storefront']}-{variant['lang']}"] = {
                "fetched": len(rows),
                "counts": counts,
            }
            print(f"{app_name} {variant['storefront']}-{variant['lang']}: {len(rows)} -> {counts}")

    with (RAW_DIR / "probe_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with (RAW_DIR / "probe_summary.csv").open("w", newline="", encoding="utf-8") as f:
        classes = sorted({c for v in summary.values() for c in v["counts"]})
        w = csv.writer(f)
        w.writerow(["app", "variant", "fetched", *classes])
        for key, v in summary.items():
            app, variant = key.split("|")
            w.writerow([app, variant, v["fetched"]] +
                       [v["counts"].get(c, 0) for c in classes])


if __name__ == "__main__":
    main()
