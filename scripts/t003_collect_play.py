import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from google_play_scraper import Sort, reviews

APPS = {
    "telebirr": "cn.tydic.ethiopay",
    "cbe": "com.combanketh.mobilebanking",
    "cbebirr_plus": "prod.cbe.birr",
    "beu_delivery": "com.xmt.beu.applite",
    "zmall": "com.zmall.user",
    "boa_apollo": "com.boa.apollo",
    "boa_mobile": "com.boa.boaMobileBanking",
    "oromia_bank": "com.oromiabank.mobilebanking",
    "coopapp": "com.coopbankoromiasc.OLB",
    "coop_alhuda": "com.coopbankoromiasc.islamic.OnlineBanking",
    "coop_x": "com.coop.superapp",
    "dashen_superapp": "com.dashen.dashensuperapp",
    "dashen_mobile": "com.cr2.amolelight",
    "awashbirr": "com.sc.awashpay",
    "awash_online": "pegasus.project.awash.mobile.android.bundle.mobilebank",
    "hibret": "com.hibir.app",
    "nibtera": "com.nib.NibMobileBanking",
    "siinqee": "com.act.siinqee",
    "wegagen": "com.qena.efoyta",
    "amhara_bank": "com.amharabank.lewedaje",
    "tsedey": "com.craftsilicon.tsedeybnk",
    "anbesa": "com.anbesabank.anbesa_plus",
    "abay": "com.ofss.abay",
    "berhan": "com.berhan.berhanfinancing",
    "zamzam": "com.halal.gebeya.halal",
    "hijra": "com.hijb.halalpay",
    "enat": "com.qena.malefiya",
    "milkii": "et.nanoq.milkii",
    "telebirr_partner": "cn.tydic.ethiopartner",
    "telebirr_remit": "com.ethiotelecom.telebirr.remit",
    "mpesa": "et.safaricom.mpesa.lifestyle",
    "ebirr": "com.safarifone.ebirr",
    "cbe_ethiodirect": "com.combanketh.ethiodirect",
    "jiji": "et.jiji.app",
    "gari": "com.tietechnologies.egariethiopshopping",
    "ashewa": "com.ashewa.mobile",
    "allstore": "com.dagmawi7.allstore",
    "zemen_gebeya": "com.zemenmarket.shop",
    "qetita": "com.qetita.www.twa",
    "foyat": "com.foyat.apps",
    "deliver_addis": "com.deliveraddis.deliveraddis",
}

VARIANTS = [("et", "am"), ("et", "en")]
RAW_DIR = Path("data/raw/play")
MANIFEST = RAW_DIR / "manifest.json"
SCHEMA_VERSION = "raw_v1"
PAGE_SIZE = 199
THROTTLE_SECONDS = 0.8


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def record_path(app_name, country, lang):
    return RAW_DIR / f"{app_name}_{country}_{lang}.jsonl"


def load_seen(path):
    seen = set()
    if not path.exists():
        return seen
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                seen.add(json.loads(line)["review_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return seen


def assert_compatible(path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            found = json.loads(line).get("schema_version")
            if found != SCHEMA_VERSION:
                raise SystemExit(
                    f"Incompatible raw file: {path} has schema {found!r}, "
                    f"expected {SCHEMA_VERSION!r}.\n"
                    "Move or delete the old raw files before re-collecting."
                )
            return


def load_manifest(run_id, started_at, apps, variants):
    if MANIFEST.exists():
        with MANIFEST.open(encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("_meta", {}).get("schema_version") == SCHEMA_VERSION:
            return manifest
        legacy = MANIFEST.with_name(f"manifest.legacy.{int(time.time())}.json")
        MANIFEST.replace(legacy)
        print(f"Archived incompatible manifest -> {legacy}")
    return {
        "_meta": {
            "schema_version": SCHEMA_VERSION,
            "collection_run_id": run_id,
            "run_started_at": started_at,
            "apps": apps,
            "variants": [f"{c}-{l}" for c, l in variants],
        }
    }


def save_manifest(manifest):
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def fetch_page(app_id, country, lang, token):
    delay = 2.0
    last_error = None
    for attempt in range(1, 6):
        try:
            batch, next_token = reviews(
                app_id,
                lang=lang,
                country=country,
                sort=Sort.NEWEST,
                count=PAGE_SIZE,
                continuation_token=token,
            )
            return (batch, next_token), None
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            print(f"    retry {attempt}/5 in {delay:.0f}s ({last_error})")
            time.sleep(delay)
            delay *= 2
    return None, last_error


def build_record(r, app_name, app_id, country, lang, run_id, collected_at):
    review_date = r.get("at")
    replied_at = r.get("repliedAt")
    return {
        "schema_version": SCHEMA_VERSION,
        "collection_run_id": run_id,
        "review_id": r.get("reviewId"),
        "review_text": r.get("content") or "",
        "rating": r.get("score"),
        "review_date": str(review_date) if review_date else None,
        "app_version": r.get("reviewCreatedVersion"),
        "thumbs_up": r.get("thumbsUpCount"),
        "developer_reply": r.get("replyContent") or "",
        "replied_at": str(replied_at) if replied_at else None,
        "platform": "google_play",
        "application": app_name,
        "package_id": app_id,
        "source_url": f"https://play.google.com/store/apps/details?id={app_id}",
        "collected_at": collected_at,
        "storefront": country,
        "storefront_lang": lang,
    }


def seen_for_app(app_name):
    seen = set()
    for p in sorted(RAW_DIR.glob(f"{app_name}_*.jsonl")):
        seen |= load_seen(p)
    return seen


def collect(app_name, app_id, country, lang, max_new, run_id, collected_at, app_seen):
    path = record_path(app_name, country, lang)
    assert_compatible(path)
    file_seen = load_seen(path)
    app_seen.update(file_seen)
    before = len(file_seen)
    file_new = 0
    token = None
    page = 0
    new_total = 0
    error = None
    exhausted = False
    started_at = now_iso()
    oldest = None
    newest = None

    with path.open("a", encoding="utf-8") as f:
        while new_total < max_new:
            result, error = fetch_page(app_id, country, lang, token)
            if error:
                break
            batch, token = result
            if not batch:
                exhausted = True
                break
            page += 1
            fresh = 0
            for r in batch:
                rec = build_record(r, app_name, app_id, country, lang, run_id, collected_at)
                rid = rec["review_id"]
                if not rid or rid in app_seen:
                    continue
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                app_seen.add(rid)
                fresh += 1
                file_new += 1
                new_total += 1
                day = rec["review_date"][:10] if rec["review_date"] else None
                if day:
                    oldest = day if oldest is None or day < oldest else oldest
                    newest = day if newest is None or day > newest else newest
            f.flush()
            print(f"    page {page}: +{fresh} new (total new {new_total}, file {before + file_new})")
            if token is None:
                exhausted = True
                break
            if new_total < max_new:
                time.sleep(THROTTLE_SECONDS)

    if new_total >= max_new:
        status = "cap_reached"
    elif error:
        status = "error"
    elif exhausted:
        status = "complete"
    else:
        status = "partial"

    return {
        "schema_version": SCHEMA_VERSION,
        "collection_run_id": run_id,
        "application": app_name,
        "app_id": app_id,
        "storefront": country,
        "storefront_lang": lang,
        "path": str(path),
        "source_url": f"https://play.google.com/store/apps/details?id={app_id}",
        "started_at": started_at,
        "finished_at": now_iso(),
        "pages_fetched": page,
        "records_before_run": before,
        "records_in_file": before + file_new,
        "newly_collected": new_total,
        "oldest_new_review_date": oldest,
        "newest_new_review_date": newest,
        "status": status,
        "error": error,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-variant", type=int, default=5000)
    parser.add_argument("--apps", default=",".join(APPS))
    parser.add_argument("--variants", default="et:am,et:en",
                        help="comma-separated country:lang pairs, e.g. et:am,us:en")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    started_at = now_iso()
    collected_at = started_at
    apps = [a.strip() for a in args.apps.split(",") if a.strip()]
    variants = []
    for pair in args.variants.split(","):
        pair = pair.strip()
        if not pair:
            continue
        country, lang = pair.split(":")
        variants.append((country.strip(), lang.strip()))
    manifest = load_manifest(run_id, started_at, apps, variants)
    manifest["_meta"]["last_run_id"] = run_id
    manifest["_meta"]["last_run_started_at"] = started_at

    try:
        for app_name in apps:
            if app_name not in APPS:
                print(f"skip unknown app: {app_name}")
                continue
            app_seen = seen_for_app(app_name)
            for country, lang in variants:
                print(f"[{app_name}] {country}-{lang} (max {args.max_per_variant})")
                entry = collect(app_name, APPS[app_name], country, lang,
                                args.max_per_variant, run_id, collected_at, app_seen)
                manifest[f"{app_name}|{country}-{lang}"] = entry
                save_manifest(manifest)
                print(f"  -> {entry['status']}: {entry['newly_collected']} new, "
                      f"{entry['records_in_file']} in file, pages {entry['pages_fetched']}")
    except KeyboardInterrupt:
        print("\nInterrupted — saving manifest.")
    finally:
        manifest["_meta"]["last_run_finished_at"] = now_iso()
        save_manifest(manifest)

    total = sum(
        e.get("records_in_file", 0)
        for k, e in manifest.items() if not k.startswith("_")
    )
    print(f"\nTotal records across raw files: {total}")


if __name__ == "__main__":
    main()
