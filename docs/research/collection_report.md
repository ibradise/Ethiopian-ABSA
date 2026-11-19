# Play Store Review Collection Report

**Task:** TASK 003 (Revision) — pure Play Store collection
**Date:** 2026-11-19
**Script:** `scripts/collect_play_reviews.py` (schema `raw_v1`)
**Command:** `.venv/bin/python scripts/collect_play_reviews.py --max-per-variant 200000`
**Run IDs:** `40bbf67cff8b4fb7914d0a51915431d8` (main run); follow-up variant
experiments are described under "Collection-ceiling investigation" below.
**Raw data:** `data/raw/play/*.jsonl` + `data/raw/play/manifest.json`

This report contains only objective collection statistics. It makes **no language
claims**: the raw records carry no language field, and language identification is a
Stage 2 responsibility. The one script statistic reported (Ethiopic vs Latin
characters) is a character-range count, not a language label.

---

## 1. Method

- Library: `google-play-scraper` 1.2.7, `Sort.NEWEST`.
- Storefront variants: `et` + `am` (Amharic UI) and `et` + `en` (English UI).
- Paging: `count=199` per page with continuation tokens until the API returns an
  empty page.
- Throttle: 0.8 s between pages; retries with backoff on empty/errored responses.
- Dedupe: per `review_id`, across **all** raw files of the same application
  (cross-variant guard), so a review appears in exactly one file.
- Resume-safe: re-running appends only new `review_id`s; the manifest is rewritten
  after every variant.
- Privacy: reviewer identity fields (`userName`, `userImage`) are not stored.

### Record fields (raw_v1)

`schema_version`, `collection_run_id`, `review_id`, `review_text`, `rating`,
`review_date`, `app_version`, `thumbs_up`, `developer_reply`, `replied_at`,
`platform`, `application`, `package_id`, `source_url`, `collected_at`,
`storefront`, `storefront_lang`

---

## 2. Collected data

| File | Records | Oldest review | Newest review |
|---|---:|---|---|
| `telebirr_et_am.jsonl` | 237 | 2021-05-16 | 2026-11-17 |
| `telebirr_et_en.jsonl` | 17,969 | 2021-05-13 | 2026-11-18 |
| `cbe_et_am.jsonl` | 102 | 2020-08-08 | 2026-11-15 |
| `cbe_et_en.jsonl` | 11,243 | 2014-02-19 | 2026-11-18 |
| `cbebirr_plus_et_am.jsonl` | 34 | 2021-04-17 | 2026-09-11 |
| `cbebirr_plus_et_en.jsonl` | 2,466 | 2020-08-06 | 2026-11-17 |
| `beu_delivery_et_am.jsonl` | 0 | — | — |
| `beu_delivery_et_en.jsonl` | 898 | 2021-11-04 | 2026-11-15 |
| `zmall_et_am.jsonl` | 1 | 2022-12-14 | 2022-12-14 |
| `zmall_et_en.jsonl` | 322 | 2019-01-27 | 2026-09-30 |

**Totals**

| Metric | Value |
|---|---:|
| Total records | 33,272 |
| Unique `review_id` | 33,272 |
| Duplicates | 0 |
| Records containing a language field | 0 |
| Records with Ethiopic characters | 1,741 (5.2%) |
| Records with Latin-script letters only | 31,009 (93.2%) |
| Records with neither (digits/symbols/emoji only) | 522 (1.6%) |

Per-variant manifest entries are all `complete` with
`stop_reason = api_returned_empty_page` (no errors, no caps hit).

---

## 3. Collection-ceiling investigation

The `--max-per-variant 200000` cap was not reached by any variant: the API simply
stopped returning pages. Telebirr stopped after 91 pages (17,969 records), CBE after
57 pages (11,243), CBEBirr after 13 (2,466). To test whether more reviews are
reachable through different query parameters, these probes were run against the full
telebirr pool already collected:

| Experiment | Queries | Result |
|---|---|---|
| Storefront `us` + `en` | 91 pages each (telebirr, CBE) | **Identical review set** — 100% `review_id` overlap with `et` + `en`; duplicate files removed |
| `Sort.MOST_RELEVANT` | 20 pages | 3,980 reviews, **0 not already collected** |
| `filter_score_with=1` | 13 pages | 2,493 reviews, **0 new** |
| `filter_score_with=5` | 15 pages | 2,985 reviews, **0 new** |
| `lang=om` (Oromo UI) | 15 pages | 2,985 reviews, **1 new** |

Conclusion: for these applications the reviews endpoint exposes one global pool per
app; sort order, star filters, and country storefronts return subsets of the same
pool. The achieved volumes above are therefore the practical ceiling of this
collection method, not a cap chosen by us.

A bug was found and fixed during this investigation: the dedupe set was seeded only
from the target file, so a variant file that duplicated another variant's reviews was
not caught. `seen_for_app()` now seeds the guard from all `<app>_*.jsonl` files.
The duplicate `us`+`en` files produced before the fix were deleted and their manifest
entries removed.

---

## 4. Limitations

- **Language is unknown in raw data.** No language field is stored by design. The
  5.2% Ethiopic-character share is a script count, not a language count; Amharic
  written in Latin script and Afaan Oromoo (Qubee) are inside the Latin-script
  majority and cannot be separated without Stage 2 work.
- **Ratings are not sentiment labels.** A 5-star review can contain negative aspect
  mentions and vice versa; ABSA labels will be created separately.
- **API ceiling / retention.** Older reviews may be unavailable through the API;
  historical coverage differs per app (CBE reaches 2014, Telebirr starts 2021).
- **Storefront imbalance.** Telebirr dominates the dataset (~55%); beU and ZMall are
  small. This reflects real review volume, not a collection preference.
- **No Afaan Oromoo script text** was observed in the collected pool; Latin-script
  Oromo/transliterated Amharic is present but unverified until Stage 2.
- The probe files in `data/raw/probe/` remain as TASK 002 evidence and are **not**
  part of this dataset (different schema, heuristic labels).

---

## 5. Next step

Stage 2: normalization + language handling on top of this raw set, with raw data kept
immutable (`data/processed/` will hold derived text).
