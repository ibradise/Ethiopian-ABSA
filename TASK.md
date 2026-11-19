# TASK.md — Current Task

> **Rule:** This file contains ONLY the current task. Do not work on anything else, and do not start the next task without user approval.

---

## TASK 003 (Revision) — Pure Play Store Collection + Re-fetch

**Status:** Completed — re-fetched 2026-11-19, awaiting user review
**Stage:** Phase 1 → Stage 1 (Data Collection)
**Priority:** High

### Why this revision exists

The first TASK 003 run stored a heuristic `detected_language` field inside the raw
records, reusing the weak `classify()` helper from the TASK 002 probe. That violated the
separation of concerns: collection must store only source data + factual collection
metadata. Language identification belongs to Stage 2, with a proper, evaluated method.

Decision: delete the affected raw output, fix the collection script, re-fetch cleanly.
No commit was made for the first TASK 003 run, so no history rewrite is needed.

### Objective

Re-collect the raw Play Store data with a **pure collection script** that stores only
source fields and factual collection metadata — no interpretations, no language labels.

### Changes already applied to `scripts/collect_play_reviews.py`

- Removed `classify()` / language detection entirely (no `probe_play_reviews` import).
- Added `schema_version = "raw_v1"` on every record and in the manifest `_meta`.
- Added `collection_run_id` (UUID) per record and per manifest run.
- Added `package_id`, `replied_at` to records.
- Schema guard: refuses to append to files with a different/missing schema (protects
  against mixing old and new data). Old manifest is archived, not overwritten.
- Kept: throttling, retries with backoff, continuation paging (`count=199`),
  dedupe/resume by `review_id`, per-run manifest, `KeyboardInterrupt` handling.
- Excludes reviewer identity (`userName`/`userImage`) deliberately — privacy.

### New raw record schema

`schema_version`, `collection_run_id`, `review_id`, `review_text`, `rating`,
`review_date`, `app_version`, `thumbs_up`, `developer_reply`, `replied_at`,
`platform`, `application`, `package_id`, `source_url`, `collected_at`,
`storefront`, `storefront_lang`

### Remaining steps (awaiting user command)

1. ~~Move or delete the old raw output (`data/raw/play/`)~~ — done: old `data/raw/play/`
   and the superseded collection report were removed. `data/raw/probe/` is kept as the
   TASK 002 evidence. `data/raw/play/` is empty and ready for clean re-collection.
2. ~~Re-run collection with the updated script (depth decided by user)~~ — done: B+ run
   (`--max-per-variant 200000`) collected 33,272 unique records; the API returned empty
   pages before the cap, so this is the practical ceiling (see report).
3. ~~Validate: record counts, unique `review_id` audit, no language fields present~~ —
   done: 33,272 records / 33,272 unique / 0 duplicates / 0 language fields.
4. ~~Write `docs/research/collection_report.md`~~ — done, objective statistics only.
5. ~~Update `PROGRESS.md`~~ — done.

### Out of Scope

- Language identification / normalization (Stage 2).
- Tokenization (Stage 3).
- Any heuristic language labeling at collection time.

### Acceptance Criteria

- [x] Collection script is independent of language detection.
- [x] Schema versioning + guard prevent mixing old/new raw data.
- [x] Old raw output moved or deleted (user decision).
- [x] Re-collection completes with zero unhandled errors.
- [x] Validation passes (counts, unique IDs, no language fields).
- [x] Collection report regenerated without language claims.
