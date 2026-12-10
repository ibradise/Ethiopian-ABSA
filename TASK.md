# TASK.md — Current Task

> **Rule:** This file contains ONLY the current task. Do not work on anything else, and do not start the next task without user approval.

---

## TASK 007 — Naming & Order Cleanup

**Status:** Completed — awaiting review (2026-12-09)
**Stage:** Repository housekeeping (no data/model changes)
**Depends on:** TASK 006 (`eee9851`)

### Objective

Make scripts, configs, reports, and processed outputs self-explanatory and
ordered by task: `t002_…` → `t005_…`, `data/processed/play/` +
`data/processed/external/`, and numbered reports `01_…` → `06_…`.

### Renames

**Scripts**
- `probe_play_reviews.py` → `t002_probe_play.py`
- `collect_play_reviews.py` → `t003_collect_play.py` (TASK 006 extended `APPS`)
- `build_processed.py` → `t004_build_processed.py`
- `audit_language_id.py` → `t004_audit_language.py`
- `fetch_external.py` → `t005_fetch_external.py`
- `textnorm.py` unchanged (shared library)

**Configs**
- `stage2.toml` → `t004_cleaning.toml`
- `external.toml` → `t005_external.toml`

**Processed data**
- `data/processed/play/`: `reviews.jsonl`, `dropped.jsonl`, `stats.json`,
  `lid_audit_{sample,labeled,labels}.tsv`, `lid_audit_metrics.json`
- `data/processed/external/`: `corpus.jsonl`, `dropped.jsonl`, `stats.json`

**Reports**
- `01_data_sources.md`, `02_play_probe.md`, `03_collection.md`,
  `04_normalization.md`, `05_external_data.md`, `06_play_expansion.md`

### Changes

- Audit script now derives paths from the config and imports `detect_language`
  from `textnorm` (no script-name coupling).
- Configs point at the new processed subfolders; `.gitignore` updated.
- README, external README, and reports updated; historical `PROGRESS.md`
  entries kept and a rename map added.
- Reran Stage 2 + LID audit; counts unchanged.

### Results

- Stage 2: raw 58,659 → kept 35,734; languages am 2,202 / om 520 / mixed 365 /
  en 28,161 / unknown 4,486; drops 22,925. Identical to TASK 006.
- New `processing_run_id = cbe0b58d-67c8-5d00-be0a-3bd819b627fa`;
  config SHA-256 `64fe06aa…3360` (path change legitimately changes the hash).
- LID rescore: 296 rows, accuracy 0.916 (unchanged).
- `t005_fetch_external.py --verify`: 17 files OK.
- All scripts compile.

### Acceptance criteria

- [x] All scripts and configs renamed and referenced consistently.
- [x] Tracked files moved with `git mv` (history preserved).
- [x] Processed outputs split into `play/` and `external/`.
- [x] Docs/README/.gitignore updated; historical PROGRESS entries preserved.
- [x] Stage 2 rerun produced identical counts; LID and external verification pass.
- [x] No data collection, annotation, tokenizer, or model work.

### Out of scope

- TASK 008 (tokenizer) and ABSA annotation.
- Changing raw data or the external corpus contents.
