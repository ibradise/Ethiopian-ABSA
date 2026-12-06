# TASK.md — Current Task

> **Rule:** This file contains ONLY the current task. Do not work on anything else, and do not start the next task without user approval.

---

## TASK 004 (Draft) — Stage 2: Normalization, Cleaning & Language Identification

**Status:** Completed — implemented 2026-12-06, awaiting user review
**Stage:** Phase 1 → Stage 2 (Normalization & Cleaning)
**Priority:** High
**Depends on:** TASK 003 (raw dataset, `data/raw/play/`, raw_v1)

### Objective

Turn the immutable raw Play Store data into a clean, language-labeled dataset in
`data/processed/` — without modifying `data/raw/` — and set up the light
reproducibility conventions that Stages 3–6 will reuse.

### Inputs / Outputs

- **Input (read-only):** `data/raw/play/*.jsonl` + `manifest.json`
- **Output:** `data/processed/reviews.jsonl` + `data/processed/stats.json`
  (per-record: raw fields preserved + derived fields added)
- **Report:** `docs/research/normalization_report.md`

### Derived fields to add (raw fields kept verbatim)

| Field | Meaning |
|---|---|
| `normalized_text` | cleaned/normalized copy of `review_text` |
| `language` | `am` / `om` / `en` / `mixed` / `unknown` (evaluated method) |
| `normalization_version` | e.g. `norm_v1` |
| `processing_run_id` | UUID for the build |
| `source_run_ids` | raw `collection_run_id`(s) consumed |
| `dropped_reason` | why a row was excluded (or null) |

### Scope (in)

1. **Inspect raw data** — profiles of length, script, duplicates, empty/noise rows.
2. **Dedupe** — exact `review_id` (already unique) + duplicate/copy-paste review text
   (exact normalized-text match; near-dupes only documented, not auto-removed).
3. **Noise removal** — strip URLs, mentions, emoji-only, punctuation-only, very short
   (< 3 chars after cleaning) rows; keep a record of what was dropped and why.
4. **Amharic Fidel normalization** — documented homophone mapping (e.g. ሀ/ሃ/ኀ/ኻ → ሀ,
   ሰ/ስ, ጸ/ፀ, አ/ዐ …), punctuation normalization, whitespace collapse. Rules written in
   code and listed in the report.
5. **Afaan Oromoo Qubee normalization** — case folding policy, punctuation,
   repeated-letter (gemination) handling, whitespace.
6. **Code-switching** — do not translate; keep the text, label segment/mixed where
   detectable, documented policy.
7. **Language identification (evaluated)** — script + lexical rules (Ethiopic → `am`;
   Latin scoring for Oromo markers, transliterated Amharic, English). Manually audit a
   random sample (≈300 reviews) and report accuracy/precision per class. Raw stays
   unlabeled; only processed rows get `language`.
8. **Raw vs processed separation** — `data/raw/` never written; processed rebuildable.

### Reproducibility requirements (light)

- `configs/stage2.toml` — params (dedupe policy, noise thresholds, normalization
  version, language-ID markers/thresholds).
- `SEED` fixed in the config; used for the audit sample.
- `requirements.lock` — `pip freeze` of the venv (full transitive versions).
- `data/raw/play/SHA256SUMS` — checksums of the raw files (provenance, generated
  once; data itself untouched).
- `data/processed/stats.json` records: `processing_run_id`, `source_run_ids`,
  `config_hash`, `normalization_version`, input SHA-256 set, row counts, drop counts.

### Deliverables

- `scripts/build_processed.py` (single reproducible Stage 2 entry point)
- `scripts/audit_language_id.py` (audit sample + scoring)
- `configs/stage2.toml`
- `requirements.lock`
- `data/raw/play/SHA256SUMS`
- `data/processed/reviews.jsonl`, `data/processed/stats.json`
- `docs/research/normalization_report.md` (rules, stats, language-ID audit results,
  before/after examples)
- Updated `TASK.md`, `PROGRESS.md`, `README.md` (processed-data section)

### Results

- Raw 33,272 → kept **21,185**, dropped 12,087 (`duplicate_text` 10,859,
  `empty_after_clean` 951, `no_letters` 277).
- Language labels: `en` 16,387 · `unknown` 2,805 · `am` 1,485 · `om` 286 · `mixed` 222.
- Audit (300 rows, seed 42): accuracy **0.907**; am P/R/F1 0.982/0.965/0.973,
  om 0.952/0.983/0.967, en 0.981/0.839/0.904, mixed 0.865/0.970/0.914,
  unknown 0.564/0.846/0.677.
- LID is a **heuristic baseline**, not state-of-the-art; audit labels were produced by
  the AI assistant and are provisional (human verification pending). Model-based LID
  (GlotLID/AfroLID) is documented as future work.
- Full details: `docs/research/normalization_report.md`.

### Validation / Acceptance Criteria

- [x] `data/raw/` byte-identical before/after (SHA-256 verified at build time).
- [x] Build is idempotent: second run produces identical `reviews.jsonl`.
- [x] No row dropped without a recorded `dropped_reason` (`dropped.jsonl`).
- [x] Language-ID audit on 300 sampled reviews documented with per-class metrics.
- [x] Report shows ≥5 raw-vs-normalized examples (Amharic + Latin-script).
- [x] `stats.json` contains run IDs, config hash, and raw checksums.
- [x] Tests: scripts compile and run end-to-end without errors.

### Out of Scope

- Tokenization / tokenizer training (Stage 3).
- Model training, annotation, ABSA heads (Stage 4).
- Translation of any review.
- Modifying or deleting raw data.
- Collecting new apps / Oromo external corpora (separate later task).

### Open Questions (answer before implementation)

1. Processed dataset keeps **all** rows (with `language` label) or only `am`/`om`/`mixed`?
   (Recommendation: keep all; filter at training time.)
2. Duplicate policy: remove only exact normalized-text duplicates (recommended), or
   also near-duplicates?
3. Language-ID method: rule-based + audited (recommended, no new deps) or add a
   library (`lingua`/`langdetect`)?
