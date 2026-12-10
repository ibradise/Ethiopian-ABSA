# Stage 2 — Normalization, Cleaning & Language Identification Report

**Task:** TASK 004
**Date:** 2026-12-06
**Scripts:** `scripts/t004_build_processed.py`, `scripts/t004_audit_language.py`
**Config:** `configs/t004_cleaning.toml` (hash `7436046b…4011`)
**Build ID:** `39a1f791-d452-5c1c-a444-996b06504fa8` (deterministic UUID5)
**Input (read-only):** `data/raw/play/` (verified against `SHA256SUMS`)
**Output:** `data/processed/play/reviews.jsonl`, `dropped.jsonl`, `stats.json`

Raw data was **not modified**; input SHA-256 checksums are verified before every build
and recorded in `stats.json`. The build was re-run and `reviews.jsonl` was
byte-identical (idempotent).

---

## 1. Normalization rules (`norm_v1`)

| Rule | Applied to | Example |
|---|---|---|
| Ethiopic punctuation → ASCII | all | `፣` → `,`, `።` → `.` |
| Homophone unification (vowel order preserved) | Amharic | `ሔድኩ` → `ሄድኩ`; `ይሠራ` → `ይሰራ`; `ዓመታት` → `ኣመታት`; `ኀ` → `ሀ` |
| Homophone series | `ሀ/ሐ/ኀ/ኸ`, `ሰ/ሠ`, `ጸ/ፀ`, `አ/ዐ`, `ገ/ጐ` | mapped to first series |
| URL / @mention removal | all | `https://…`, `@user` → removed |
| Zero-width & control chars | all | U+200B… removed |
| Quotes/apostrophes unified | all | `’ ‘ ` ´` → `'` |
| Whitespace collapse | all | multiple spaces/newlines → one |
| Latin case folding (Qubee) | Latin-script text | `Hedduu` → `hedduu` |
| Repeat collapse | Latin | 3+ repeated letters → 2 |

No translation is performed; code-switched text is kept intact.

## 2. Cleaning and de-duplication

| Outcome | Count |
|---|---:|
| Raw records read | 33,272 |
| **Kept** | **21,185** |
| Dropped: `duplicate_text` (exact normalized text) | 10,859 |
| Dropped: `empty_after_clean` (< 3 chars) | 951 |
| Dropped: `no_letters` (digits/emoji/symbols only) | 277 |

Duplicates are dominated by generic short reviews (`good` ×2,394, `nice` ×711,
`best` ×665); the first occurrence is kept (sorted by review date, then id).
Every dropped row is written to `data/processed/play/dropped.jsonl` with a reason.

## 3. Language identification — heuristic baseline (not SOTA)

**Method class:** rule-based heuristic — script ratio + hand-curated marker word
lists + thresholds. It is a transparent **baseline**, not a state-of-the-art language
ID model (see "Professional alternative" below).

Rules (in `scripts/t004_build_processed.py`):

1. **Ethiopic ratio** — Ethiopic letters / all letters:
   - ≥ 0.70 → `am`
   - 0.30–0.70 → `mixed`
   - ≥ 3 Ethiopic letters but Latin-dominant → `mixed`
2. **Latin-only scoring** — weighted marker words + Oromo suffix cues:
   - Oromo (Qubee) markers ×2 + suffix cues (`-uu`, `-aa`, `-tti`, `-dha`, `-oota`…)
   - transliterated-Amharic markers ×2
   - English function/content words ×1
   - best score < 1 → `unknown`; near-tie → `mixed`
3. Brand names (`telebirr`, `cbe`, …) are **not** language evidence (fixed after the
   first audit round).

### Distribution after cleaning (21,185 rows)

| Label | Rows | Share |
|---|---:|---:|
| `en` | 16,387 | 77.4% |
| `unknown` | 2,805 | 13.2% |
| `am` | 1,485 | 7.0% |
| `om` | 286 | 1.4% |
| `mixed` | 222 | 1.0% |

`am` + `om` + `mixed` = **1,993 in-target rows** for downstream ABSA work.

### Audit

Stratified random sample of 300 kept rows (seed 42). The 300 texts and both the
predicted and "manual" labels are recorded in
`data/processed/play/lid_audit_labeled.tsv`; metrics in
`data/processed/play/lid_audit_metrics.json`.

**Annotation provenance (important):** the "manual" labels were produced by the **AI
coding assistant, not a human**. They are therefore **provisional**: a human should
verify at least ~100 rows and report inter-annotator agreement (Cohen's κ) before these
metrics are treated as ground truth. The numbers below are a quality check of the
rules, not an authoritative benchmark.

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| am | 57 | 0.982 | 0.965 | 0.973 |
| om | 60 | 0.952 | 0.983 | 0.967 |
| en | 124 | 0.981 | 0.839 | 0.904 |
| mixed | 33 | 0.865 | 0.970 | 0.914 |
| unknown | 26 | 0.564 | 0.846 | 0.677 |
| **Overall accuracy** | **300** | | | **0.907** |

Main residual error: very short fragments (e.g. `okay`, `super app`, misspellings)
fall into `unknown` instead of `en` (14 of 20 `en` errors). `unknown` is therefore an
acceptable "insufficient evidence" bucket, not a language.

**Audit history:** the first rules pass scored 0.763 overall; English reviews
mentioning the brand `telebirr` were wrongly labeled `mixed` because the brand was a
marker. Removing brand tokens and adding a few English markers raised accuracy to
0.907. This is documented to show the evaluation loop rather than a one-shot claim.

**Known bias:** the marker lists were adjusted after inspecting errors in this same
sample, so the 0.907 figure is likely **optimistic**. An independent, human-verified
test set is required for an unbiased estimate.

### Professional alternative (future work, not implemented)

The standard approach is a pretrained LID model evaluated on a human-labeled test set:

- **GlotLID v4** (fastText; 2,060 labels; Apache-2.0): reported F1 0.992 for Amharic
  (`amh`) and 0.9995 for Oromo (`orm`); supports per-word code-switching via MaskLID.
- **AfroLID** (517 African languages; Apache-2.0): reported macro-F1 97.4; covers
  Amharic and Oromo (Latin and Ethiopic variants).
- Older general tools (fastText lid.176, CLD3) are weaker on low-resource languages.

**Decision:** keep the transparent heuristic for Phase 1 (no extra dependencies,
fully explainable); the model-based upgrade is documented as future work for a later
stage if stronger LID is needed.

## 4. Raw vs normalized examples

| Raw | Normalized |
|---|---|
| `ከዛ ለትምህርት ወደ ሩሲያ ሞስኮ ሔድኩኝ ። ... ይሠራ ነበረ ።` | `... ሞስኮ ሄድኩኝ . ... ይሰራ ነበረ .` |
| `😀 በጣም ጠቃሚ፣፣ኀ` | `😀 በጣም ጠቃሚ,,ሀ` |
| `Hedduu midhagadhaa 👍` (om) | `hedduu midhagadhaa 👍` |
| `ameloayele@g email` | `ameloayele email` |
| `Really useful app,all in one, and I love ...` | `really useful app,all in one, and i love ...` |

## 5. Reproducibility

- `configs/t004_cleaning.toml` — all thresholds, marker lists, seed, version.
- `requirements.lock` — full pinned environment (`pip freeze`).
- `data/raw/play/SHA256SUMS` — raw checksums, verified at build time.
- `stats.json` — config hash, raw checksums, run IDs, counts, drop reasons.
- Deterministic `processing_run_id` = UUID5(config hash + raw checksums): rebuilding
  from the same raw data and config yields the same id and identical `reviews.jsonl`
  (verified).
- Audit sample is reproducible from `seed` in the config.

> **TASK 007 note:** the config was renamed to `configs/t004_cleaning.toml` and
> outputs moved to `data/processed/play/`. The processed-dir path change yields a
> new config hash (`64fe06aa…3360`) and build ID
> (`cbe0b58d-67c8-5d00-be0a-3bd819b627fa`), with identical counts. The values
> above describe the historical TASK 004 run.

Reproduce:

```bash
.venv/bin/python scripts/t004_build_processed.py
.venv/bin/python scripts/t004_audit_language.py --make   # optional: new audit sample
```

## 6. Limitations

- **LID is a heuristic baseline, not SOTA.** Audit labels were AI-produced; human
  verification and Cohen's κ are pending, and the rules were tuned on the same sample,
  so the reported accuracy is optimistic.
- Language ID is rule-based; per-class precision for `am`/`om` is high on the audited
  sample (0.98/0.95) but recall for short English fragments is lower (0.84).
- `unknown` (13.2%) contains short fragments, names, and misspellings — not a language.
- Afaan Oromoo appears only in Latin script (Qubee); no Ethiopic-script Oromo exists.
- 51% of raw rows were exact-text duplicates (mostly generic reviews); keeping one
  copy avoids weighting the corpus toward repeated boilerplate.
- Country/storefront variants were already proven identical in Stage 1; no new raw
  data was added here.

## 7. Next step

Stage 3 — custom subword tokenizer (BPE/WordPiece) trained on `normalized_text`,
followed by inspection of Amharic/Oromo token splits.
