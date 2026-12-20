# TASK.md — Current Task

> **Rule:** This file contains ONLY the current task. Do not work on anything else, and do not start the next task without user approval.

---

## TASK 010A — ABSA Train/Validation/Test Split (Prerequisite for TASK 010)

**Status:** Implemented — awaiting user review (not committed)
**Date:** 2026-12-20
**Stage:** Phase 1 → pre-modeling data governance
**Depends on:** TASK 008 draft annotations; TASK 009 tokenizer extension (kept as-is)

### Objective

Create a deterministic, leakage-safe train/validation/test split manifest for the
**3,087 annotated Play Store reviews** so that model adaptation, classification,
and evaluation use a frozen held-out test set.

This task creates the **split only**. It does not train or resize a model, rerun
tokenization, change annotations, or build the Gradio app.

### Scope

- Read (never modify) the completed draft annotations:
  - `data/annotation/absa_annotations.jsonl`
  - `data/annotation/annotation_pool.jsonl`
- One unit = one `review_id`; keep all aspects of a review in the same split.
- Split the 3,087 reviews into **70% train / 15% validation / 15% test**:
  - target sizes: **2,161 / 463 / 463**
  - fixed random seed: **42**
- Stratify using:
  - language (`am`, `om`, `mixed`);
  - whether the review has at least one aspect;
  - multi-label aspect and aspect-sentiment coverage (greedy/iterative
    deterministic assignment so aspect/sentiment proportions stay close to the
    full pool);
  - report rare-class support per split.
- Leakage guards:
  - no `review_id` may appear in more than one split;
  - if exact duplicate normalized text exists, keep all copies in the same
    split (group by normalized text);
  - do not use the test split for tokenizer/vocabulary choices, MLM adaptation,
    hyperparameter tuning, or model selection in later tasks.
- Do not modify `data/raw/`, `data/processed/`, or `data/annotation/` files.
- Keep the existing extended tokenizer from TASK 009 unchanged. Document the
  known caveat that its 150-lexeme extension was selected before this split.
- Add no new dependencies; implement deterministic splitting with the Python
  standard library (or existing installed packages). No torch/transformers
  model work in this task.
- Create no model artifacts, no embedding resize, and no training scripts.

### Planned deliverables

- `configs/t010a_split.toml` — inputs, ratios, seed, output paths, version.
- `scripts/t010a_make_split.py` — deterministic split creation and validation.
- `data/splits/absa_splits.jsonl` — manifest: at minimum `review_id`, `split`,
  `language`, `application`, `has_aspect`.
- `data/splits/split_stats.json` — counts by split, language, aspect presence,
  aspect class, sentiment, confidence, application; checks and seed/version.
- `docs/research/08_split.md` — method, rationale, split tables, rare-class
  support, leakage checks, limitations, and reproduction command.
- Updated `README.md`, `PROGRESS.md`, `TASK.md`, and `docs/final_report.md`
  where they describe the split as pending.

### Acceptance criteria

- [x] Manifest contains exactly **3,087 rows** and every annotated `review_id`
      appears exactly once.
- [x] Overall split counts are exactly **2,161 train / 463 validation /
      463 test**.
- [x] No `review_id` or exact normalized text appears in more than one split.
- [x] Language (`am`/`om`/`mixed`), has-aspect, aspect, and sentiment coverage
      are reported per split; any small/zero rare-class support is explicitly
      documented rather than hidden.
- [x] Split is deterministic: re-running with seed 42 on unchanged inputs
      produces byte-identical manifest and stats.
- [x] Validation script/checks pass; `py_compile` passes; raw and annotation
      files remain unchanged.
- [x] Test split is marked frozen for future final evaluation; later MLM/training
      will use only train/validation as appropriate.
- [x] TASK 009 caveat and data limitations are documented; no tokenizer redo,
      embedding resize, MLM, training, evaluation, or Gradio work performed.
- [x] No commit until user reviews the split artifacts.

### Known risks

- Rare aspects may have very small or zero test support:
  `product_quality` 8 rows, `delivery_experience` 18 rows; report exact counts.
- Oromo and mixed reviews are smaller strata; preserve their representation and
  report per-language split sizes.
- Exact 70/15/15 counts and multi-label stratification are discrete; document
  any rounding or unavoidable imbalance.
- Existing TASK 009 tokenizer extension was selected from all 3,087 Play target
  rows before the split; keep it but record the mild transductive limitation.
- Do not let future MLM adaptation touch the held-out test reviews.
