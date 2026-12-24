# TASK.md — Current Task

> **Rule:** This file contains ONLY the current task. Do not work on anything else, and do not start the next task without user approval.

---

## TASK 015 — Frozen-Test Evaluation, Error Analysis, and Gradio Demo

**Status:** Completed — validated; awaiting user review and commit approval
**Date:** 2026-12-26
**Stage:** Phase 1 → final evaluation (Step 9) and Gradio demonstration (Step 10)
**Depends on:** TASK 010A split (`split_v1`), TASK 012 checkpoint/report, TASK 013 student audit (`0d65922`)

### Objective

Evaluate the existing TASK 012 custom ABSA model on the frozen 463-review
`test` split, perform error analysis, and build a local Gradio demonstration.
Use the current labels honestly: the full test set has AI-drafted labels, while
only 60 test reviews were student-audited (54 verified for metrics, 6 unsure).
Do not retrain the model or revise labels.

**Important context:** TASK 014 (AI second-pass label review/retraining) was
stopped because the token budget was exhausted during Phase 1 calibration and
its working changes were removed. There is no TASK 014 revised-label file or
retrained checkpoint. Evaluate only the existing TASK 012 model.

### Scope Boundaries

**In scope:**

- Final evaluation of the saved TASK 012 model on the frozen `test` split,
  using **both** label views separately:
  1. **Full test — 463 draft-labeled reviews:** report as draft-label results
     only, with the `assistant_draft` / `pending_review` caveat.
  2. **Student-audited verified subset — 54 reviews:** use the reviewed labels
     from `test_audit_reviewed_subset.jsonl` where
     `verified_for_metrics == true`; exclude the 6 `unsure` rows and report
     separately. This is a single-student audit, not native-speaker gold, and
     is hard-case-enriched.
- Fixed-threshold evaluation with the saved checkpoint: report both
  **default threshold `0.5`** and the **validation-tuned thresholds** stored in
  TASK 012 `thresholds.json`. Do not tune thresholds, select epochs, or
  otherwise use test labels for any model selection.
- Metrics: aspect presence micro/macro precision, recall, F1; gold-conditioned
  sentiment accuracy and micro/macro F1; end-to-end predicted-aspect/sentiment
  pair micro/macro F1; per-aspect and per-language (`am`, `om`, `mixed`)
  breakdowns; confusion matrices; support counts; and simple baselines
  (all-no-aspect and majority-sentiment). Include honest zero/missing-support
  handling.
- Qualitative error analysis on the test predictions: false positives, false
  negatives, aspect errors, sentiment errors, per-language patterns, and
  qualitative examples with review IDs. Do not invent evidence or reasons.
- A local Gradio application using the existing TASK 012 checkpoint: accept raw
  Amharic, Afaan Oromoo, or mixed input; show the original and normalized text;
  show tokenizer pieces/IDs for complex words; display predicted aspects,
  sentiments, and probabilities/confidence; and clearly state limitations.
- Reproducible evaluation tooling, configuration, reports, validation checks,
  and documentation.

**Out of scope:**

- Retraining, fine-tuning, MLM adaptation, tokenizer changes, or producing a
  new checkpoint.
- Any AI second-pass label review, label correction, or relabeling of test,
  validation, or train data.
- Replacing TASK 012 checkpoint/report/tokenizer/label map/thresholds; keep
  `models/t012_absa_heads/` unchanged.
- Changing the 10-aspect / 3-sentiment taxonomy, `split_v1`, evidence, or
  original review text.
- Training/selecting/tuning on test labels; calculating test metrics and then
  choosing thresholds or epochs from them.
- Native-speaker gold claims, inter-annotator agreement, or treating the
  54-row student-audited subset as representative of all 463 test reviews.
- Automatic evidence-span extraction or adding an evidence-generation head.
- Online deployment, authentication, or modifying any existing web resource.
- Committing any change without explicit user approval after review.

### Data and Label Constraints

- **Frozen test rows:** exactly **463** rows from `split_v1`, with no row
  dropped or added. Verify coverage and row order against the split manifest.
- **Full test labels:** use `data/annotation/absa_annotations.jsonl` unchanged;
  these are **AI-assisted draft labels**, not human ground truth. Report them
  as draft-label metrics only.
- **Audited subset labels:** use
  `data/annotation/audit/test_audit_reviewed_subset.jsonl`; include only rows
  with `verified_for_metrics == true` (expected **54**), and record that
  **6** rows are `unsure` and excluded. Keep the two label views separate in
  every output.
- **Existing model contract:** load `models/t012_absa_heads/model.safetensors`,
  `tokenizer.json`, `tokenizer_config.json`, `label_map.json`,
  `thresholds.json`, and `absa_report.json`; verify their recorded hashes/
  metadata where available before inference.
- **No test leakage:** training/checkpoint selection and threshold tuning
  already occurred on train/validation only. This task must not change any
  model parameter, threshold, or preprocessing rule based on test results.
- **Input normalization:** reuse the project's established normalization for
  display/inference; do not silently translate or alter raw review text. Keep
  raw and normalized views clearly distinguishable in the demo.
- **Evidence rule:** the existing TASK 012 model predicts aspect/sentiment; it
  does not predict evidence spans. Do not fabricate evidence quotes in the
  demo or evaluation. Show only what the model actually produces.

### Evaluation Design

- **Model input:** tokenized `normalized_text` using the TASK 012 local
  tokenizer and `max_length` from TASK 012 config, with the same encoding
  behavior used during validation.
- **Inference:** load the saved TASK 012 checkpoint exactly as validated;
  deterministic inference on CPU; preserve the model's saved label mapping.
- **Thresholds:** report both fixed threshold sets from TASK 012
  `thresholds.json` (default `0.5` for every aspect and validation-tuned
  per-aspect thresholds). Label the tuned set as selected on TASK 012
  validation and not retuned here.
- **Metric views:** produce separate reports for:
  - full 463 draft-labeled test rows;
  - 54 student-verified audited test rows.
  Do not pool these label sources into a single headline metric.
- **Error analysis:** include per-aspect and per-language errors, confusion
  matrices, support/count warnings for rare aspects, and a bounded set of
  examples per category (using review IDs and short textual excerpts). Preserve
  the `product_quality` caveat from TASK 013 where relevant.
- **Baselines:** report at least all-no-aspect and majority-sentiment
  baselines under the same label view so absolute scores are interpretable.

### Gradio Demo Requirements

- Provide a local runnable app (for example `scripts/t015_gradio_app.py`) with
  launch command documented in `README.md` and the task report.
- Load the TASK 012 checkpoint locally; do not call external APIs or require
  network access for inference from the app.
- Input: one raw review string in Amharic, Afaan Oromoo, or mixed text.
- Outputs:
  - raw input text;
  - normalized text;
  - tokenizer split/token IDs for the input or selected complex words;
  - predicted aspects and each aspect's sentiment;
  - model probabilities or confidence values;
  - a concise research-prototype notice stating that predictions come from the
    saved model for demonstration and pointing to the project report for
    evaluation methodology and label scope.
- Handle empty/whitespace-only input, long input (truncate as in evaluation),
  and tokenizer/model errors gracefully.
- Include a short smoke test or CLI validation proving the app imports and
  produces deterministic predictions for fixed example inputs. Do not claim
  the app works without running it.
- Add the Gradio dependency only as needed, in the project virtual
  environment, and record the exact pinned version in requirements files.
  Do not upgrade unrelated packages.

### Deliverables

- `configs/t015_final_eval_demo.toml` — paths, frozen hashes, label-view
  definitions, fixed threshold choices, output paths, and demo settings.
- `scripts/t015_final_eval.py` (or equivalent name) — deterministic evaluation
  tool with commands to validate inputs, run test inference, compute both
  label views, write predictions/errors/metrics, and run integrity checks.
- `scripts/t015_gradio_app.py` (or equivalent name) — local Gradio demo.
- `runs/t015_final_eval/` (local/gitignored) — full-test and audited-subset
  predictions, metrics, confusion matrices, error examples, and manifest;
  preserve enough detail to regenerate reports.
- `docs/research/13_final_evaluation.md` — final evaluation methods, all
  results/tables, error analysis, caveats, and validation evidence.
- `docs/research/14_gradio_demo.md` — demo design, launch command, smoke-test
  output, limitations, and screenshots/instructions if available.
- Updates to `requirements.txt`/`requirements.lock` only for the verified
  Gradio dependency, and updates to `TASK.md`, `PROGRESS.md`, `README.md`, and
  `docs/final_report.md` after validated completion.
- No commits until the user reviews and approves the completed task.

### Acceptance Criteria

- [x] TASK 015 plan approved by the user before implementation begins.
- [x] No retraining, label revision, threshold re-tuning, or changes to TASK
      012 checkpoint/report or protected source artifacts occur.
- [x] Evaluation validates the 463-row frozen test split, model/tokenizer/
      threshold artifacts, and both label views; coverage and exclusions are
      reported exactly.
- [x] Full 463-row draft-label metrics and 54-row verified-student metrics are
      reported separately, including aspect/sentiment/pair metrics, confusion
      matrices, per-aspect/per-language breakdowns, support counts, and
      baselines.
- [x] Default and validation-tuned thresholds are both reported without
      test-based selection; tuned results carry the validation-tuning caveat.
- [x] Error analysis documents concrete error counts/examples and qualitative
      patterns, with the student-audit and `product_quality` caveats.
- [x] Gradio app loads the local TASK 012 checkpoint, handles raw/normalized
      text, tokenizer pieces, aspect/sentiment/probability output, and empty/
      long input gracefully; smoke test passes and instructions are documented.
- [x] Reproducibility checks, `py_compile`, deterministic regeneration, and
      protected-input unchanged checks pass; no fabricated metrics or claims.
- [x] `TASK.md`, `PROGRESS.md`, `README.md`, and `docs/final_report.md` are
      updated after validation; commit only after explicit user approval.

### Known Limitations

- Full-test metrics are evaluated against **AI-drafted** labels; they are not
  unbiased ground-truth accuracy. The 54 verified student-audited rows are a
  small, hard-case-enriched, single-reviewer subset, not native-speaker gold.
- Six unsure audit rows are excluded; 403 test labels remain un-audited drafts.
- TASK 013 found `product_quality` labels potentially misapplied in generic
  app/service reviews; the taxonomy/guideline ambiguity remains.
- Validation-tuned thresholds may be optimistic; test evaluation does not
  remove that selection caveat. Rare aspects and Afaan Oromoo support are
  small, so per-label metrics may be unstable.
- The model predicts aspect labels/sentiments, not evidence spans; the demo
  cannot provide verified quotes unless such extraction is explicitly built.
- No retrained model or AI second-pass labels exist because TASK 014 was
  cancelled due token budget.
- Gradio 6.34.0 is installed in `.venv` and recorded in requirements files;
  the smoke test verified local launch and deterministic output. The forced
  `tomlkit` 0.15.3 → 0.14.0 downgrade is documented in
  `docs/research/14_gradio_demo.md`.
