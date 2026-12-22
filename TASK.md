# TASK.md — Current Task

> **Rule:** This file contains ONLY the current task. Do not work on anything else, and do not start the next task without user approval.

---

## TASK 012 — Custom ABSA Aspect and Per-Aspect Sentiment Heads (Step 8)

**Status:** Completed — awaiting user review
**Date:** 2026-12-23
**Completed:** 2026-12-25
**Stage:** Phase 1 / Stage 4–5 → custom ABSA modeling and validation evaluation
**Depends on:** TASK 011 MLM-adapted checkpoint; TASK 010A frozen split; TASK 008 draft ABSA labels

### Objective

Implement and train custom ABSA classification heads on top of the saved
MLM-adapted AfriBERTa checkpoint (`models/afriberta_mlm_adapted/`), using the
Play `train` split for training and the Play `validation` split for selection
and reporting. The model must predict:

1. which aspects are present in a review (multi-label, 10 aspects); and
2. for each present aspect, its sentiment (`positive`, `negative`, `neutral`).

This task produces a validation-evaluated draft-label prototype. It does **not**
evaluate the frozen `test` split, claim final ABSA accuracy, or build the
Gradio/Streamlit application.

### Data and Label Contract

- Input text: normalized Play review text joined by `review_id` from
  `data/annotation/annotation_pool.jsonl`.
- Labels: `data/annotation/absa_annotations.jsonl` (all 3,087 rows;
  `assistant_draft`, `pending_review`; do not modify these files).
- Split manifest: `data/splits/absa_splits.jsonl` (`split_v1`).
  - `train`: 2,161 reviews (990 with aspects, 1,171 without; 1,202 aspect rows)
  - `validation`: 463 reviews (213 with aspects, 250 without; 260 aspect rows)
  - `test`: 463 reviews — **do not load test labels/text for training,
    threshold tuning, checkpoint selection, or evaluation in this task**
- Fixed aspect list (10): `ui`, `transaction_speed`, `reliability`,
  `customer_service`, `security`, `payment_experience`, `app_performance`,
  `delivery_experience`, `product_quality`, `other`.
- Fixed sentiment list (3): `positive`, `negative`, `neutral`.
- Aspect target: 10-element binary multi-label vector; a review with
  `aspects: []` has an all-zero target.
- Sentiment target: one label for each present aspect; absent aspects are
  masked out of the sentiment loss/readout. Aspect rows are unique per review.
- Validate every annotation row joins to a split and text row, and that the
  train/validation counts and label vocabularies match exactly.
- Preserve language metadata (`am`, `om`, `mixed`) for per-language reporting.
- Known sparse/zero-support draft-label cells to report honestly, not silently
  drop: `product_quality` (5 train / 1 validation aspect rows);
  `delivery_experience` (12 train / 3 validation); `customer_service:neutral`
  and `delivery_experience:neutral` absent in train; zero-support cells also
  occur in validation. Use train-only class weighting and report support.

### Model Design

- Load the TASK 011 adapted encoder from
  `models/afriberta_mlm_adapted/` strictly with local files; verify vocab size
  **70,298** and record checkpoint hashes.
- Build a custom PyTorch ABSA module (not a stock sequence-classification
  wrapper):
  - shared AfriBERTa encoder initialized from the adapted checkpoint;
  - attention-mask mean pooling over non-padding token states with dropout;
  - custom **aspect head**: 10 independent sigmoid outputs trained with
    `BCEWithLogitsLoss` (train-only `pos_weight`, configurable/capped);
  - custom **sentiment head**: 10 × 3 outputs trained with cross-entropy
    masked to aspects present in the gold review.
- Start with a CPU-friendly configuration and record actual runtime. Proposed
  initial values (expose all in TOML; adjust only with recorded rationale):
  `max_length=128`, batch size 8, AdamW, head LR `1e-3`, encoder LR `2e-5`,
  weight decay `0.01`, warmup 10%, seed 42, up to 5 epochs with validation
  selection/early stopping. Compare a frozen-encoder baseline with an
  unfrozen/top-layer-finetuned run if feasible; select only by validation.
- Store aspect/sentiment label orders, threshold choices, and model config in
  the saved checkpoint/report; verify finite logits and reload consistency.

### Evaluation and Reporting (Validation Only)

- Compute validation metrics on the 463 validation reviews only; tune aspect
  probability thresholds on validation and report both default `0.5` and tuned
  validation behavior, clearly noting any optimism from tuning.
- Required metrics:
  - Aspect presence: micro and macro precision/recall/F1, per-aspect support
    and per-aspect scores; fraction of no-aspect reviews.
  - Sentiment: gold-aspect-conditioned and end-to-end (predicted aspect)
    micro/macro F1; per-aspect sentiment scores; 3-class confusion matrix for
    sentiment (and aspect confusion/support summary).
  - Per-language (`am`, `om`, `mixed`) breakdown on validation.
  - Simple baselines for context: all-no-aspect and majority-sentiment.
  - Qualitative error analysis: representative false-positive/negative aspects,
    polarity errors, and Amharic/Oromo/mixed failure cases.
- Clearly label all results as **draft-label validation results**, not native
  speaker-verified gold ABSA performance.
- Do not evaluate or select on the frozen `test` split. Final test evaluation
  requires a later approved task after label review.

### Planned Deliverables

- `configs/t012_absa_heads.toml` — model/tokenizer paths, label mappings, data
  contract, training hyperparameters, thresholds, and output paths.
- `scripts/t012_absa_heads.py` — data/leakage checks, custom heads, training,
  validation selection, metrics/confusion matrices, qualitative examples,
  checkpoint save/reload smoke test, and report generation (`run` and
  `validate` commands).
- `models/t012_absa_heads/` — selected local checkpoint/head state, tokenizer,
  label mapping, thresholds, and `absa_report.json` (local, gitignored).
- `runs/t012_absa/` — logs, TensorBoard events, validation predictions, and
  selection details (local, gitignored).
- `docs/research/11_absa_heads.md` — design, actual config, validation metrics,
  confusion matrices, language breakdown, error analysis, and limitations.
- Updated `README.md`, `PROGRESS.md`, `TASK.md`, and `docs/final_report.md`
  after implementation/review. Pin any new dependencies only if necessary.

### Acceptance Criteria

- [x] Train/validation/test split usage is verified: only 2,161 train and 463
      validation reviews are loaded for modeling; zero test rows are used.
- [x] Annotation joins, label vocabularies, aspect targets, sentiment masks,
      and deterministic seed/data checks pass and are recorded.
- [x] Custom aspect and per-aspect sentiment heads are implemented in PyTorch
      on top of the local TASK 011 adapted checkpoint; no stock classification
      wrapper replaces the required custom heads.
- [x] Training uses only Play `train`; checkpoint/threshold selection uses only
      Play `validation`; TensorBoard/log history is saved.
- [x] Validation report includes aspect precision/recall/F1, sentiment
      micro/macro F1, support, confusion matrices, per-language breakdown,
      baselines, and qualitative error examples.
- [x] Rare/zero-support draft-label cells and draft-label status are explicitly
      documented; no results are presented as native-speaker gold.
- [x] Selected checkpoint reloads locally and produces finite outputs with the
      expected aspect/sentiment shapes; `validate` checks pass.
- [x] Frozen test split is untouched; no final test evaluation or deployment
      work is included.
- [x] `py_compile`, new validation checks, and report/documentation updates
      complete; ask for user review before committing.

### Completion Record (2026-12-25)

- Implemented `configs/t012_absa_heads.toml` and
  `scripts/t012_absa_heads.py` (`run` and `validate`), with custom PyTorch
  `AbsaModel` heads on the local TASK 011 adapted encoder (vocab 70,298).
- Training: full fine-tune, 4 epochs completed (early stopping patience 2),
  best epoch **2** at step **542**, **2,462.38 s** training / **2,494.86 s**
  total. Validation-only selection used
  mean(aspect macro F1, gold-conditioned sentiment macro F1).
- Best-epoch validation metrics (draft labels only; default threshold 0.5):
  aspect macro F1 **0.3331**, micro F1 **0.4253**; gold-aspect-conditioned
  sentiment macro F1 **0.7395**, accuracy/micro F1 **0.8346**; end-to-end pair
  macro F1 **0.2020**, micro F1 **0.3680**.
- Tuned-on-validation thresholds: aspect macro F1 **0.4014**, micro F1
  **0.4812**; end-to-end pair macro F1 **0.2292**, micro F1 **0.4266**
  (optimistic; same validation set used for tuning).
- Saved checkpoint: `models/t012_absa_heads/` (`model.safetensors` SHA-256
  `a3448dcd60700a47a76cb7808b521a02fa7603f003e08edef06ee2cc49ee058e`);
  report `absa_report.json` SHA-256
  `702288398db3c0a2bd1bff0559e06f8cd42025e1ecabf6662a6dcdedff6fbc56`.
- Run artifacts and TensorBoard: `runs/t012_absa/` (local, gitignored).
- Report: `docs/research/11_absa_heads.md`.
- `py_compile` passed; `validate` passed **174/174 checks**; smoke/reload
  produced finite aspect `[3, 10]` and sentiment `[3, 10, 3]` logits with
  `max_abs_diff = 0.0`; zero frozen test rows used; protected inputs unchanged.
- No commit has been created; awaiting user review.

### Known Risks and Decisions

- All labels are `assistant_draft`/`pending_review`; native-speaker review is
  still required before claiming final ABSA quality.
- Severe class imbalance and rare/zero-support aspect-sentiment pairs mean
  macro metrics on validation may be unstable; report support and caveats.
- Play language distribution is imbalanced (train: 1,542 `am`, 364 `om`,
  255 `mixed`; validation: 330 `am`, 78 `om`, 55 `mixed`); Oromo/mixed results
  need separate reporting.
- CPU fine-tuning of a 125M-parameter model is nontrivial; use a bounded,
  reproducible configuration and record actual runtime; do not run unbounded
  hyperparameter searches.
- Freezing/unfreezing strategies must be compared on validation only; the
  frozen test split remains reserved for final approved evaluation.
- Large checkpoints and run artifacts remain local/gitignored; do not commit
  them or modify protected data/model/tokenizer inputs.
