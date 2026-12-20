# TASK.md — Current Task

> **Rule:** This file contains ONLY the current task. Do not work on anything else, and do not start the next task without user approval.

---

## TASK 011 — Full-Pool One-Epoch AfriBERTa MLM Adaptation (Step 7)

**Status:** Completed — awaiting user review
**Date:** 2026-12-22
**Completed:** 2026-12-23
**Stage:** Phase 1 / Stage 4 → model adaptation (pipeline Step 7)
**Depends on:** TASK 010 resized checkpoint; TASK 010A frozen split (test reserved for final evaluation only)

### Objective

Run a reproducible, CPU-runnable masked-language-modeling (MLM) adaptation
experiment starting from the resized `XLMRobertaForMaskedLM` checkpoint, using
all Play `train` text plus a deterministic auxiliary external Amharic/Oromo
sample for one full epoch. Measure validation loss/perplexity before and after
adaptation, save the best validation-selected checkpoint, and record training
logs and a comparison report without touching the frozen test split.

This is an MLM adaptation experiment only. It does not train ABSA heads, run
ABSA evaluation, touch the test split, or build the Gradio app.

### Scope

- Load the **TASK 010 checkpoint** and its matching extended tokenizer from
  `models/afriberta_extended_resized/` (limited to local files); verify vocab
  size 70,298 before training.
- Read data without modifying it:
  - `data/splits/absa_splits.jsonl` — separate Play `train`, `validation`, and
    frozen `test` review IDs.
  - `data/annotation/annotation_pool.jsonl` — normalized review text for Play
    rows.
  - `data/processed/external/corpus.jsonl` — auxiliary `am`/`om` text only
    (external labels are not used).
- Build the MLM training pool:
  - all **2,161 Play `train`** reviews;
  - a deterministic external sample of **4,000 texts** (2,000 `am`, 2,000
    `om`) using seed 42;
  - record exact source counts, filtering, and sampled IDs/text hashes.
- Build the MLM validation set from the **463 Play `validation`** reviews.
  Never use the frozen **463 test** reviews for training, MLM validation,
  checkpoint selection, or tuning.
- Verify that train and validation review IDs are disjoint from test and from
  each other, and that no test text is loaded into any MLM dataset.
- Use the resized checkpoint as the starting model and unchanged tokenizer.
  Tokenize with truncation and `max_length=128`.
- Measure the **before-training validation baseline**:
  - loss and perplexity on the fixed validation set;
  - use fixed tokenization and deterministic masking seeds 42, 43, 44 so
    baseline and post-adaptation evaluation use identical masks;
  - save the baseline metrics before any optimizer step.
- Configure a full-pool, one-epoch CPU training run using Hugging Face `Trainer`
  and `DataCollatorForLanguageModeling` (`mlm=True`, `mlm_probability=0.15`):
  - `max_steps=771` (`ceil(6,161 / 8)`), `per_device_train_batch_size=4`,
    `gradient_accumulation_steps=2`, `max_length=128`, `learning_rate=5e-5`,
    `warmup_ratio=0.1`, seed 42;
  - expose all values in the TOML config; record actual values and runtime;
  - perform periodic validation evaluation and save/select the checkpoint with
    the best validation loss; do not select via test data.
- Log training and validation loss curves with **TensorBoard** under
  `runs/t011_mlm/` using Hugging Face `Trainer` (`report_to=["tensorboard"]`).
  Install and pin `tensorboard` if missing; do not add W&B unless approved.
- After adaptation, evaluate the selected checkpoint on the **same fixed
  validation set and masking seeds** and compare baseline vs. adapted loss and
  perplexity.
- Save the selected adapted checkpoint locally at
  `models/afriberta_mlm_adapted/` (gitignored) with the matching tokenizer and
  a machine-readable `mlm_report.json`.
- Save TensorBoard event files and run logs under `runs/t011_mlm/`
  (gitignored).
- Write a human-readable report at `docs/research/10_mlm_adaptation.md` with
  data selection, config, versions, exact commands, baseline vs. post metrics,
  curves summary, runtime, checkpoint/hash details, limitations, and whether
  the adaptation improved validation loss.
- Do not modify `data/raw/`, `data/processed/`, `data/annotation/`,
  `data/splits/`, `tokenizer/`, or `models/afriberta_extended_resized/`.

### Planned Deliverables

- `configs/t011_mlm_adaptation.toml` — model/tokenizer paths, data selection,
  sampling seed and quotas, max length, masking seeds, training budget,
  evaluation and logging settings.
- `scripts/t011_mlm_adapt.py` — data loading, test-exclusion guards, baseline
  evaluation, MLM training, TensorBoard logging, checkpoint selection,
  post-evaluation, and report generation.
- `docs/research/10_mlm_adaptation.md` — method, metrics, logs, limitations,
  and reproduction commands.
- `models/afriberta_mlm_adapted/` — selected local checkpoint (gitignored),
  including `mlm_report.json`.
- `runs/t011_mlm/` — TensorBoard events and local run artifacts (gitignored).
- Updated `.gitignore` for `runs/`, pinned dependency files for TensorBoard,
  and updated `README.md`, `PROGRESS.md`, `TASK.md`, and `docs/final_report.md`.

### Acceptance Criteria

- [x] The resized TASK 010 checkpoint and extended tokenizer load locally;
      vocab size is exactly **70,298** and source tokenizer files are unchanged.
- [x] Training uses all 2,161 Play `train` reviews plus a deterministic
      4,000-text external sample (2,000 `am`, 2,000 `om`, seed 42); exact
      counts and hashes are reported.
- [x] The training run covers the full 6,161-text pool once (771 optimizer
      steps, 1.0 epoch, 100% coverage).
- [x] Validation uses exactly the 463 Play `validation` reviews; zero frozen
      **test** rows are loaded for training or validation.
- [x] Train/validation/test ID and text leakage checks pass and are recorded.
- [x] Baseline validation loss and perplexity are saved **before** training.
- [x] Baseline and post-adaptation evaluations use the same fixed validation
      inputs and masking seeds; per-seed and mean values are reported.
- [x] Training runs with the pinned resized checkpoint and
      `DataCollatorForLanguageModeling`; actual steps, batch size, sequence
      length, learning rate, runtime, and device are reported.
- [x] TensorBoard event files exist under `runs/t011_mlm/` and contain
      training/evaluation loss history.
- [x] Checkpoint selection uses validation loss only; the selected checkpoint
      is saved locally, reloads, and produces finite logits with vocab dimension
      70,298 on a smoke batch.
- [x] The report includes a clear baseline vs. adapted comparison and does not
      claim improvement if validation loss is not lower.
- [x] No ABSA heads, supervised ABSA training, test-set ABSA metrics,
      confusion matrices, or Gradio work are performed.
- [x] `py_compile` passes; validation/leakage checks and checkpoint smoke test
      pass; no modifications occur in protected data/model/tokenizer inputs.
- [x] No commit until the user reviews the MLM artifacts.

### Completion Record (2026-12-23)

- Validation mean loss: **5.321945 → 4.496408** (perplexity
  **204.78 → 89.69**, **-15.512%**); all three seeds improved.
- Full-pool one-epoch run: **771 steps**, **6,161 of 6,161 examples processed**
  (100%, 1.0 epoch), CPU training runtime **2,978.18 s (49 min 38 s)**;
  selected checkpoint at **step 771**.
- Output checkpoint: `models/afriberta_mlm_adapted/` (local, gitignored);
  `model.safetensors` SHA-256
  `91bb995f17b6ff79c35a883ce6ff8eba678b9445069185fc274b2127858ff771`.
- Run artifacts and TensorBoard events: `runs/t011_mlm/` (local, gitignored).
- Report: `docs/research/10_mlm_adaptation.md`.
- `validate`: **81/81 checks passed**; smoke logits finite with vocab dimension
  70,298 and reload `max_abs_diff = 0.0`; frozen test split untouched.
- The earlier 50-step/400-example development pilot is archived locally under
  `models/afriberta_mlm_adapted_pilot50/` and `runs/t011_mlm_pilot50/`.
- No commit has been created; awaiting user review.

### Known Risks and Decisions

- CPU MLM training for this large model is slow; a 50-step pilot supported the
  decision to run one full epoch (771 steps / 6,161 texts) rather than launch
  an unbounded multi-epoch experiment. Actual runtime and coverage are recorded.
- MLM adaptation may not improve validation loss on this small Play validation
  set; report the result honestly and keep the baseline comparison.
- External text is social-media/auxiliary domain data and is not ABSA-labeled;
  its inclusion is for language/domain adaptation only and may introduce
  domain mismatch.
- Masking randomness can obscure small changes; fixed masking seeds and
  identical validation inputs are required for fair comparison.
- The TASK 009 tokenizer extension was selected before the TASK 010A split;
  this mild transductive caveat remains documented for later evaluation.
- Only train and validation data may influence optimization or checkpoint
  selection. The frozen test split must remain untouched until final ABSA
  evaluation in a later task.
- Model checkpoints are large and remain local/gitignored; only configs,
  scripts, reports, and pinned metadata are candidates for commit.
