# TASK.md — Current Task

> **Rule:** This file contains ONLY the current task. Do not work on anything else, and do not start the next task without user approval.

---

## TASK 010 — AfriBERTa Embedding Resize for the Extended Tokenizer (Step 6)

**Status:** Completed — committed
**Date:** 2026-12-22
**Stage:** Phase 1 → model preparation (pipeline Step 6)
**Depends on:** TASK 009 extended tokenizer (70,298 tokens); TASK 010A frozen split

### Objective

Load the pinned AfriBERTa model, resize its token embeddings from **70,006** to
**70,298** so they match the extended tokenizer, preserve every existing token
row, initialize the 292 new rows deterministically, and save a reloadable
checkpoint for the later MLM and ABSA tasks.

This task is **embedding resize and structural verification only**. It does not
perform MLM adaptation, supervised ABSA training, evaluation, or deployment.

### Scope

- Install and pin the required model dependencies (`torch`, and any missing
  `transformers`/model-loading packages) in the project environment. Use a
  CPU-compatible installation; no GPU is required for this task.
- Load:
  - tokenizer: `tokenizer/afriberta_extended/` (length **70,298**);
  - model: `castorini/afriberta_large` at revision
    `231d92411ab8a99add67eda412ee948c74a4b179`.
- Record the resolved model class, config, license, and dependency versions.
- Resize the model embeddings to `len(tokenizer)`:
  - input embedding shape: `70,006 × hidden_size` → `70,298 × hidden_size`;
  - resize the output/LM-head embeddings as required by the model’s tying
    configuration;
  - keep old rows exactly aligned; no reordering or retraining.
- Initialize the 292 new rows using a documented deterministic method
  (mean of the existing embedding rows, unless the model API requires a
  different documented approach). Record the method and resulting statistics.
- Preserve and verify the base `<unk>` behavior: token IDs 3 and 4 both decode
  as `<unk>`, and the model config remains valid.
- Save a self-contained resized checkpoint under `models/` with model config,
  weights, tokenizer files, and a machine-readable `resize_report.json`.
- Add the local model directory to `.gitignore`; do **not** commit model weights.
- Run a CPU smoke test on a small review batch and confirm finite logits with
  vocabulary dimension **70,298**.
- Reload the saved checkpoint and confirm the tokenizer length, embedding shape,
  token IDs, and smoke-test outputs match the in-memory model within tolerance.

### Planned Deliverables

- `configs/t010_embedding_resize.toml` — pinned model revision, tokenizer path,
  output path, initialization method, smoke-test settings, expected sizes.
- `scripts/t010_resize_embeddings.py` — deterministic resize, save, reload, and
  validation commands.
- `models/afriberta_extended_resized/` — local checkpoint (gitignored):
  model weights, config, tokenizer files, and `resize_report.json`.
- `docs/research/09_embedding_resize.md` — method, checks, versions, hashes,
  checkpoint size, limitations, and reproduction commands.
- Updated `requirements.txt`, `requirements.lock`, `.gitignore`, `README.md`,
  `PROGRESS.md`, and `TASK.md` when the task is implemented and reviewed.

### Acceptance Criteria

- [x] Extended tokenizer reloads with length exactly **70,298**; base length is
      **70,006**; difference is exactly **292**.
- [x] Model loads from the pinned revision and resolves to a documented
      architecture/class.
- [x] Embedding resize produces the expected input and output/LM-head shapes;
      tied weights are handled correctly.
- [x] All **70,006** old token rows are unchanged; old token IDs still map to the
      same vectors.
- [x] All **292** new rows are finite and initialized by the documented method;
      no row is accidentally left uninitialized.
- [x] Tokenizer IDs for the 150 selected lexemes resolve correctly, including
      new IDs `70,006`–`70,297` and reused base IDs.
- [x] CPU smoke test returns finite logits with vocabulary dimension **70,298**
      for a small batch; no training is performed.
- [x] Saved checkpoint reloads successfully and reproduces the in-memory smoke
      outputs within tolerance.
- [x] Checkpoint is self-contained and its tokenizer matches the extended
      tokenizer.
- [x] `<unk>` IDs 3/4 behavior and special-token IDs are documented and
      unchanged.
- [x] No files under `data/raw/`, `data/processed/`, `data/annotation/`,
      `data/splits/`, or `tokenizer/` are modified.
- [x] No MLM, supervised training, classification heads, model evaluation,
      test-split access, or Gradio work is performed.
- [x] No model quality metric is claimed; this task produces structural checks,
      not ABSA accuracy/F1 results.
- [x] Dependencies are pinned and the environment is reproducible; model weights
      are not committed.
- [x] `py_compile` passes; the resize/reload validation passes; the report
      records exact commands, hashes, versions, and limitations.
- [x] No commit until the user reviews the resize artifacts.

### Known Risks and Decisions

- Installing PyTorch is a large environment change; use a pinned CPU-compatible
  wheel and record the exact version.
- AfriBERTa may resolve to a specific XLM-R-style class; inspect the model config
  rather than assuming the class.
- Mean initialization is deterministic but may not be optimal for downstream
  MLM; this is an explicit, documented choice that can be revisited later.
- The tokenizer extension was selected before the split; this remains a mild
  transductive caveat for later evaluation.
- The base tokenizer’s duplicate `<unk>` IDs are preserved; do not “fix” them in
  this task.
- Model quality baselines and validation/test evaluation belong to the later
  evaluation task. The frozen test split must not be used here.
