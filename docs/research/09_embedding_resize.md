# Stage 4 — AfriBERTa Embedding Resize (TASK 010, Step 6)

**Date:** 2026-12-22
**Status:** Completed — committed
**Depends on:** TASK 009 extended tokenizer; TASK 010A frozen split
**Route:** Resize the pretrained AfriBERTa embeddings to match the TASK 009
extended tokenizer. No MLM adaptation, classification heads, training, or
evaluation in this task.

## Summary

- Loaded `castorini/afriberta_large` at pinned revision
  `231d92411ab8a99add67eda412ee948c74a4b179` (MIT) as
  `XLMRobertaForMaskedLM` (`XLMRobertaConfig`, XLM-R architecture, 10 layers,
  hidden size 768, tied word embeddings).
- Loaded `tokenizer/afriberta_extended/` with **70,298** tokens, up from the
  base **70,006** tokens (**292** new IDs, **8** reused base IDs).
- Resized input embeddings and output/LM-head embeddings from
  `70,006 × 768` to **`70,298 × 768`**, and resized the output bias from
  70,006 to **70,298**.
- Preserved all old token rows and the old output bias exactly.
- Initialized the 292 new embedding rows with the **mean of the existing input
  embedding rows** (deterministic); set the new output-bias entries to zero.
- CPU smoke test passed: logits shape **`[3, 11, 70,298]`**, all finite.
- Saved the resized model to `models/afriberta_extended_resized/` (gitignored);
  reload output matched exactly (`max_abs_diff = 0.0`).
- All 22 resize checks and all 17 reload/validate checks passed.

## Environment

| Component | Version / value |
|---|---|
| Python | 3.12.3 |
| PyTorch | `torch==2.16.0+cpu` |
| Transformers | `transformers==5.27.1` |
| Tokenizers | `tokenizers==0.23.3` |
| Safetensors | `safetensors==0.8.0` |
| Device / dtype | CPU / `float32` |

PyTorch was installed from the CPU wheel index and recorded in
`requirements.txt` and `requirements.lock`. No project inputs or tokenizer files
were modified.

## Model and Tokenizer Contract

| Field | Value |
|---|---|
| Model repo | `castorini/afriberta_large` |
| Revision | `231d92411ab8a99add67eda412ee948c74a4b179` |
| License | MIT |
| Resolved model class | `XLMRobertaForMaskedLM` |
| Config class / model type | `XLMRobertaConfig` / `xlm-roberta` |
| Hidden size | 768 |
| Hidden layers | 10 |
| Tied word embeddings | `True` |
| Base tokenizer length | 70,006 |
| Extended tokenizer length | 70,298 |
| New token IDs | 70,006–70,297 (292 IDs) |
| Reused base IDs | 8 |
| `<unk>` behavior | config `unk_token_id` 4; tokenizer emits ID 3 for OOV characters; both IDs decode as `<unk>` |

The `<unk>` quirk is preserved from TASK 009; it was not changed in this task.

## Resize Method

1. Load the base model and record the original input embedding rows, LM-head
   rows (if untied), and LM-head bias rows.
2. Call `resize_token_embeddings(70,298, mean_resizing=False)`.
3. Initialize rows `70,006:70,298` of the input embedding matrix with the mean
   vector of the old 70,006 input rows. Because `tie_word_embeddings=True`, the
   output embedding shares the same resized weight.
4. Set new LM-head bias entries to zero.
5. Verify old rows, new rows, shapes, tying, and tokenizer IDs.
6. Run a finite CPU forward pass, save with `safetensors`, reload, and compare
   outputs.

| Resize statistic | Value |
|---|---:|
| New-row mean | -0.017119916 |
| New-row std | 0.014567678 |
| Mean-row norm | 0.622957766 |
| New rows finite | Yes |
| New rows all-zero | No |
| Old input rows unchanged | Yes |
| Old output rows unchanged | Yes |
| Old output bias unchanged | Yes |
| Tied before / after | Yes / Yes |

Mean initialization is deterministic and auditable, but it is **not a learned
representation**; the new rows will be adapted later during MLM/model training.

## Validation

`resize` ran 22 required checks; `validate` reloaded the saved checkpoint and
ran 17 checks.

Key results:

| Check | Result |
|---|---|
| Tokenizer lengths 70,006 → 70,298 | PASS |
| New IDs contiguous `70,006`–`70,297` | PASS |
| All 300 added entries resolve to metadata IDs | PASS |
| Old token vocab IDs unchanged vs base tokenizer | PASS |
| `<unk>` IDs 3/4 behavior preserved | PASS |
| Input embedding shape `[70,006, 768]` → `[70,298, 768]` | PASS |
| Output embedding shape `[70,298, 768]` | PASS |
| LM-head bias shape `70,298` | PASS |
| Old input/output rows and output bias unchanged | PASS |
| New input rows finite, mean-initialized, non-zero | PASS |
| New output bias entries zero | PASS |
| Tied embedding configuration preserved | PASS |
| Smoke logits shape `[3, 11, 70,298]` | PASS |
| Smoke logits finite | PASS |
| Reload weights match in-memory model | PASS |
| Reload logits match in-memory logits | PASS (`max_abs_diff = 0.0`) |
| Saved tokenizer matches extended tokenizer | PASS |
| Checkpoint file hashes match report | PASS |
| Tokenizer directory unchanged during resize | PASS |

Smoke-test texts:

- `ቴሌብር አፑ ጥሩ ነው ግን ግብይት በጣም ይዘገያል`
- `መተግበሪያው ፈጣን ነው።`
- `telebirr baay'ee gaarii dha`

## Checkpoint

Path: `models/afriberta_extended_resized/` (gitignored; not committed)

| File | Bytes | SHA-256 |
|---|---:|---|
| `config.json` | 781 | `e0a9f25a6472e7109cb1f1a95dd08dca9ce8ffc642a24ca8f06b450fbc06b7b6` |
| `model.safetensors` | 503,728,584 | `b896f50143c746e2c6bab3e35f26989ec9a09c1a958f26ecddc1f5d877d011c1` |
| `tokenizer.json` | 5,032,580 | `3bca2ae75fb1b3aec88119b25332ba0287f76c7363e7cf00277040748ca8f7e5` |
| `tokenizer_config.json` | 453 | `7fccc75ae04fb60d9bb5c2764db3288fae03da10f85946700990deaba6e0c227` |
| `resize_report.json` | 5,437 | `50d941e811df0b631c0b43f2cad4028f7b8dbaf761c122d40eb8cc2bcfdc006f` |
| **Checkpoint files total** | **508,762,398** | |

`config.json` and `model.safetensors` and the tokenizer files are listed in the
report; `resize_report.json` is the human/machine-readable validation report.
The checkpoint is self-contained for reloading with
`AutoModelForMaskedLM.from_pretrained(..., local_files_only=True)` and the
matching tokenizer.

## Limitations

- The 292 new embedding rows are mean-initialized and are not trained; no
  quality claim is made about them.
- New LM-head bias entries are zero, a deliberate neutral initialization.
- The TASK 009 lexeme extension was selected before the TASK 010A split; this
  remains a mild transductive caveat for later evaluation.
- No MLM adaptation, supervised ABSA heads, evaluation metrics, or Gradio demo
  were implemented in this task.
- Model weights are large and remain local (gitignored); only the config,
  script, report, and pinned dependency metadata are committed.
- No visual/GPU performance check was performed; the smoke test ran on CPU.

## Reproduction

```bash
.venv/bin/python scripts/t010_resize_embeddings.py resize
.venv/bin/python scripts/t010_resize_embeddings.py validate
```

Config: `configs/t010_embedding_resize.toml`.

## Artifacts

- `configs/t010_embedding_resize.toml`
- `scripts/t010_resize_embeddings.py`
- `models/afriberta_extended_resized/` (local, gitignored checkpoint)
- `models/afriberta_extended_resized/resize_report.json`
- `docs/research/09_embedding_resize.md` (this report)
- Updated `requirements.txt`, `requirements.lock`, `.gitignore`, `README.md`,
  `PROGRESS.md`, `TASK.md`, and `docs/final_report.md`

## Recommended Next Task

**TASK 011 — Bounded MLM adaptation (optional) or direct ABSA head setup**

After user review/approval of this resize checkpoint:

1. Use the resized checkpoint and extended tokenizer.
2. If MLM adaptation is performed, train on `train` text plus external text,
   tune on `validation`, and never touch the frozen `test` split.
3. Log loss curves and validation metrics for comparison.
4. Set up aspect/sentiment heads only after the adaptation decision is
   reviewed.
