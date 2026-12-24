---
license: mit
language:
  - am
  - om
tags:
  - afriberta
  - masked-language-modeling
  - mlm-pilot
  - amharic
  - afaan-oromoo
  - archived-checkpoint
base_model: castorini/afriberta_large
library_name: transformers
---

# AfriBERTa MLM Adaptation — Archived 50-Step Pilot (TASK 011)

**Archived development checkpoint; not selected for the final pipeline.**
This folder preserves an early bounded MLM pilot from TASK 011. It was
superseded by the full-pool one-epoch checkpoint in `afriberta_mlm_adapted/`
and was not used to train or evaluate the final `t012_absa_heads/` ABSA model.

Use `afriberta_mlm_adapted/` for downstream work. Keep this folder only for
experiment-history reproducibility.

## Provenance and role

- Base model: `castorini/afriberta_large`, revision
  `231d92411ab8a99add67eda412ee948c74a4b179`, MIT license.
- Initial checkpoint: `afriberta_extended_resized/` (TASK 010), model SHA-256
  `b896f50143c746e2c6bab3e35f26989ec9a09c1a958f26ecddc1f5d877d011c1`.
- Model class: `XLMRobertaForMaskedLM`; 125,927,066 parameters; vocab size
  70,298; float32 CPU; same extended tokenizer as the final encoder.
- This is a **50-step pilot** over the 6,161-text training pool. It processes
  400 examples (`50 × 8` examples/optimizer step), about 6.49% of one pass
  through the pool; it does not traverse the full pool.
- The selected full-pool run (`afriberta_mlm_adapted/`) uses 771 steps and 6,161
  examples. The pilot is retained as a development artifact, not as a
  contender in final model selection.

## Pilot training configuration

- Training pool: 6,161 texts (2,161 Play `train` + 4,000 deterministic external
  texts: 2,000 `am`, 2,000 `om`, seed 42). Validation: 463 Play `validation`
  reviews; frozen test split not used for training/validation.
- One partial pass: **50 optimizer steps**, **400 examples processed**.
- Batch: 4 per device × gradient accumulation 2 = 8 examples/optimizer step.
- Learning rate 5e-5, linear schedule, 10% warmup (5 steps), AdamW, max grad
  norm 1.0, seed 42, `max_length = 128`.
- CPU training runtime: 475.85 s (about 7 min 56 s).
- Eval/save every 10 steps; best (and final) checkpoint at global step **50**,
  selected by mean fixed-mask validation loss across seeds 42/43/44.

## Pilot validation results

Fixed-mask validation loss/perplexity across seeds 42, 43, 44:

| Checkpoint | Mean loss | Mean perplexity |
|---|---:|---:|
| Baseline (`afriberta_extended_resized`) | 5.321945 | 204.78 |
| **Pilot step 50 (this checkpoint)** | **5.028957** | **152.77** |

Change: loss `-0.292988` (`-5.505%`); validation loss improved on all three
masking seeds. The full-pool run reaches 4.496408 (perplexity 89.69), which is
why this pilot was superseded.

## Files and checksums

The table covers the checkpoint and report files; `README.md` itself is not
listed.

| File | Bytes | SHA-256 |
|---|---:|---|
| `config.json` | 782 | `437f9e2703d4fec5f1cd507aa5c116a2de531392ef7c59faec0d31e3a4e67afe` |
| `model.safetensors` | 503,728,584 | `533eb4a288b9a920daf62dd7a1fbadf5adb4cb329d1ee7a6493d37e99bded491` |
| `tokenizer.json` | 5,032,426 | `d6e52d176e1ad679f8b4f8190371e51140ec2b308d46ed29f7345b3f33c2db1f` |
| `tokenizer_config.json` | 642 | `1eb5b28bc46af2a79bb4b7e6a70905a58079cc104c15f739f10d68029fdacfd5` |
| `mlm_report.json` | 29,350 | `8a6798f4d02c0fd8ad2b99b87753e893c3c221d32628a8948a70e49a7aeae77b` |

Checkpoint files excluding the report total 508,762,434 bytes; including
`mlm_report.json` the folder totals 508,791,784 bytes.

**Report metadata note:** the archived `mlm_report.json` records
`checkpoint.directory` as `models/afriberta_mlm_adapted` from the original
configuration, but the archived files in this folder are the pilot-50 weights
(SHA-256 `533eb4...`) and live under `models/afriberta_mlm_adapted_pilot50/`.

## Usage (inspection only)

```python
from transformers import AutoModelForMaskedLM, AutoTokenizer

model_dir = "models/afriberta_mlm_adapted_pilot50"
tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
model = AutoModelForMaskedLM.from_pretrained(model_dir, local_files_only=True)
model.eval()

batch = tokenizer(
    ["ቴሌብር አፑ ጥሩ ነው ግን ግብይት በጣም ይዘገያል"],
    return_tensors="pt",
    truncation=True,
    max_length=128,
)
outputs = model(**batch)
print(outputs.logits.shape)
```

Do not use this pilot for ABSA inference; use `t012_absa_heads/`. Do not use it
as a final encoder; use `afriberta_mlm_adapted/`.

## Limitations

- Bounded pilot: only 400 of 6,161 pool texts (6.49%) processed in 50 steps.
- Single training seed; no hyperparameter search; CPU-only.
- Validation uses 463 Play reviews and three deterministic masking seeds; no
  held-out test or ABSA evaluation was performed.
- External texts are auxiliary social/benchmark data, not ABSA-labeled or
  domain-matched.
- `max_length = 128` truncation applies.
- The tokenizer extension was selected before the task split.
- Not selected for the final pipeline; results are archived for provenance.

## Reproduction and archive

The tracked configuration `configs/t011_mlm_adaptation.toml` reproduces the
selected 771-step full-pool run, not this 50-step pilot. The pilot's complete
configuration snapshot is retained inside its `mlm_report.json` (`config`
field), and pilot run artifacts are archived under `runs/t011_mlm_pilot50/` in
the source project. Detailed discussion:
`docs/research/10_mlm_adaptation.md`.
