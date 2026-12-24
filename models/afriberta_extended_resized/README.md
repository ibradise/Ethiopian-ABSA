---
license: mit
language:
  - am
  - om
tags:
  - afriberta
  - tokenizer-extension
  - embedding-resize
  - amharic
  - afaan-oromoo
  - research-prototype
base_model: castorini/afriberta_large
library_name: transformers
---

# AfriBERTa Extended and Embedding-Resized Checkpoint (TASK 010)

Deterministic initialization checkpoint for AfriBERTa with embeddings resized
from **70,006** to **70,298** tokens so the model matches the TASK 009 extended
tokenizer. The checkpoint is an upstream stage for TASK 011 MLM adaptation; it
has **not** been adapted with MLM or trained for ABSA.

## Role in the pipeline

`castorini/afriberta_large` -> **this checkpoint** -> `afriberta_mlm_adapted`
-> `t012_absa_heads`.

The checkpoint preserves all original AfriBERTa parameters and adds rows for
the 292 new vocabulary entries. Downstream TASK 011 loads this folder as
`XLMRobertaForMaskedLM` and starts MLM adaptation from it.

## What changed

- Base: `castorini/afriberta_large`, revision
  `231d92411ab8a99add67eda412ee948c74a4b179`, MIT license.
- Architecture: `XLMRobertaForMaskedLM` (10 layers, hidden size 768, 6
  attention heads, `tie_word_embeddings: true`), float32.
- Tokenizer: `XLMRobertaTokenizer`, extended length **70,298** from base
  **70,006**: **292 new IDs**, **8 reused base IDs**, **150 domain lexemes**
  selected in TASK 009 (107 Amharic, 13 mixed, 30 Afaan Oromoo). Play-target
  token count changed from 47,352 to 44,917 (-5.1423%).
- Input embeddings resized from `70,006 × 768` to `70,298 × 768`.
- Output LM head resized from `70,006 × 768` to `70,298 × 768`; tied weights
  preserved.
- Old input rows, old output rows, and old output-bias entries are unchanged.
- New input rows are initialized to the **mean** of existing input rows
  (new-row mean norm 0.6229578; non-zero and finite).
- New output-bias entries are set to **zero**.
- Validation: **22/22 checks passed** (token ID stability, row preservation,
  resize shapes, mean initialization, bias zeroing, tied weights, reload,
  tokenizer metadata, smoke logits).
- Smoke test: finite CPU logits of shape `[3, 11, 70,298]`; reloaded weights
  and outputs match in-memory results with `max_abs_diff = 0.0`.

The new embedding rows are deterministic initializations, not learned
representations; MLM adaptation is performed in TASK 011.

## Files and checksums

The table covers the checkpoint and report files; `README.md` itself is not
listed.

| File | Bytes | SHA-256 |
|---|---:|---|
| `config.json` | 781 | `e0a9f25a6472e7109cb1f1a95dd08dca9ce8ffc642a24ca8f06b450fbc06b7b6` |
| `model.safetensors` | 503,728,584 | `b896f50143c746e2c6bab3e35f26989ec9a09c1a958f26ecddc1f5d877d011c1` |
| `tokenizer.json` | 5,032,580 | `3bca2ae75fb1b3aec88119b25332ba0287f76c7363e7cf00277040748ca8f7e5` |
| `tokenizer_config.json` | 453 | `7fccc75ae04fb60d9bb5c2764db3288fae03da10f85946700990deaba6e0c227` |
| `resize_report.json` | 5,437 | `50d941e811df0b631c0b43f2cad4028f7b8dbaf761c122d40eb8cc2bcfdc006f` |

Checkpoint files excluding the report total 508,762,398 bytes; including
`resize_report.json` the folder totals 508,767,835 bytes.

## Usage

```python
from transformers import AutoModelForMaskedLM, AutoTokenizer

model_dir = "models/afriberta_extended_resized"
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

For ABSA, use `t012_absa_heads/`; for the selected adapted encoder, use
`afriberta_mlm_adapted/`.

## Limitations

- This is an initialization checkpoint, not a trained MLM or ABSA model.
- The 292 new embedding rows are mean-initialized and have not learned
  token-specific representations until TASK 011.
- The tokenizer vocabulary was selected using the full target review pool
  before the task split; this is a mild transductive limitation.
- Training/adaptation uses `max_length = 128`, so long reviews lose tail text.
- No evidence spans or ready-to-use ABSA outputs are produced by this folder.

## Reproduction

From the source project repository:

```bash
.venv/bin/python scripts/t010_resize_embeddings.py resize
.venv/bin/python scripts/t010_resize_embeddings.py validate
```

Full details: `docs/research/09_embedding_resize.md` and
`models/afriberta_extended_resized/resize_report.json`. Dataset/tokenizer
details: `docs/research/07_tokenizer.md`.
