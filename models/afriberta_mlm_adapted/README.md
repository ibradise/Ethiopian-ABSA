---
license: mit
language:
  - am
  - om
tags:
  - afriberta
  - masked-language-modeling
  - mlm-adaptation
  - amharic
  - afaan-oromoo
  - research-prototype
base_model: castorini/afriberta_large
library_name: transformers
---

# AfriBERTa MLM-Adapted Encoder (TASK 011, full-pool one-epoch run)

Selected masked-language-modeling (MLM) checkpoint for the Ethiopian ABSA
project. It continues MLM adaptation from
`afriberta_extended_resized/` for one full pass over the 6,161-text training
pool and is the encoder source for the final `t012_absa_heads/` ABSA model.

This folder contains an `XLMRobertaForMaskedLM` checkpoint only; it has no ABSA
aspect or sentiment heads.

## Provenance and contract

- Base model: `castorini/afriberta_large`, revision
  `231d92411ab8a99add67eda412ee948c74a4b179`, MIT license.
- Initial checkpoint: `afriberta_extended_resized/` (TASK 010), model SHA-256
  `b896f50143c746e2c6bab3e35f26989ec9a09c1a958f26ecddc1f5d877d011c1`.
- Model class: `XLMRobertaForMaskedLM`; 125,927,066 parameters; 10 layers,
  hidden size 768, 6 attention heads, vocab size 70,298, float32, CPU.
- Tokenizer: extended AfriBERTa tokenizer (70,298 tokens; 292 new IDs, 8 reused
  IDs, 150 domain lexemes).
- The selected full-pool run supersedes the archived 50-step pilot in
  `afriberta_mlm_adapted_pilot50/`.

## Training data and masking

- Training pool: **6,161 texts** = 2,161 Play `train` reviews + 4,000
  deterministic external texts (2,000 `am`, 2,000 `om`, seed 42). The external
  sample is drawn without overlap with Play splits from `EthioNLP/EthioHate`
  (2,676 selected), `Tadesse/EthioEmo` (798), and
  `afrisenti-semeval/afrisent-semeval-2023` (526).
- Validation: 463 Play `validation` reviews only.
- Frozen test split: **not used** for training or validation; test-only text
  hashes were used for leakage-guard checks.
- Masking: `mlm_probability = 0.15`, `max_length = 128`, evaluated with fixed
  validation masks generated from seeds **42, 43, 44** (same masks for baseline
  and adapted checkpoints; 2,786 masked tokens combined).
- Tokenization: 27 training and 4 validation texts were truncated at 128
  tokens; 149,252 non-padding training tokens were processed over the epoch.

## Training configuration

- One full epoch, **771 optimizer steps**, 6,161 examples processed.
- Batch: 4 per device × gradient accumulation 2 = 8 examples/optimizer step.
- Learning rate: 5e-5, linear schedule, 10% warmup (77 steps), weight decay
  0.0, AdamW, max grad norm 1.0, seed 42, `max_length = 128`.
- CPU training runtime: 2,978.18 s (49 min 38 s).
- Eval/save every 257 steps; best step **771** selected by mean fixed-mask
  validation loss across seeds 42/43/44.
- TensorBoard events and run artifacts are under `runs/t011_mlm/` in the
  source project (local, gitignored).

## Validation results

Mean loss/perplexity across fixed validation masks (seeds 42, 43, 44):

| Checkpoint | Mean loss | Mean perplexity | Eval steps available |
|---|---:|---:|---|
| Baseline (`afriberta_extended_resized`) | 5.321945 | 204.78 | initial |
| Adapted step 257 | 4.741997 | 114.66 | 257 |
| Adapted step 514 | 4.572184 | 96.76 | 514 |
| **Adapted step 771 (selected)** | **4.496408** | **89.69** | **771** |

Improvement at selected step 771: loss `-0.825538` (`-15.512%`), perplexity
`204.78 -> 89.69`; validation loss improved on all three masking seeds.

## Files and checksums

The table covers the checkpoint and report files; `README.md` itself is not
listed.

| File | Bytes | SHA-256 |
|---|---:|---|
| `config.json` | 782 | `437f9e2703d4fec5f1cd507aa5c116a2de531392ef7c59faec0d31e3a4e67afe` |
| `model.safetensors` | 503,728,584 | `91bb995f17b6ff79c35a883ce6ff8eba678b9445069185fc274b2127858ff771` |
| `tokenizer.json` | 5,032,426 | `d6e52d176e1ad679f8b4f8190371e51140ec2b308d46ed29f7345b3f33c2db1f` |
| `tokenizer_config.json` | 642 | `1eb5b28bc46af2a79bb4b7e6a70905a58079cc104c15f739f10d68029fdacfd5` |
| `mlm_report.json` | 94,407 | `710b1d00f2c234774c2ad5551b7ba1a12c7ce3b1e7b4c76a99280a7771a146df` |

Checkpoint files excluding the report total 508,762,434 bytes; including
`mlm_report.json` the folder totals 508,856,841 bytes.

## Usage

```python
from transformers import AutoModelForMaskedLM, AutoTokenizer

model_dir = "models/afriberta_mlm_adapted"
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

For aspect/sentiment prediction, load the final heads from `t012_absa_heads/`.
For downstream training, use this folder as the encoder/MLM checkpoint; retain
the same tokenizer and vocabulary size (70,298).

## Limitations

- Single-pass, single-epoch CPU experiment; no multi-epoch training,
  hyperparameter search, or multiple training seeds.
- Validation uses 463 Play reviews and three deterministic masking seeds; it is
  not held-out test performance and does not include ABSA metrics.
- The external sample is auxiliary social/benchmark text, not ABSA-labeled and
  not domain-matched to app reviews.
- Frozen test split was excluded; no ABSA heads, confusion matrix, or demo
  outputs are included in this checkpoint.
- `max_length = 128` truncates long reviews and external texts.
- The tokenizer extension was selected before the split.
- MLM validation loss is not a measure of downstream ABSA accuracy.

## Reproduction

```bash
.venv/bin/python scripts/t011_mlm_adapt.py run \
  --config configs/t011_mlm_adaptation.toml
.venv/bin/python scripts/t011_mlm_adapt.py validate \
  --config configs/t011_mlm_adaptation.toml
.venv/bin/tensorboard --logdir runs/t011_mlm/tensorboard
```

Full details: `docs/research/10_mlm_adaptation.md` and
`models/afriberta_mlm_adapted/mlm_report.json`.
