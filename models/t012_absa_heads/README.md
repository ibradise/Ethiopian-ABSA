---
license: mit
language:
  - am
  - om
tags:
  - aspect-based-sentiment-analysis
  - afriberta
  - custom-classification-heads
  - amharic
  - afaan-oromoo
  - ethiopian-e-commerce
  - mobile-banking
  - research-prototype
base_model: castorini/afriberta_large
library_name: pytorch
---

# Ethiopian ABSA Custom Aspect and Sentiment Heads (TASK 012)

Final selected ABSA checkpoint: a fully fine-tuned AfriBERTa
encoder with custom PyTorch aspect and per-aspect sentiment heads for Amharic,
Afaan Oromoo, and mixed-language customer reviews of Ethiopian mobile-banking
and e-commerce platforms.

This is the checkpoint evaluated on the frozen test split in TASK 015 and
loaded by the local Gradio demo. It predicts **aspect presence** and one
**sentiment polarity per detected aspect** from a single review; it does not
predict evidence spans.

## Model architecture

The model is a custom `AbsaModel` (`scripts/t012_absa_heads.py`), not a stock
`AutoModelForSequenceClassification`:

1. Encoder: `XLMRobertaModel` from `afriberta_mlm_adapted/` (10 layers, hidden
   size 768, 6 attention heads, vocab 70,298, extended tokenizer).
2. Mask-aware mean pooling over `last_hidden_state`.
3. Dropout (`0.1`).
4. Aspect head: `Linear(768, 10)` with sigmoid outputs.
5. Sentiment head: `Linear(768, 30)` reshaped to `10 × 3`, with softmax over
   the sentiment dimension for each aspect.

Parameters: **125,295,400** total = 125,264,640 encoder + 30,760 heads. All
weights are in `model.safetensors` as a full `AbsaModel` state dict.

### Label order

Aspect order (`aspect_list`, also `label_map.json`):
`ui` (0), `transaction_speed` (1), `reliability` (2), `customer_service` (3),
`security` (4), `payment_experience` (5), `app_performance` (6),
`delivery_experience` (7), `product_quality` (8), `other` (9).

Sentiment order (`sentiment_list`):
`positive` (0), `negative` (1), `neutral` (2).

## Training and selection

- Trained from `afriberta_mlm_adapted/` (source model SHA-256
  `91bb995f17b6ff79c35a883ce6ff8eba678b9445069185fc274b2127858ff771`) on
  **2,161 Play `train`** reviews; **463 Play `validation`** reviews used for
  selection/reporting; frozen test split not loaded for training or tuning.
- Full fine-tuning (`training_mode = full_finetune`), seed 42, CPU float32,
  `max_length = 128`.
- Ran 4 epochs (early stopped; patience 2), **1,084 actual steps** of 1,355
  planned; best epoch **2**, best global step **542**, best validation loss
  **1.464040**.
- Optimizer AdamW, weight decay 0.01, max grad norm 1.0, linear schedule with
  10% warmup (136 steps); encoder learning rate 2e-5, head learning rate 1e-3;
  batch 4 × gradient accumulation 2 = 8 examples/step.
- Losses: aspect `BCEWithLogitsLoss` with train-only `pos_weight` capped at 20;
  sentiment masked cross-entropy over present aspects with train-only class
  weights capped at 3.
- Runtime: training 2,462.38 s; total run 2,494.86 s (about 41 min 35 s) on CPU.
- Model-selection criterion: mean of aspect macro F1 and gold-aspect-conditioned
  sentiment macro F1 at threshold 0.5; best score **0.536288**.

Validation labels and all original 3,087 labels are `assistant_draft` /
`pending_review` (`absa_v1`), not native-speaker gold.

## Evaluation results

All values are decimals. "Gold-conditioned sentiment" means the gold aspect is
provided when scoring sentiment. Default thresholds are `0.5` for every aspect.

### Validation (463 draft-labeled Play validation reviews)

| View | Aspect micro/macro F1 | Gold sentiment acc/macro F1 | End-to-end pair micro/macro F1 |
|---|---:|---:|---:|
| Default (0.5) | 0.4253 / 0.3331 | 0.8346 / 0.7395 | 0.3680 / 0.2020 |
| Validation-tuned thresholds | 0.4812 / 0.4014 | 0.8346 / 0.7395 | 0.4266 / 0.2292 |

### Frozen test (TASK 015, unchanged checkpoint)

| View | Aspect micro/macro F1 | Gold sentiment acc/macro F1 | End-to-end pair micro/macro F1 |
|---|---:|---:|---:|
| Full test, draft labels (n = 463), default 0.5 | 0.4064 / 0.2898 | 0.8276 / 0.7432 | 0.3405 / 0.2035 |
| Full test, draft labels (n = 463), tuned thresholds | 0.4165 / 0.2726 | 0.8276 / 0.7432 | 0.3603 / 0.1772 |
| Student-audited subset (n = 54), default 0.5 | 0.3111 / 0.2740 | 0.7260 / 0.6547 | 0.2333 / 0.1870 |
| Student-audited subset (n = 54), tuned thresholds | 0.2963 / 0.2268 | 0.7260 / 0.6547 | 0.2667 / 0.1802 |

Interpretation notes:

- Tuned thresholds improve micro F1 on test but **lower aspect macro F1**;
  thresholds were selected on the validation set (optimistic for validation,
  not tuned on test).
- Aspect detection is the main bottleneck: at 0.5 the model over-predicts
  aspects; tuning raises precision but reduces recall.
- `neutral` sentiment, `product_quality`, and `delivery_experience` are weak
  because of low support and label ambiguity.
- The 463 test labels are AI drafts. The 54-row subset was reviewed by one
  student, is hard-case-enriched, excludes 6 unsure rows, and is not
  native-speaker gold.

### Aspect thresholds

`thresholds.json` stores default (`0.5` for all) and validation-tuned thresholds
in `aspect_list` order:

`ui=0.75`, `transaction_speed=0.50`, `reliability=0.65`,
`customer_service=0.45`, `security=0.70`, `payment_experience=0.95`,
`app_performance=0.70`, `delivery_experience=0.75`, `product_quality=0.50`,
`other=0.75`.

## Files and checksums

The table covers the checkpoint and report files; `README.md` itself is not
listed.

| File | Bytes | SHA-256 |
|---|---:|---|
| `absa_config.json` | 1,328 | `66b0153bb36f12d80120246c7cf61d48ed6c7539859dffbd0e119fd97bda341c` |
| `absa_report.json` | 474,567 | `702288398db3c0a2bd1bff0559e06f8cd42025e1ecabf6662a6dcdedff6fbc56` |
| `label_map.json` | 638 | `43f3e7ce72bcfc125fc4202a996a4ca8329a360062f2865d2d4cecf36742829b` |
| `model.safetensors` | 501,201,792 | `a3448dcd60700a47a76cb7808b521a02fa7603f003e08edef06ee2cc49ee058e` |
| `thresholds.json` | 1,301 | `a06556df13124ffa409105e7a6ae6b2a6ec3da61d29c5591ec7b5aa785a81ca9` |
| `tokenizer.json` | 5,032,426 | `d6e52d176e1ad679f8b4f8190371e51140ec2b308d46ed29f7345b3f33c2db1f` |
| `tokenizer_config.json` | 642 | `1eb5b28bc46af2a79bb4b7e6a70905a58079cc104c15f739f10d68029fdacfd5` |

Checkpoint files excluding the report total 506,238,127 bytes; including
`absa_report.json` the folder totals 506,712,694 bytes. Smoke check:
`max_abs_diff_vs_in_memory = 0.0`; output shapes `[3, 10]` and `[3, 10, 3]`;
TASK 012 validation passed **174/174 checks**.

## Usage

`t012_absa_heads/` does not contain `config.json`. To instantiate the custom
model, use the `AbsaModel` class from the source repository and the adapted
encoder config from `afriberta_mlm_adapted/`; then load this folder's full
state dict strictly. The snippet below assumes the project repository layout
with `scripts/` available.

```python
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, "scripts")
from t012_absa_heads import AbsaModel

checkpoint_dir = Path("models/t012_absa_heads")
encoder_dir = Path("models/afriberta_mlm_adapted")

tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
mlm = AutoModelForMaskedLM.from_pretrained(encoder_dir, local_files_only=True)
model = AbsaModel(
    encoder=mlm.roberta,
    num_aspects=10,
    num_sentiments=3,
    hidden_size=768,
    dropout=0.1,
)
del mlm
model.load_state_dict(load_file(str(checkpoint_dir / "model.safetensors")), strict=True)
model.eval()

labels = json.loads((checkpoint_dir / "label_map.json").read_text(encoding="utf-8"))
thresholds = json.loads((checkpoint_dir / "thresholds.json").read_text(encoding="utf-8"))
aspects = labels["aspect_list"]
sentiments = labels["sentiment_list"]
thresholds_list = thresholds["default_thresholds_list"]

text = "ቴሌብር አፑ ጥሩ ነው ግን ግብይት በጣም ይዘገያል"
batch = tokenizer([text], return_tensors="pt", truncation=True, max_length=128)

with torch.no_grad():
    outputs = model(**batch)
aspect_probs = torch.sigmoid(outputs["aspect_logits"])[0]
sentiment_probs = torch.softmax(outputs["sentiment_logits"], dim=-1)[0]

for idx, aspect in enumerate(aspects):
    if float(aspect_probs[idx]) >= thresholds_list[idx]:
        sentiment_idx = int(sentiment_probs[idx].argmax())
        print(
            aspect,
            sentiments[sentiment_idx],
            f"aspect_prob={float(aspect_probs[idx]):.3f}",
            f"sentiment_prob={float(sentiment_probs[idx, sentiment_idx]):.3f}",
        )
```

Use `thresholds["tuned_thresholds_list"]` instead of
`thresholds["default_thresholds_list"]` if you want the validation-tuned
thresholds; note the optimism caveat above.

If the project scripts are not present, copy the `AbsaModel` class from
`scripts/t012_absa_heads.py` (same constructor and forward pass) into your
application. The state dict contains `encoder.*`, `aspect_head.weight`,
`aspect_head.bias`, `sentiment_head.weight`, and `sentiment_head.bias`.

Do not use `AutoModelForMaskedLM.from_pretrained("models/t012_absa_heads")` for
inference: this folder has no `config.json` and is not a plain MLM checkpoint.

## Intended use and limitations

- Research/teaching prototype and local ABSA demo only; not for production
  banking, financial, or moderation decisions.
- Predicts 10 coarse aspects and 3 sentiment classes; no evidence spans, no
  clause-level attribution, no confidence calibration beyond raw sigmoid/softmax
  probabilities.
- No native-speaker gold labels; the 403 non-audited test labels remain AI
  drafts, and the 54 audited rows are one-student, hard-case-enriched labels
  (6 unsure rows excluded).
- Tuned thresholds were selected on validation; threshold optimism and sparse
  rare-aspect support limit reliability.
- CPU-only; max length 128 truncates long reviews; TASK 014 retraining was
  cancelled and no later model revision exists.

## Reproduction and evaluation commands

From the source project repository:

```bash
.venv/bin/python scripts/t012_absa_heads.py validate \
  --config configs/t012_absa_heads.toml
.venv/bin/python scripts/t015_final_eval.py validate \
  --config configs/t015_final_eval_demo.toml
.venv/bin/python scripts/t015_final_eval.py run --overwrite \
  --config configs/t015_final_eval_demo.toml
.venv/bin/python scripts/t015_gradio_app.py serve \
  --config configs/t015_final_eval_demo.toml
.venv/bin/python scripts/t015_gradio_app.py smoke \
  --config configs/t015_final_eval_demo.toml \
  --output runs/t015_final_eval/gradio_smoke.json
```

Full details: `docs/research/11_absa_heads.md`,
`docs/research/12_test_audit.md`, `docs/research/13_final_evaluation.md`,
`docs/research/14_gradio_demo.md`, and
`models/t012_absa_heads/absa_report.json`.
