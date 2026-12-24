---
license: mit
language:
  - am
  - om
tags:
  - aspect-based-sentiment-analysis
  - afriberta
  - amharic
  - afaan-oromoo
  - ethiopian-e-commerce
  - mobile-banking
  - research-prototype
base_model: castorini/afriberta_large
library_name: pytorch
---

# Ethiopian ABSA Model Collection

Aspect-Based Sentiment Analysis (ABSA) model collection for **Amharic** and
**Afaan Oromoo** customer reviews of Ethiopian mobile-banking applications
(Telebirr, Commercial Bank of Ethiopia/CBE) and e-commerce platforms. This is
the final project model collection (2026).

The selected inference path is `t012_absa_heads/`, which is built on the
selected MLM-adapted encoder in `afriberta_mlm_adapted/`. The collection also
includes the earlier embedding-resized checkpoint and the archived 50-step MLM
pilot so the full model-development lineage can be reproduced.

## Collection contents

| Folder | Role | Selected for final pipeline? | Model card |
|---|---|---|---|
| `afriberta_extended_resized/` | TASK 010: AfriBERTa embeddings and LM head resized from 70,006 to 70,298 tokens. | Upstream initialization stage; not an ABSA model. | [`README.md`](afriberta_extended_resized/README.md) |
| `afriberta_mlm_adapted_pilot50/` | TASK 011: archived 50-step, 400-example MLM development pilot. | No; superseded by the full-pool run. | [`README.md`](afriberta_mlm_adapted_pilot50/README.md) |
| `afriberta_mlm_adapted/` | TASK 011: selected MLM-adapted encoder; one epoch over 6,161 texts (771 optimizer steps). | Yes; encoder source for TASK 012. | [`README.md`](afriberta_mlm_adapted/README.md) |
| `t012_absa_heads/` | TASK 012: custom ABSA model with mean pooling, a 10-aspect head, and a 10 × 3 per-aspect sentiment head. | Yes; final inference and TASK 015 evaluation checkpoint. | [`README.md`](t012_absa_heads/README.md) |

## Model lineage

```text
castorini/afriberta_large (AfriBERTa)
        │  tokenizer extension + embedding resize (TASK 009/010)
        ▼
afriberta_extended_resized
        ├──► afriberta_mlm_adapted_pilot50  (TASK 011 pilot; archived, superseded)
        └──► afriberta_mlm_adapted          (TASK 011 selected encoder)
                    │  custom ABSA heads + full fine-tuning (TASK 012)
                    ▼
             t012_absa_heads              (final course prototype)
```

## ABSA task and label schema

The final model takes one review and predicts:

- **Aspect presence:** 10 sigmoid outputs, one per aspect.
- **Sentiment per aspect:** 10 × 3 softmax outputs, one 3-class distribution
  for every aspect.

Aspect logits follow this order (`label_map.json`: `aspect_list`):

`ui`, `transaction_speed`, `reliability`, `customer_service`, `security`,
`payment_experience`, `app_performance`, `delivery_experience`,
`product_quality`, `other`.

Sentiment logits follow this order (`label_map.json`: `sentiment_list`):

`positive`, `negative`, `neutral`.

The model outputs aspect labels and sentiment polarities only. It does **not**
predict evidence spans or extract review clauses.

## Headline results

All values below are decimals and use the default aspect threshold of `0.5`.
"Sentiment acc/macro F1" is gold-aspect-conditioned sentiment evaluation.

| Evaluation view | Aspect micro/macro F1 | Sentiment acc/macro F1 | End-to-end pair micro/macro F1 |
|---|---:|---:|---:|
| Play validation, draft labels (n = 463) | 0.4253 / 0.3331 | 0.8346 / 0.7395 | 0.3680 / 0.2020 |
| Frozen test, draft labels (n = 463) | 0.4064 / 0.2898 | 0.8276 / 0.7432 | 0.3405 / 0.2035 |
| Frozen test, student-audited subset (n = 54) | 0.3111 / 0.2740 | 0.7260 / 0.6547 | 0.2333 / 0.1870 |

Tuned aspect thresholds are stored in `t012_absa_heads/thresholds.json`. They
were selected on the validation split; tuned test aspect macro F1 is lower than
default-0.5 test aspect macro F1, so tuned scores are not an unbiased held-out
improvement. See the ABSA model card for both default and tuned metrics.

## Evaluation caveats

- The original 3,087 ABSA labels are `assistant_draft` / `pending_review`
  annotations, not native-speaker gold labels.
- The 54-row audited subset was reviewed by one student, is hard-case-enriched,
  and excludes 6 unsure rows. It is not native-speaker ground truth.
- Aspect detection is the main bottleneck; rare aspects
  (`product_quality`, `delivery_experience`) and `neutral` sentiment are weak.
- Inference is CPU-only and truncates reviews at 128 tokens, so long reviews
  may lose tail content.
- No post-TASK-012 retraining was performed. TASK 014 (AI second-pass label
  review) was cancelled and produced no artifacts.

These artifacts are an academic research prototype, not a production
banking, financial, or moderation system.

## Intended use and out-of-scope use

**Intended for:**

- Research and teaching demonstrations of ABSA for Amharic/Afaan Oromoo.
- Reproducing the data-to-model pipeline and frozen-test evaluation.
- Local exploratory analysis through the project's Gradio demo.

**Not intended for:**

- Automated decisions about customers, payments, credit, or service quality.
- High-stakes, safety-critical, or production monitoring without native-speaker
  validation and calibration.
- Extracting exact evidence spans or attributing sentiment to specific clauses.
- Claiming general-domain Amharic/Oromo performance beyond this e-commerce and
  mobile-banking review setting.

## Environment and inputs

- Base model: `castorini/afriberta_large`, revision
  `231d92411ab8a99add67eda412ee948c74a4b179`, MIT license.
- Architecture: 10-layer XLM-RoBERTa encoder, hidden size 768, 6 attention
  heads, extended vocabulary size 70,298.
- Verified runtime: Python 3.12.3, `torch==2.16.0+cpu`,
  `transformers==5.27.1`, `tokenizers==0.23.3`, `safetensors==0.8.0`,
  `accelerate==1.16.0`; CPU, float32.
- Tokenizer: extended AfriBERTa tokenizer with 150 domain lexemes, 292 new
  token IDs, and 8 reused base token IDs. The extension was selected before the
  train/validation/test split, which is a mild transductive limitation.

## Repository layout and download

This collection is arranged to be published as a single Hugging Face model
repository (for example `<hf-user>/ethiopian-absa-models`) that preserves the
subfolders:

```text
models/
├── README.md
├── afriberta_extended_resized/
├── afriberta_mlm_adapted/
├── afriberta_mlm_adapted_pilot50/
└── t012_absa_heads/
```

Large weight files are stored in each folder; all cards and reports are
co-located with their checkpoints. After publication, download the collection
with the Hugging Face CLI:

```bash
hf download <hf-user>/ethiopian-absa-models \
  --repo-type model \
  --local-dir models
```

The weights are also reproducible from the source project scripts
(`scripts/t010_resize_embeddings.py`, `scripts/t011_mlm_adapt.py`,
`scripts/t012_absa_heads.py`). Model cards list the exact files and SHA-256
checksums.

## Model cards and detailed reports

- [`afriberta_extended_resized/README.md`](afriberta_extended_resized/README.md)
- [`afriberta_mlm_adapted/README.md`](afriberta_mlm_adapted/README.md)
- [`afriberta_mlm_adapted_pilot50/README.md`](afriberta_mlm_adapted_pilot50/README.md)
- [`t012_absa_heads/README.md`](t012_absa_heads/README.md)

In the source project repository, full reports are in `docs/research/`:
`09_embedding_resize.md`, `10_mlm_adaptation.md`, `11_absa_heads.md`,
`12_test_audit.md`, `13_final_evaluation.md`, and `14_gradio_demo.md`. The
end-to-end report is `docs/final_report.md`.

## License and attribution

The base model and tokenizer are from MIT-licensed
`castorini/afriberta_large`. The derivative weights in this collection retain
that upstream attribution. Review text, annotation labels, and external
benchmark data are **not** redistributed in these model folders; they remain
subject to their original source terms documented in the project report.

For reuse, cite the upstream AfriBERTa model card and describe these weights as
the Ethiopian ABSA project prototype.
