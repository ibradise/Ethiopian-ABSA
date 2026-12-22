# Stage 4–5 — Custom ABSA Aspect and Per-Aspect Sentiment Heads (TASK 012, Step 8)

**Date:** 2026-12-25
**Status:** Completed — awaiting user review
**Depends on:** TASK 011 MLM-adapted checkpoint; TASK 010A frozen split; TASK 008 draft ABSA labels
**Route:** Custom PyTorch full fine-tuning of the adapted AfriBERTa encoder with
separate aspect and per-aspect sentiment heads, trained on Play `train` and
selected/reported only on Play `validation`. No frozen test evaluation and no
deployment.

## Summary

- Loaded the TASK 011 `XLMRobertaModel` encoder from
  `models/afriberta_mlm_adapted/` (vocab **70,298**) and added custom ABSA heads:
  attention-mask mean pooling + dropout, a 10-output sigmoid aspect head, and a
  10 × 3 per-aspect sentiment head.
- Trained on exactly **2,161 Play `train`** reviews and used exactly **463 Play
  `validation`** reviews for selection and reporting. **Zero** frozen `test`
  rows were loaded for modeling, tuning, or evaluation.
- Full fine-tuning ran for **4 epochs** before early stopping (patience 2), with
  **542** best global step at epoch 2. Total runtime was **2,494.86 s**
  (41 min 35 s), including **2,462.38 s** training.
- Best-epoch validation metrics (default aspect threshold `0.5`, **draft
  labels only**):
  - aspect macro F1 **0.3331**, micro F1 **0.4253**;
  - gold-aspect-conditioned sentiment macro F1 **0.7395**, accuracy/micro F1
    **0.8346**;
  - end-to-end aspect–sentiment pair macro F1 **0.2020**, micro F1 **0.3680**.
- Validation-tuned aspect thresholds improved aspect macro F1 to **0.4014**
  (micro F1 **0.4812**) and end-to-end pair macro F1 to **0.2292** (micro F1
  **0.4266**). These tuned numbers are optimistic because thresholds were tuned
  on the same validation set.
- Aspect detection is the main bottleneck: default threshold over-predicts
  aspects (precision **0.3085**, recall **0.6846**); tuning raises precision to
  **0.4325** but lowers recall to **0.5423**.
- Gold-conditioned sentiment is much stronger than end-to-end performance, and
  `neutral` is the weakest sentiment class (F1 **0.4878**). Per-language
  validation results are reported separately for `am`, `om`, and `mixed`.
- Saved the selected local checkpoint, thresholds, label map, tokenizer, and
  report; reload/smoke checks produced finite outputs with shapes `[3, 10]` and
  `[3, 10, 3]` and `max_abs_diff = 0.0`. `validate` passed **174/174 checks**;
  TensorBoard contains training/evaluation scalars.
- All labels are `assistant_draft` / `pending_review` (`annotation_version =
  absa_v1`). These are **draft-label validation results**, not native-speaker
  gold ABSA performance.

## Scope Boundaries

TASK 012 produces a validation-evaluated ABSA prototype. It does **not**:

- load or evaluate the frozen `test` split;
- claim native-speaker or final test ABSA quality;
- tune on test data;
- implement Gradio/Streamlit/FastAPI deployment;
- replace custom heads with a stock sequence-classification wrapper;
- modify `data/raw/`, `data/processed/`, `data/annotation/`,
  `data/splits/`, `tokenizer/`, or source models.

No new dependencies were installed; the TASK 011 environment was reused.

## Environment

| Component | Version / value |
|---|---|
| Python | 3.12.3 |
| PyTorch | `torch==2.16.0+cpu` |
| Transformers | `transformers==5.27.1` |
| Tokenizers | `tokenizers==0.23.3` |
| Accelerate | `accelerate==1.16.0` |
| TensorBoard | `tensorboard==2.22.0` |
| Safetensors | `safetensors==0.8.0` |
| Device / dtype | CPU / `float32` |
| Threads | 6 intra-op; 12 inter-op |

## Data Contract and Leakage Guards

Input text is the normalized Play review text from
`data/annotation/annotation_pool.jsonl`, joined by `review_id` to the draft
labels in `data/annotation/absa_annotations.jsonl` and the split manifest in
`data/splits/absa_splits.jsonl` (`split_v1`).

| Split | Reviews | With aspects | Aspect rows | Use |
|---|---:|---:|---:|---|
| `train` | 2,161 | 990 | 1,202 | Training only |
| `validation` | 463 | 213 | 260 | Selection, threshold tuning, reporting |
| `test` | 463 | 213 | 261 | **Not loaded/used** |

- Label order follows TASK.md exactly:
  - aspects: `ui`, `transaction_speed`, `reliability`, `customer_service`,
    `security`, `payment_experience`, `app_performance`, `delivery_experience`,
    `product_quality`, `other`;
  - sentiments: `positive`, `negative`, `neutral`.
- Aspect target is a 10-element binary multi-label vector; a no-aspect review
  has an all-zero target. Sentiment target is a 3-class label per present
  aspect; gold-absent aspects are masked out of sentiment loss.
- All used annotation rows are `annotator=assistant_draft`,
  `review_status=pending_review`, `annotation_version=absa_v1`.
- Leakage guards all passed: zero test rows loaded into train or validation
  (`test_pool_rows_skipped = 463`, `test_annotation_rows_skipped = 463`,
  `test_rows_used_for_training = 0`, `test_rows_used_for_validation = 0`),
  zero train/validation ID overlap, and zero train/validation exact normalized
  text overlap. `use_test_data = false`.
- Train/validation language distribution: train `am` 1,542 / `om` 364 / `mixed`
  255; validation `am` 330 / `om` 78 / `mixed` 55.
- Train aspect support: `app_performance` 338, `ui` 238, `reliability` 201,
  `other` 139, `payment_experience` 105, `security` 80, `transaction_speed` 45,
  `customer_service` 39, `delivery_experience` 12, `product_quality` 5.
- Validation aspect support: `app_performance` 73, `ui` 51, `reliability` 43,
  `other` 30, `payment_experience` 23, `security` 17, `transaction_speed` 10,
  `customer_service` 9, `delivery_experience` 3, `product_quality` 1.
- Train sentiment support: negative 661, positive 435, neutral 106. Validation:
  negative 139, positive 98, neutral 23.
- Explicit sparse/zero-support draft-label cells:
  - train zero: `customer_service:neutral`, `delivery_experience:neutral`;
  - validation zero: `reliability:neutral`, `delivery_experience:neutral`,
    `product_quality:negative`, `product_quality:neutral`;
  - sparse train aspects (≤12 rows): `delivery_experience`, `product_quality`;
  - sparse validation aspects (≤12 rows): `transaction_speed`,
    `customer_service`, `delivery_experience`, `product_quality`.
- Tokenization used the extended TASK 011 tokenizer with `max_length=128`:
  train mean 16.39 tokens, max untruncated 196, **12 truncated**; validation
  mean 15.30 tokens, max untruncated 144, **4 truncated**.

## Model Architecture

- Source encoder: adapted TASK 011 checkpoint at
  `models/afriberta_mlm_adapted/`, loaded strictly from local files.
  - `model.safetensors` SHA-256:
    `91bb995f17b6ff79c35a883ce6ff8eba678b9445069185fc274b2127858ff771`
  - `tokenizer.json` SHA-256:
    `d6e52d176e1ad679f8b4f8190371e51140ec2b308d46ed29f7345b3f33c2db1f`
  - `mlm_report.json` SHA-256:
    `710b1d00f2c234774c2ad5551b7ba1a12c7ce3b1e7b4c76a99280a7771a146df`
- Custom `AbsaModel` (PyTorch):
  - encoder: `XLMRobertaModel` extracted from the adapted masked-LM
    checkpoint, vocab **70,298**, hidden size **768**, 10 layers;
  - pooling: attention-mask mean over non-padding token states, dropout `0.1`;
  - aspect head: `Linear(768 → 10)`, sigmoid outputs;
  - sentiment head: `Linear(768 → 30)` reshaped to `[10, 3]`;
  - parameters: encoder **125,264,640**, heads **30,760**, total
    **125,295,400**.
- Training mode: full fine-tuning (`training_mode = full_finetune`), no frozen
  encoder baseline in this task.

## Training Configuration and Actual Run

| Setting | Value |
|---|---|
| Max epochs | 5 |
| Actual epochs completed | 4 (early stopped) |
| Best epoch / global step | 2 / 542 |
| Per-device train batch | 4 |
| Gradient accumulation | 2 (effective batch 8) |
| Max sequence length | 128 |
| Eval batch size | 16 |
| Encoder LR | `2e-5` |
| Head LR | `1e-3` |
| Weight decay | `0.01` |
| LR schedule | linear, warmup ratio 0.1 |
| Max gradient norm | 1.0 |
| Seed | 42 |
| Aspect loss | `BCEWithLogitsLoss` with train-only capped `pos_weight` (cap 20) |
| Sentiment loss | masked cross-entropy on gold-present aspects, train-only capped class weights (cap 3) |
| Selection metric | mean(aspect macro F1, gold-conditioned sentiment macro F1) at threshold 0.5 |
| Early stopping | patience 2, min delta `1e-4` |
| Training runtime | 2,462.38 s (41 min 2 s) |
| Total run runtime | 2,494.86 s (41 min 35 s) |

- Aspect raw positive weights were large for rare classes
  (`product_quality` 431.2, `delivery_experience` 179.1,
  `customer_service` 54.4, `transaction_speed` 47.0, `security` 26.0) and were
  capped at 20.0.
- Sentiment class weights were train-only: negative 0.6062, positive 0.9211,
  neutral capped at 3.0 (raw 3.7799).
- The best checkpoint was selected by validation only. Training loss fell
  steadily across epochs while validation loss rose after epoch 2, indicating
  overfitting.

### Epoch History

| Epoch | Step | Train loss | Val loss | Aspect macro F1 | Gold-sent macro F1 | Selection | Best? |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 271 | 1.5339 | 1.6012 | 0.2029 | 0.6448 | 0.4238 | Yes |
| 2 | 542 | 0.9315 | 1.4640 | 0.3331 | 0.7395 | 0.5363 | **Yes (selected)** |
| 3 | 813 | 0.5539 | 1.4798 | 0.3112 | 0.7453 | 0.5283 | No |
| 4 | 1084 | 0.3281 | 1.7094 | 0.3307 | 0.7400 | 0.5353 | No (early stop) |

Reload consistency for the selected checkpoint matched in-memory validation
metrics and loss exactly (`diff = 0.0`).

## Validation Results (Draft Labels)

### Aspect Presence

Default threshold `0.5` versus thresholds tuned on validation:

| Metric | Default `0.5` | Tuned thresholds |
|---|---:|---:|
| Micro precision / recall / F1 | 0.3085 / 0.6846 / 0.4253 | 0.4325 / 0.5423 / 0.4812 |
| Macro precision / recall / F1 | 0.2674 / 0.5099 / 0.3331 | 0.4134 / 0.4293 / 0.4014 |
| Exact presence match rate | 0.4968 (230/463) | 0.5918 (274/463) |
| Predicted no-aspect fraction | 0.5313 (246/463) | 0.6544 (303/463) |
| TP / FP / FN / TN | 178 / 399 / 82 / 3971 | 141 / 185 / 119 / 4185 |

Gold no-aspect fraction is 0.5400 (250/463). The default threshold has high
aspect recall but poor precision (many false-positive aspects); tuning reduces
false positives but also misses more true aspects. Macro averages use aspects
with validation support > 0; all 10 aspects have support.

Per-aspect presence results:

| Aspect | Support | Default P / R / F1 | Tuned P / R / F1 |
|---|---:|---|---|
| `app_performance` | 73 | 0.3476 / 0.7808 / 0.4810 | 0.4259 / 0.6301 / 0.5083 |
| `customer_service` | 9 | 0.5714 / 0.4444 / 0.5000 | 0.6667 / 0.6667 / 0.6667 |
| `delivery_experience` | 3 | 0.0667 / 0.3333 / 0.1111 | 0.2000 / 0.3333 / 0.2500 |
| `other` | 30 | 0.2143 / 0.6000 / 0.3158 | 0.3333 / 0.4333 / 0.3768 |
| `payment_experience` | 23 | 0.2769 / 0.7826 / 0.4091 | 0.8000 / 0.3478 / 0.4848 |
| `product_quality` | 1 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 |
| `reliability` | 43 | 0.3298 / 0.7209 / 0.4526 | 0.3846 / 0.5814 / 0.4630 |
| `security` | 17 | 0.2857 / 0.3529 / 0.3158 | 0.6000 / 0.3529 / 0.4444 |
| `transaction_speed` | 10 | 0.2308 / 0.3000 / 0.2609 | 0.2308 / 0.3000 / 0.2609 |
| `ui` | 51 | 0.3509 / 0.7843 / 0.4848 | 0.4925 / 0.6471 / 0.5593 |

### Gold-Aspect-Conditioned Sentiment

Given oracle gold aspects, sentiment accuracy/micro F1 is **0.8346** and macro
F1 is **0.7395** over 260 gold aspect rows. Confusion matrix (rows = gold, columns
= predicted; order `positive`, `negative`, `neutral`):

| Gold \ Predicted | positive | negative | neutral |
|---|---:|---:|---:|
| positive | 84 | 13 | 1 |
| negative | 9 | 123 | 7 |
| neutral | 2 | 11 | 10 |

| Sentiment | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| positive | 98 | 0.8842 | 0.8571 | 0.8705 |
| negative | 139 | 0.8367 | 0.8849 | 0.8601 |
| neutral | 23 | 0.5556 | 0.4348 | 0.4878 |

`neutral` is much weaker than positive/negative (F1 0.4878). Per-aspect
gold-sentiment accuracy is: `ui` 0.9216, `reliability` 0.9070,
`app_performance` 0.8630, `security` 0.8235, `payment_experience` 0.7826,
`transaction_speed` 0.7000, `customer_service` 0.6667, `other` 0.6667,
`delivery_experience` 1.0 (support 3), `product_quality` 0.0 (support 1).

### End-to-End (Predicted Aspects)

Here sentiment is evaluated on predicted aspects, so aspect false positives and
false negatives also affect pair-level scores:

| Metric | Default `0.5` | Tuned thresholds |
|---|---:|---:|
| Pair-set exact match rate | 0.4924 (228/463) | 0.5875 (272/463) |
| Pair micro precision / recall / F1 | 0.2669 / 0.5923 / 0.3680 | 0.3834 / 0.4808 / 0.4266 |
| Pair macro F1 (labels with gold support) | 0.2020 | 0.2292 |
| Pair macro F1 (all 30 labels) | 0.1751 | 0.1987 |
| TP / FP / FN | 154 / 423 / 106 | 125 / 201 / 135 |

### Per-Language Validation Breakdown

Gold-aspect-conditioned sentiment is unaffected by aspect thresholds.

| Language | Reviews / aspect rows | Aspect micro F1 (default / tuned) | Aspect macro F1 (default / tuned) | Gold-sent accuracy / macro F1 | End-to-end micro F1 (default / tuned) | End-to-end macro F1 (default / tuned) |
|---|---:|---|---|---|---|---|
| `am` | 330 / 181 | 0.4199 / 0.4755 | 0.3447 / 0.4144 | 0.8508 / 0.7610 | 0.3772 / 0.4363 | 0.2265 / 0.2566 |
| `mixed` | 55 / 49 | 0.4852 / 0.5487 | 0.4505 / 0.4730 | 0.7755 / 0.6797 | 0.3787 / 0.4602 | 0.2462 / 0.2640 |
| `om` | 78 / 30 | 0.3585 / 0.4000 | 0.3537 / 0.3328 | 0.8333 / 0.5648 | 0.3019 / 0.3077 | 0.2850 / 0.1929 |

`om` and `mixed` have small validation support (30 and 49 aspect rows), so
their macro estimates are unstable; `om` gold-sentiment macro F1 (0.5648) is
lower than `am` (0.7610).

### Baselines

- **All-no-aspect:** aspect micro/macro F1 = 0.0, end-to-end pair micro/macro
  F1 = 0.0.
- **Majority sentiment (`negative`, oracle gold aspects):** gold-aspect
  sentiment accuracy / pair micro F1 = 0.5346, pair macro F1 = 0.2275. This
  baseline is given oracle aspects, so its pair macro F1 is higher than the
  model's end-to-end pair macro F1 (0.2020 default / 0.2292 tuned) even though
  the model's gold-conditioned sentiment accuracy (0.8346) and macro F1
  (0.7395) are much stronger. The comparison highlights that aspect detection,
  not sentiment polarity alone, limits end-to-end quality.

## Aspect Thresholds

Validation-tuned per-aspect probability thresholds:

| Aspect | Default | Tuned |
|---|---:|---:|
| `app_performance` | 0.50 | 0.70 |
| `customer_service` | 0.50 | 0.45 |
| `delivery_experience` | 0.50 | 0.75 |
| `other` | 0.50 | 0.75 |
| `payment_experience` | 0.50 | 0.95 |
| `product_quality` | 0.50 | 0.50 |
| `reliability` | 0.50 | 0.65 |
| `security` | 0.50 | 0.70 |
| `transaction_speed` | 0.50 | 0.50 |
| `ui` | 0.50 | 0.75 |

Threshold tuning used the same validation set as reporting, so tuned metrics
are optimistic and should not be read as unbiased estimates of test quality.

## TensorBoard and Run Artifacts

- TensorBoard directory: `runs/t012_absa/tensorboard/` (local, gitignored).
- Event file: `events.out.tfevents.1798154918.DESKTOP-G8M125H.1061045.0`
  (SHA-256 `5d9e294f38c7919b28f6b51528ec389d9254f915e0a9f7777b09802fd1bf1b23`).
- Verified required tags present: training loss/loss components and learning
  rates (109 logged step points each), plus 4 evaluation points for loss,
  aspect/sentiment F1, and selection score.
- Local artifacts under `runs/t012_absa/`:
  - `data_manifest.json`, `train_log_history.json`, `epoch_metrics.json`,
    `validation_metrics.json`, `validation_predictions.jsonl`,
    `validation_errors.jsonl`, `baselines.json`, `best_model.safetensors`, and
    `absa_report.json`.
- Main report: `models/t012_absa_heads/absa_report.json` (SHA-256
  `702288398db3c0a2bd1bff0559e06f8cd42025e1ecabf6662a6dcdedff6fbc56`), with a
  matching copy under `runs/t012_absa/`.

## Saved Checkpoint

Selected output: `models/t012_absa_heads/` (local, gitignored).

| File | Bytes | SHA-256 |
|---|---:|---|
| `absa_config.json` | 1,328 | `66b0153bb36f12d80120246c7cf61d48ed6c7539859dffbd0e119fd97bda341c` |
| `label_map.json` | 638 | `43f3e7ce72bcfc125fc4202a996a4ca8329a360062f2865d2d4cecf36742829b` |
| `model.safetensors` | 501,201,792 | `a3448dcd60700a47a76cb7808b521a02fa7603f003e08edef06ee2cc49ee058e` |
| `thresholds.json` | 1,301 | `a06556df13124ffa409105e7a6ae6b2a6ec3da61d29c5591ec7b5aa785a81ca9` |
| `tokenizer.json` | 5,032,426 | `d6e52d176e1ad679f8b4f8190371e51140ec2b308d46ed29f7345b3f33c2db1f` |
| `tokenizer_config.json` | 642 | `1eb5b28bc46af2a79bb4b7e6a70905a58079cc104c15f739f10d68029fdacfd5` |
| **Checkpoint files total** | **506,238,127** | |

Smoke test on three texts (two Amharic, one Afan Oromoo): finite logits with
aspect shape `[3, 10]` and sentiment shape `[3, 10, 3]`; reloaded weights/logits
matched the in-memory model with `max_abs_diff = 0.0`.

## Qualitative Error Analysis

The error file records 320 tuned-threshold error rows across validation:
`false_negative_aspect` 119, `false_positive_aspect` 185, and
`sentiment_error` 16 (polarity errors where the aspect was detected). By
language the rows are `am` 222, `mixed` 56, `om` 42. The gold-conditioned
confusion matrix has 43 sentiment errors total; the other 27 occur when the
aspect was missed and is recorded under false-negative aspect errors. Report
examples are capped at 8 per error type for 24 examples total.

Representative failures:

- **False-negative aspect, Amharic (threshold sensitivity):** review
  `034d35b9-89cb-4838-bad1-076b1edf5ee6` (*"ደረሰኝ ለማዉጣት ለምን የ አንድ አመት አታደርጉትም"*)
  is gold `payment_experience:negative`; with tuned payment threshold `0.95`
  the model's `payment_experience` probability (0.9065) is below threshold and
  it predicts `other:negative` instead.
- **False-negative and false-positive confusion, Afaan Oromoo:** review
  `04f41734-59ff-43d6-aa0b-560838fbc5ef` is gold `reliability:negative`; the
  model predicts `ui`, `customer_service`, and `other` all negative, with
  `reliability` probability 0.5055 below the tuned 0.65 threshold.
- **Mixed-language multi-aspect miss:** review
  `0785e713-24f0-41f8-9401-028ccd61d21e` (CBE, English-dominant with
  code-switching) is gold `reliability/customer_service/app_performance:
  negative`; the model misses `app_performance` (probability 0.6685 < 0.70)
  and adds false-positive `delivery_experience` and `other`.
- **Polarity error, Amharic:** review
  `3137ba80-d819-4ee4-bbfd-999fcc02f6f7` is gold `app_performance:positive`
  (with `payment_experience:negative`), but the model predicts
  `app_performance:negative`; mixed positive/negative clauses around a
  single aspect are difficult.
- **Polarity error, Afaan Oromoo:** review
  `4b4a1944-c64d-4c00-9829-c15e98237f5a` is gold `ui:negative` (*"kan amma kun
  baay'ee bayeessa. garuu akkuma tele birr afaanota naannolees osoo hamatee
  gaarii ture"*) but is predicted `ui:positive` with confidence 0.9684.
- **Security miss, Amharic:** review
  `0b371f56-eed4-454a-a986-9597ebdb7a98` is gold `security:negative` but the
  model predicts `app_performance:negative`, with `security` probability 0.1620.

Patterns: low-support aspects (`product_quality`, `delivery_experience`) and
fine-grained distinctions among `security`, `app_performance`, and
`transaction_speed` are unstable; aspect over-prediction at 0.5 drives many
false positives; `neutral` sentiment is frequently pulled toward negative; and
Oromo/mixed reviews have fewer examples and more polarity/aspect confusion.

## Validation

- `py_compile` passed for `scripts/t012_absa_heads.py`.
- `validate --config configs/t012_absa_heads.toml` passed all **174/174
  checks**, including report/artifact consistency, data counts and sparse-cell
  reporting, leakage guards, threshold ranges, metrics/confusion consistency,
  smoke shapes, TensorBoard tags, checkpoint hashes, and unchanged protected
  inputs.
- Full validation exited 0; log saved at `/tmp/opencode/t012_absa_validate.log`.
- `inputs_unchanged_during_run = true`; frozen test rows used = 0.

## Limitations and Risks

- **Draft labels only:** all 3,087 labels are `assistant_draft` /
  `pending_review`; native-speaker review is required before final claims.
- **No test evaluation:** the frozen test split remains untouched; all metrics
  here are validation-only and single-split/single-seed.
- **Threshold optimism:** aspect thresholds were tuned on the same 463
  validation reviews used for reporting; tuned metrics overstate unbiased
  performance.
- **Aspect head precision/recall trade-off:** default threshold has low precision
  and high recall; tuning raises precision but reduces recall and end-to-end
  recall.
- **Sparse classes:** validation has 1 `product_quality` row and 3
  `delivery_experience` rows; `reliability:neutral` and other cells have zero
  validation support. Macro metrics for rare aspects and per-language slices
  are unstable.
- **Neutral sentiment:** neutral F1 (0.4878) is much lower than binary
  polarities, consistent with only 106 train neutral rows and ambiguous draft
  labels.
- **Full fine-tuning only:** no frozen-encoder baseline comparison was run;
  CPU runtime was bounded to max 5 epochs with early stopping.
- **Truncation:** 12 train and 4 validation reviews exceed 128 tokens and lose
  tail content.
- **Model size/local artifacts:** checkpoint (~478 MiB) and TensorBoard/run
  artifacts are local/gitignored; tests evaluate the saved artifact locally.
- **No deployment:** Gradio/Streamlit/FastAPI and final-report acceptance
  remain outside this task.

## Reproduction Commands

```bash
.venv/bin/python -m py_compile scripts/t012_absa_heads.py
.venv/bin/python scripts/t012_absa_heads.py run \
  --config configs/t012_absa_heads.toml
.venv/bin/python scripts/t012_absa_heads.py validate \
  --config configs/t012_absa_heads.toml
.venv/bin/tensorboard --logdir runs/t012_absa/tensorboard
```

`run` refuses to overwrite existing output/run directories unless `--overwrite`
is passed.

## Next Recommended Task

After user review and (optionally) native-speaker cleanup of draft labels,
approve a separate task for frozen-test evaluation and error analysis, followed
by the interactive Gradio demonstration. Do not start those steps from TASK 012
without approval.
