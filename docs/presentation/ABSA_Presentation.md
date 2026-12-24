# Ethiopian ABSA — Presentation Notes

**Project:** Aspect-Based Sentiment Analysis for Ethiopian E-Commerce & Banking<br>
**Languages:** Amharic and Afaan Oromoo<br>
**Domains:** Ethiopian mobile banking and e-commerce, including Telebirr and CBE<br>
**Status:** Completed end-to-end research prototype (TASK 001–TASK 013 and TASK 015)

**Author:** Ibrahim Muhaba

---

## Slide 1 — Title

**Aspect-Based Sentiment Analysis for Ethiopian E-Commerce & Banking**

- Amharic and Afaan Oromoo customer reviews
- Ethiopian banking and e-commerce applications
- NLP Practical Project · 2026

**Speaker notes:** Good morning/afternoon. This presentation covers the end-to-end ABSA
system for Ethiopian mobile banking and e-commerce reviews, covering data
collection, annotation, tokenizer extension, AfriBERTa adaptation, custom ABSA
heads, frozen-test evaluation, and a local Gradio demonstration.

---

## Slide 2 — Why ABSA?

Traditional sentiment analysis gives **one label per review**.

> ቴሌብር አፑ ጥሩ ነው ግን ግብይት በጣም ይዘገያል

- **UI:** positive
- **Transaction speed:** negative

**Goal:** identify every aspect discussed and predict its own sentiment
(positive, negative, or neutral).

**Aspect schema (10 labels):** user interface, transaction speed, reliability,
customer service, security, payment experience, app performance, delivery
experience, product quality, and `other`.

**Speaker notes:** Ethiopian app reviews often mix praise and complaints in one
sentence. ABSA is needed because overall sentiment hides which part of the
service is positive or negative. Our target output is a set of
(aspect, sentiment) pairs per review.

---

## Slide 3 — Objectives and Instructor Requirements

| Requirement | Project implementation | Status |
|---|---|---|
| Play Store data collection | `google-play-scraper` across 41 Ethiopian apps | Completed |
| Normalization and cleaning | Fidel/Qubee rules, noise filtering, dedupe, LID | Completed |
| Subword tokenizer | AfriBERTa tokenizer audit and domain vocabulary extension | Completed |
| AfriBERTa adaptation | Embedding resize + one-epoch MLM adaptation | Completed |
| Custom classification heads | Multi-label aspect head + per-aspect sentiment head | Completed |
| Evaluation | Frozen-test F1, baselines, confusion matrices, error analysis | Completed |
| Interactive deployment | Local Gradio 6.34.0 application | Completed |

**Additional contributions:** single-student test-label audit, bilingual
code-switching handling, reproducible manifests and checksums, TensorBoard logs.

**Speaker notes:** The table maps directly to the instructor's required stages.
Every required stage is implemented locally. We also added a label-quality audit
and a reproducible experiment pipeline so the results can be checked and rerun.

---

## Slide 4 — End-to-End Pipeline

| Step | Task | Output |
|---:|---|---|
| 1 | Data research and collection | 58,659 raw Play reviews from 41 apps |
| 2 | Cleaning and language ID | 35,734 clean reviews; 3,087 in-target reviews |
| 3 | ABSA annotation | 3,087 reviews; 1,723 aspect rows |
| 4 | Label audit | 60 test reviews reviewed; 54 verified rows |
| 5 | Tokenizer extension | 70,298-token vocabulary; 5.14% Play token reduction |
| 6 | Train/validation/test split | 2,161 / 463 / 463; frozen test split |
| 7 | Embedding resize | 292 new rows added to AfriBERTa embeddings |
| 8 | MLM adaptation | 6,161 texts, one full epoch; validation loss −15.5% |
| 9 | Custom ABSA heads | Validation-selected model; frozen test evaluated |
| 10 | Gradio demo | Local interactive app; smoke test passed |

**All ten steps are implemented in the repository.**

**Speaker notes:** This is the complete pipeline and the numbers we will unpack
in the next slides. The frozen test split is never used for tokenizer training,
MLM adaptation, threshold selection, or model fitting.

---

## Slide 5 — Data Collection

- **Source:** Google Play Store reviews from **41 Ethiopian banking, payment,
  e-commerce, and delivery apps**, including Telebirr and CBE.
- **Collection design:** newest-first, storefront `et`, `am`/`en` language
  variants, throttled pagination, resumable runs, and review-ID deduplication.
- **Raw data:** **58,659** reviews; original text and metadata preserved
  unchanged with manifests and SHA-256 checksums.
- **Target pool:** **58,659 raw → 35,734 clean → 3,087 in-target reviews**:
  - Amharic: **2,202**
  - Afaan Oromoo: **520**
  - Mixed: **365**
- **External auxiliary corpus:** **81,974 cleaned rows** (Amharic 62,576;
  Oromoo 19,398) from pinned EthioNLP/Hugging Face datasets, used only for
  tokenizer extension and MLM adaptation.

**Speaker notes:** Play Store is the target domain: authentic feedback with
useful metadata and a reproducible API. Afaan Oromoo is a Latin-script
language, so Play Store does not expose a separate Oromo locale; Oromo reviews
appear alongside English and code-switched text. External benchmarks add
language coverage for tokenizer and MLM work, but are never mixed into ABSA
labels.

---

## Slide 6 — Normalization, Cleaning, and Language Identification

- **Amharic Fidel normalization:** unify homophone characters and punctuation
  variants without changing the review's meaning.
- **Afaan Oromoo Qubee normalization:** normalize case, apostrophes, and common
  spelling variants.
- **Noise removal:** remove URLs, mentions, control characters, empty rows, and
  symbol-only text; preserve code-switching and the original raw text.
- **Deduplication:** remove exact duplicate normalized reviews globally
  (**20,693** duplicates removed), preventing repeated generic reviews from
  inflating training counts or crossing splits.
- **Language identification:** deterministic baseline using script ratios,
  curated language markers, and Oromo suffix cues; sampled audit accuracy
  **0.916**.
- **Reproducibility:** deterministic build config, input checksums, drop log,
  and verified processing run ID.

**Speaker notes:** Normalization is rule-based and transparent. Raw files are
immutable; cleaning writes new processed files and logs every dropped row. The
language-ID baseline is intentionally simple and auditable, with its weak
points documented in the report.

---

## Slide 7 — ABSA Annotation and Test Label Audit

- **Annotated pool:** **3,087** in-target Play reviews with **1,723** aspect
  rows; each row has aspect, sentiment, evidence text, and confidence.
- **Annotation schema:** 10 aspects; sentiment ∈ {positive, negative, neutral}.
- **Annotation method:** structured AI-assisted draft annotations
  (`assistant_draft` / `pending_review`) generated from the review text.
- **TASK 013 audit:** a single student reviewed a hard-case-enriched sample of
  **60 test reviews**:
  - 29 approved
  - 25 corrected
  - 6 marked unsure
- **Verified evaluation subset:** **54 test reviews**; full test evaluation
  also reports all 463 reviews separately.

**Speaker notes:** Annotation is the core supervised resource. The audit focused
on low-confidence and rare-aspect cases so we could inspect the hardest labels.
For reporting, we keep two views separate: the full 463-review draft test set
and the 54-review student-audited subset. Details and label provenance are in
`docs/research/13_final_evaluation.md`.

---

## Slide 8 — Tokenizer Extension and Frozen Split

### AfriBERTa tokenizer extension

- Base tokenizer: official `castorini/afriberta_large` tokenizer (pinned revision).
- Added **150 domain lexemes** from Amharic, Afaan Oromoo, and code-switched
  review text.
- Vocabulary size: **70,006 → 70,298**.
- **292 new token IDs** created; **8** entries reused existing IDs.
- **5.14%** reduction in token count on Play-domain text.
- Complex Amharic/Oromo word splits are inspectable in the Gradio demo and
  TASK 009 report.

### Deterministic split

- **2,161 train / 463 validation / 463 test** (70/15/15), seed **42**,
  split version `split_v1`.
- Review-level split; all aspects of a review stay together.
- **0** review IDs or normalized texts cross splits.
- **Test split frozen** for final evaluation only.

**Speaker notes:** We chose to audit and extend the official AfriBERTa
tokenizer because it already covers Amharic and Afaan Oromoo. Domain lexemes
such as app names and payment terms were added as new tokens. The split is
deterministic and review-level, so the test set stays untouched during
development.

---

## Slide 9 — Embedding Resize and MLM Adaptation

### Embedding resize (TASK 010)

- AfriBERTa input embeddings resized **70,006 × 768 → 70,298 × 768**.
- **292 new rows** initialized from deterministic mean statistics; output
  compatibility handled and reload verified.

### MLM adaptation (TASK 011)

- Training pool: **2,161 Play train reviews + 4,000 deterministic external
  texts = 6,161 examples**.
- One full masked-language-modeling epoch on CPU: **771 optimizer steps**.
- Validation loss (fixed masks, 3 seeds): **5.321945 → 4.496408**, a
  **15.512%** reduction.
- Training and validation loss logged to TensorBoard.
- Validation split used for checkpoint selection; test split untouched.

**Speaker notes:** Resizing the embedding layer is required because the
extended tokenizer adds token IDs. MLM adaptation then lets the encoder adjust
its representations to our Amharic/Oromo review and auxiliary text before ABSA
supervision. This step is MLM-only and does not use test data.

---

## Slide 10 — Custom ABSA Model

- **Encoder:** MLM-adapted AfriBERTa (`hidden size 768`, `10 layers`,
  vocabulary 70,298).
- **Pooling:** attention-masked mean pooling over token states + dropout 0.1.
- **Custom heads:**
  - **Aspect head:** multi-label logits for 10 aspects.
  - **Sentiment head:** 3-class logits for each aspect (positive, negative,
    neutral).
- **Training:** full fine-tuning, 4 epochs, best checkpoint chosen on validation
  at epoch 2.
- **Inference contract:**
  - per-aspect probabilities;
  - default 0.5 thresholds;
  - validation-tuned aspect thresholds for comparison.
- **Frozen test split** not used during training or threshold selection.

**Speaker notes:** The model shares one bilingual encoder and adds two custom
tasks: which aspects are present, and what sentiment each aspect carries. The
sentiment head learns per-aspect sentiment; at evaluation we report both
gold-conditioned sentiment accuracy and end-to-end predicted aspect-sentiment
pairs. Threshold tuning is based on validation only.

---

## Slide 11 — Frozen-Test Evaluation

| Test view | Aspect F1 default (micro / macro) | Aspect F1 tuned (micro / macro) | Gold-conditioned sentiment (accuracy / macro F1) | Pair F1 default (micro / macro) | Pair F1 tuned (micro / macro) |
|---:|---:|---:|---:|---:|---:|
| **Full test (463 reviews)** | 0.4064 / 0.2898 | 0.4165 / 0.2726 | 0.8276 / 0.7432 | 0.3405 / 0.2035 | 0.3603 / 0.1772 |
| **Student-audited subset (54 reviews)** | 0.3111 / 0.2740 | 0.2963 / 0.2268 | 0.7260 / 0.6547 | 0.2333 / 0.1870 | 0.2667 / 0.1802 |

- **Aspect F1:** multi-label aspect identification.
- **Gold-conditioned sentiment:** sentiment prediction when the gold aspect set
  is supplied.
- **Pair F1:** end-to-end prediction of (aspect, sentiment) pairs.
- **Confusion matrices, baselines, language breakdowns, and error tables** are
  included in `runs/t015_final_eval/` and
  `docs/research/13_final_evaluation.md`.

**Speaker notes:** The full test set gives stronger micro scores; the audited
subset emphasizes harder cases and includes corrections, so its numbers are
lower. Threshold tuning improves micro aspect and pair F1 slightly but does not
improve macro F1. Gold-conditioned sentiment accuracy is much higher than
end-to-end pair F1, showing that aspect detection is the main bottleneck.

---

## Slide 12 — Error Analysis and Baselines

- **Baseline check:** majority-sentiment prediction with oracle gold aspects
  reaches pair micro F1 **0.5441** on the full test view and **0.4247** on the
  audited subset; our model reaches **0.3405** and **0.2333** at default
  thresholds.
  - Main gap: aspect detection errors propagate into pair predictions.
- **Recurring error patterns:**
  - rare aspects and unseen aspect combinations;
  - neutral sentiment is harder than positive/negative;
  - mixed-sentiment reviews and polarity inversion;
  - code-switched/transliterated text and short reviews;
  - long inputs truncated at 128 tokens (**5 / 463** test examples).
- **Qualitative example:** the illustrative Amharic review produces
  `payment_experience: positive` at default threshold and no aspect at tuned
  thresholds; the expected interpretation is UI-positive plus speed-negative.
- **Rare-class insight:** `product_quality` is not predicted and
  `delivery_experience` has very small support; taxonomy and data coverage need
  attention.

**Speaker notes:** Error analysis shows that improving aspect detection is more
valuable than further tuning the sentiment head alone. We also compare against
simple baselines so the model's performance is interpretable. The report
contains full per-aspect and per-language tables.

---

## Slide 13 — Local Gradio Demo

**Launch:**

```bash
.venv/bin/python scripts/t015_gradio_app.py serve \
  --config configs/t015_final_eval_demo.toml
```

Default address: `http://127.0.0.1:7860`

### Interface features

- Raw review text and project-normalized text side by side.
- Tokenizer inspection: subword pieces and token IDs for complex Amharic/Oromo
  words.
- Predicted aspects and per-aspect sentiment at default and tuned thresholds.
- All aspect probabilities and per-aspect sentiment probabilities.
- Truncation/error notices and a concise research-prototype notice.
- CPU-only local inference; no external API calls.

**Smoke test passed:** deterministic fixed Amharic/Oromo/mixed examples, real
Gradio API roundtrip, tokenizer output, empty/whitespace input, exception
handling, and long-input truncation (2,559-character input, 722 untruncated
tokens → 128 tokens). Gradio version: **6.34.0**.

**Speaker notes:** The demo is the live artifact for the instructor's deployment
requirement. It exposes the full inference path: normalize, tokenize, predict
aspects and per-aspect sentiment, and display probabilities. We can open the
local app and walk through the fixed examples during the presentation.

---

## Slide 14 — Reproducibility and Engineering Decisions

- **Immutable raw data:** original Play reviews and metadata untouched; input
  SHA-256 checksums verified before processing.
- **Deterministic pipeline:** fixed seeds, config files, pinned external dataset
  revisions, manifests, and reproducible build IDs.
- **Frozen evaluation protocol:** test split never used for training,
  adaptation, or threshold selection; separate label views reported.
- **Experiment tracking:** TensorBoard logs from MLM adaptation and ABSA
  training.
- **Validation gates:** TASK scripts include structure, leakage, contract,
  protected-input, and deterministic-output checks.
- **Deployment design:** tokenizer + model interface isolated in the local
  Gradio app; checkpoint loading fails clearly and input errors are handled.
- **Research artifacts:** full end-to-end report, numbered stage reports,
  annotation guidelines/audit, and reproducible configs/scripts.

**Speaker notes:** Every reported number comes from a saved artifact with a
validation script. The project separates raw data, processing, annotation,
splits, model artifacts, and run outputs so each stage can be audited
independently. Checkpoint files and run outputs stay local/gitignored; code,
configs, and small reproducibility metadata are versioned.

---

## Slide 15 — Contributions, Scope, and Next Steps

### What we delivered

- A bilingual Amharic/Afaan Oromoo ABSA data and evaluation pipeline.
- A domain-extended AfriBERTa tokenizer and resized embedding layer.
- A one-epoch full-pool MLM-adapted bilingual encoder.
- Custom multi-label aspect and per-aspect sentiment classification heads.
- Frozen-test evaluation with baselines, confusion matrices, and error analysis.
- A working local Gradio demonstration.

### Current scope

- Evaluation reports the full 463-review draft-label test view and the
  54-review student-audited subset.
- The model outputs category-level aspects and sentiments; it does not extract
  evidence spans.

### Next steps

1. Native-speaker gold label verification and taxonomy refinement.
2. Expand Afaan Oromoo review coverage and rare aspect examples.
3. Add evidence-span extraction and calibrated confidence.
4. Explore further model tuning/PEFT and hosted deployment.
5. Complete model/checkpoint backup and archival verification.

**Speaker notes:** The project now covers the full course pipeline and produces
usable results within a realistic course-scale setting. The highest-value next
step is stronger label coverage, especially native-speaker review and more
Afaan Oromoo data, because annotation quality and aspect detection drive the
remaining error.

---

## Slide 16 — Questions and Discussion

**Project** Aspect-Based Sentiment Analysis for Ethiopian E-Commerce & Banking<br>
**Ibrahim Muhaba** · Amharic and Afaan Oromoo · 2026

### Short answers for discussion

- **Why Play Store?** Authentic target-domain feedback with public metadata and
  a reproducible collection API.
- **Why only about 3,000 ABSA reviews?** Play review ceilings, duplicates, and
  language distribution; this is the project-scale annotated core, while 82k
  external rows support tokenizer and MLM work.
- **Why not use star ratings as labels?** A star rating is overall sentiment;
  one review can have different sentiments for different aspects.
- **Why AfriBERTa?** It is pretrained on African languages; adapting it with
  custom heads is practical with limited labeled data.
- **What is the main bottleneck?** Aspect detection and label coverage, not the
  sentiment head alone.

**Speaker notes:** Thank you. We are happy to answer questions and can open the
Gradio demo, the evaluation tables, and the TensorBoard logs during discussion.
