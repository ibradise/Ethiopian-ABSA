# Aspect-Based Sentiment Analysis for Ethiopian E-Commerce & Banking

**Project documentation and implementation report**

**Author:** Ibrahim Muhaba<br>
**Date:** 2026-12-27

## Status of This Submission

This repository currently contains the completed **data collection, cleaning,
draft annotation, tokenizer-extension, deterministic split-manifest,
AfriBERTa embedding-resize, full-pool one-epoch MLM-adaptation, custom ABSA
aspect/sentiment head training with validation evaluation, single-student audit
of 60 test labels, frozen-test evaluation and error analysis, and local Gradio
demonstration** work (TASK 015). Remaining native-speaker/taxonomy label review,
gold-set construction, and further model improvements are **planned but not yet
implemented**. TASK 014 (AI second-pass label review/retraining) was cancelled
because the token budget was exhausted during calibration; no revised labels or
retrained checkpoint exist.

This distinction is important: this report describes the engineering that was
actually executed, and clearly separates it from remaining future work. ABSA
metrics are **not native-speaker gold results**: the full 463-review test view
uses AI draft labels, while the 54-row student-audited view is a single-student,
hard-case-enriched subset (6 unsure rows excluded). The Gradio demo is
local-only; no online deployment exists.

| Pipeline stage | Current status | Main result |
|---|---|---|
| Stage 1 — Data collection | Implemented | 58,659 raw Play Store reviews from 41 Ethiopian apps; 81,974 cleaned external Amharic/Oromo rows |
| Stage 2 — Normalization, cleaning, language ID | Implemented | 35,734 cleaned Play rows; 3,087 in-target Amharic/Oromo/mixed reviews |
| ABSA draft annotation | Implemented as draft | 3,087 annotated reviews; 1,723 aspect rows with polarity and evidence |
| Label audit — TASK 013 | Implemented (single student) | 60 test reviews (`student_01`): 29 approved / 25 corrected / 6 unsure; 54 verified; not native-speaker gold; 403 test labels remain draft |
| Stage 3 — Tokenization | Implemented | Official AfriBERTa tokenizer audited and extended: 70,006 → 70,298 tokens |
| Pre-modeling — ABSA split | Implemented | Deterministic 70/15/15 manifest (2,161 / 463 / 463), seed 42, test frozen |
| Stage 4 — Embedding resize | Implemented | AfriBERTa embeddings resized 70,006×768 → 70,298×768; 292 new rows mean-initialized; reload verified |
| Stage 4 — MLM adaptation | Implemented (one full epoch) | 771 CPU steps, all 6,161 examples once; fixed-mask validation loss 5.321945 → 4.496408 (-15.512%) on all 3 seeds; TensorBoard logged |
| Stage 4–5 — Custom ABSA heads | Implemented validation prototype (draft labels) | Full fine-tune, 4 epochs / best epoch 2; validation aspect macro F1 0.3331 (default) / 0.4014 (tuned), gold-conditioned sentiment macro F1 0.7395, end-to-end pair macro F1 0.2020 / 0.2292; frozen test unused during TASK 012 |
| Stage 5 — Final evaluation | Implemented (TASK 015; not native gold) | Frozen 463 test: draft-label aspect micro/macro F1 0.4064/0.2898, gold-conditioned sentiment macro F1 0.7432, pair micro/macro F1 0.3405/0.2035 (default); 54 verified audited rows: 0.3111/0.2740, 0.6547, 0.2333/0.1870; confusion matrices, baselines, language breakdowns, error analysis |
| Stage 6 — Deployment | Implemented local prototype (TASK 015) | Local Gradio 6.34.0 demo: raw/normalized text, tokenizer pieces/IDs, aspect/sentiment predictions/probabilities, concise research-prototype notice, truncation/error handling; smoke passed; optional FastAPI/online deployment not implemented |

Detailed stage reports are in `docs/research/01_data_sources.md` through
`docs/research/14_gradio_demo.md`, and annotation documentation is in
`docs/annotation/` (including `test_audit_protocol.md`).

---

## 1. Introduction

### 1.1 Problem

Ordinary sentiment analysis assigns one label to an entire review. That is too
coarse for customer feedback because a single review can evaluate several
aspects of an application differently.

For example, an Amharic review such as:

> ቴሌብር አፑ ጥሩ ነው ግን ግብይት በጣም ይዘገያል

expresses a positive evaluation of the app/UI and a negative evaluation of
transaction speed. Aspect-Based Sentiment Analysis (ABSA) therefore requires:

1. identifying the aspect(s) mentioned in a review; and
2. assigning a sentiment polarity to each aspect, rather than to the whole
   review only.

### 1.2 Target languages and domains

- **Languages:** Amharic and Afaan Oromoo, including code-switched text.
- **Domains:** Ethiopian mobile banking and e-commerce applications.
- **Primary applications of interest:** Telebirr and CBE Mobile Banking,
  supplemented by other Ethiopian banking, payment, delivery, and shopping
  applications.

### 1.3 Project objectives

1. Collect authentic Amharic and Afaan Oromoo customer reviews.
2. Build a clean, reproducible language-specific dataset.
3. Normalize and clean text without modifying the raw source data.
4. Develop or adapt subword tokenization suitable for the target languages.
5. Adapt a pretrained language model for the domain and languages.
6. Build custom heads for aspect identification and per-aspect sentiment.
7. Evaluate quantitatively and qualitatively, including per-language analysis.
8. Build an interactive demonstration application.

### 1.4 Instructor requirements and how this work maps to them

The course assignment requires an end-to-end pipeline using collection,
normalization, tokenization, pretrained-model adaptation, evaluation, and
deployment tools. The project maps to those requirements as follows:

| Required area | Required tools/techniques | What was used |
|---|---|---|
| Data collection | Play Store Scraper, BeautifulSoup, Scrapy, Telethon, EthioNLP, Hugging Face | Play Store via `google-play-scraper`; external corpora from pinned Hugging Face/GitHub releases including EthioNLP datasets; Telethon evaluated but rejected due to platform ToS. BeautifulSoup/Scrapy were not required for the Play API-based collection. |
| Normalization | Amharic Fidel normalization, Qubee normalization, noise removal, code-switching handling | Deterministic rules in `scripts/textnorm.py` and `scripts/t004_build_processed.py`; code-switched text preserved |
| Tokenization | Custom BPE/WordPiece or vocabulary extension using Hugging Face Tokenizers | Official AfriBERTa tokenizer extended with 150 domain lexemes using Hugging Face `transformers`/`tokenizers`; no from-scratch tokenizer |
| Fine-tuning/adaptation | AfriBERTa, XLM-RoBERTa, MLM adaptation/PEFT, Hugging Face Trainer, PyTorch | AfriBERTa tokenizer, resized embeddings, full-pool one-epoch MLM adaptation, and full fine-tuning of custom ABSA aspect/sentiment heads were implemented with PyTorch 2.16.0+cpu, Hugging Face Trainer/Transformers, and TensorBoard; PEFT/further tuning remains planned |
| Evaluation | F1, precision, recall, confusion matrix, qualitative analysis | MLM validation loss/perplexity measured; ABSA aspect/sentiment metrics, confusion matrices, per-language breakdown, baselines, and qualitative error analysis implemented on validation draft labels, full-test draft labels, and the 54-row student-audited subset; **no native-speaker gold evaluation yet** |
| Deployment | Gradio/Streamlit, optionally FastAPI | Local Gradio 6.34.0 demo implemented and smoke-tested (`scripts/t015_gradio_app.py`); optional FastAPI/online deployment not implemented |

---

## 2. Data Sources and Collection Decisions

### 2.1 Primary source: Google Play Store reviews

**Why this source was chosen**

- Reviews are authentic customer feedback about specific applications in the
  target domains (banking, payments, e-commerce, delivery).
- Each review provides text plus useful metadata such as rating, date, app
  version, and application identity.
- The target apps are publicly available on Google Play and have substantial
  review volumes.
- No published ABSA dataset exists for Amharic/Afaan Oromoo Ethiopian banking
  and e-commerce reviews. Existing resources are auxiliary data, not a ready
  replacement for this domain dataset.

**Applications collected**

The collector targets **41 Ethiopian applications**. The initial core set
contained Telebirr, CBE Mobile Banking, CBEBirr Plus, beU Delivery, and ZMall;
it was later expanded with 36 additional banks, payment apps, shopping apps,
and delivery apps (including M-PESA, Jiji, Awash Birr, EBirr, BOA Apollo,
Dashen Superapp, and others).

**How collection was performed**

- Tool: `google-play-scraper` `1.2.7`.
- Paging: `reviews(..., count=199)` with continuation tokens until the API
  returned an empty page.
- Ordering: newest first (`Sort.NEWEST`).
- Storefront variants: `et` + `am` and `et` + `en`.
- Throttling: 0.8 seconds between pages, with retry/backoff handling.
- Deduplication: by `review_id` across all variants of the same application.
- Raw storage: append-only per-app JSONL files under `data/raw/play/`.
- Privacy: reviewer names and profile images are not stored.
- Raw records are versioned with schema `raw_v1` and checksummed with
  `SHA256SUMS`. No language label is written into raw data.

**How much was collected and why that amount**

- **58,659 raw reviews** were collected from **41 apps** (82 per-app/variant
  JSONL files).
- The requested page cap (`--max-per-variant 200000`) was not the limiting
  factor: for every app, the Play reviews endpoint eventually returned an
  empty continuation page. The volume is therefore the practical API ceiling
  available through this method, not an arbitrary sample size.
- The largest raw contributors were Telebirr (18,206), CBE (11,345), M-PESA
  (6,247), Jiji (3,719), Awash Birr (3,648), and CBEBirr Plus (2,500).
- Storefront experiments (`us`+`en`, `Sort.MOST_RELEVANT`, star filters,
  `lang=om`) returned subsets of the same review pool or no meaningful new
  data. In particular, no distinct Oromo Play locale was found: `et`+`om`
  returned the English stream, and Oromo appears only as Latin-script/Qubee
  text mixed into reviews.
- Expansion from 5 to 41 apps increased in-target Play data from 1,993 to
  3,087 rows. This expansion was chosen because the first five apps had
  limited volume and Oromo/Amharic coverage; it still reflects actual
  available reviews rather than fabricated or translated data.

### 2.2 Auxiliary source: external Amharic/Oromo corpora

**Why this source was chosen**

Afaan Oromoo reviews are scarce on the Play Store. External public corpora
provide additional Amharic and Oromo text for **tokenizer work and MLM
adaptation**. They are not treated as banking/e-commerce ABSA data and are not
merged into the labeled review dataset.

The project acquired and cleaned four pinned datasets:

| Dataset | Source | Pinned revision | License | Task | Kept rows |
|---|---|---|---|---:|---:|
| AfriSenti | `afrisenti-semeval/afrisent-semeval-2023` (official GitHub) | `5aec3cfcf87b59f885e98641f72e52182776429d` | CC BY 4.0 | Sentiment | 11,611 |
| EthioSenti | `EthioNLP/EthioSenti` (Hugging Face) | `cd1caed9b4d0c0089145bfdb18ca4919f4a9a4d3` | MIT | Sentiment | 0 net (overlap) |
| EthioEmo | `Tadesse/EthioEmo` (Hugging Face) | `6f3481401e01cdf421d12f9105146aea806ef205` | MIT | Emotion | 11,609 |
| EthioHate | `EthioNLP/EthioHate` (Hugging Face) | `4d8e4daaf67b9ec2efb251fc99794fd3f97cc3da` | MIT | Text only | 58,754 |
| **Total** | | | | | **81,974** |

Only Amharic (`am`) and Afaan Oromoo (`om`) rows were retained. Source language
labels were mapped (`amh` → `am`, `orm`/`oro` → `om`), and other languages such
as Tigrinya and Somali were discarded.

**Important corrections found during acquisition**

1. The `masakhane/afrisenti` Hugging Face mirror had a broken Oromo `train`
   split containing English text and advertised a different license. The
   official GitHub release was used instead.
2. AfriSenti Oromo has no public training split: only dev (396) and test
   (2,096) = 2,492 rows exist.
3. EthioSenti's Amharic/Oromo subsets were exact duplicates of AfriSenti after
   normalization, so they contributed zero net rows but served as an overlap
   check.
4. EthioHate labels were not used; only text and language were kept.

**How much and why**

- 156,437 source rows were inspected; 100,673 were `am`/`om` target rows.
- After noise removal and exact-text deduplication across datasets, **81,974**
  clean rows remained: **Amharic 62,576** and **Oromo 19,398**.
- All usable `am`/`om` text from the pinned releases was retained to maximize
  low-resource language coverage. The imbalance reflects the sources: Oromo
  remains the bottleneck.

### 2.3 Sources considered but not used

- **Telegram/Telethon:** technically feasible, but current Telegram terms
  prohibit scraping platform content to train or develop AI/ML models without
  consent. It was therefore deprioritized and no Telegram user content was
  collected.
- **Google Maps reviews:** not scraped because of platform restrictions and
  weaker alignment with the app-review task.
- **Machine-generated sentiment datasets:** excluded because they violate the
  project requirement to use authentic data rather than fabricated or
  automatically generated text/labels.

### 2.4 Ratings, privacy, and collection limitations

- Star ratings were **not** treated as sentiment labels. A 1-star review can
  mention a positive aspect and a 5-star review can mention a failure; ABSA
  labels were created separately.
- Only public review text and application metadata were stored; reviewer
  identity fields were omitted.
- Raw files are preserved without modification and verified by checksums.
- Limitations: Play Store historical coverage varies by app; there is no
  distinct Oromo locale; most Play reviews are English; a few apps have very
  few reviews; external data is from Twitter/social text rather than app
  reviews.

---

## 3. Data Processing Steps and Why They Were Used

### 3.1 Raw-data preservation and reproducibility

Raw data under `data/raw/play/` is never edited. Each build:

1. verifies raw files against `data/raw/play/SHA256SUMS`;
2. reads configuration from a tracked TOML file;
3. records counts, checksums, and deterministic identifiers;
4. writes derived processed data to a separate directory.

The processed Play build is deterministic/idempotent: the same raw files and
config produce identical output. External raw payloads and the derived
external corpus are gitignored because of size and redistribution terms; the
fetch script and pinned manifests/checksums allow them to be regenerated.

### 3.2 Normalization rules

Implemented in `scripts/textnorm.py` (version `norm_v1`):

- Convert Ethiopic punctuation to ASCII equivalents (for example `፣` → `,`,
  `።` → `.`).
- Unify common Amharic Fidel homophones while preserving vowel order (for
  example `ሔ` → `ሄ`, `ሠ` → `ሰ`, `ፀ` → `ጸ`).
- Remove URLs and `@mentions`, zero-width and control characters.
- Unify apostrophe/quote variants and collapse whitespace.
- For Latin-script/Qubee text: lowercase and collapse long repeated letters.
- Do not translate the text and do not remove code-switching; mixed-language
  reviews remain mixed so that the language phenomenon is preserved.

Why these rules: Amharic orthographic variants and Latin-script spelling
variation create avoidable vocabulary fragmentation. Deterministic Unicode and
regex rules are transparent, reproducible, and require no extra model. They
also avoid silently changing meaning through translation.

### 3.3 Cleaning and deduplication

For Play Store raw data (58,659 records):

| Outcome | Count |
|---|---:|
| Kept | **35,734** |
| Dropped: `duplicate_text` | 20,693 |
| Dropped: `empty_after_clean` | 1,722 |
| Dropped: `no_letters` | 510 |
| **Total dropped** | **22,925** |

Why exact-deduplication: generic reviews such as "good", "nice", or "best"
repeat heavily and would distort aspect/sentiment learning. Keeping the first
occurrence preserves one example of each distinct text. Every dropped record is
written to `data/processed/play/dropped.jsonl` with its drop reason.

After cleaning, heuristic language labels for the 35,734 kept Play rows are:

| Label | Rows | Share |
|---|---:|---:|
| `en` | 28,161 | 78.8% |
| `unknown` | 4,486 | 12.6% |
| `am` | 2,202 | 6.2% |
| `om` | 520 | 1.5% |
| `mixed` | 365 | 1.0% |

The **3,087 in-target reviews** (`am` 2,202 + `mixed` 365 + `om` 520) are the
basis for the ABSA annotation pool. English, unknown, and non-target rows were
not annotated for ABSA.

### 3.4 Language identification (LID)

**Current method:** a documented rule-based heuristic baseline implemented in
`scripts/t004_build_processed.py` and evaluated by
`scripts/t004_audit_language.py`.

Rules combine:

- Ethiopic-script letter ratio thresholds (`am` ≥ 0.70, `mixed` 0.30–0.70, etc.);
- hand-curated Amharic-transliteration, Oromo/Qubee, and English marker lists;
- Oromo suffix cues (`-uu`, `-aa`, `-tti`, `-dha`, etc.);
- brand names are not treated as language evidence.

Why this baseline: it is transparent, requires no additional model, and is
sufficient for Phase 1 triage. An initial 300-row audit gave 0.907 accuracy;
after the expanded collection, rescoring the frozen 296 surviving audit rows
gave 0.916 accuracy (the audit labels were produced by the AI assistant, not a
native-speaker gold set; rules were also tuned on the same sample, so these
numbers are optimistic). A 40-row spot-check of new apps found 65% agreement,
with residual errors in short English fragments, Latin Oromo, transliterated
Amharic, and Somali contamination in the `om`/`unknown` boundary.

**Planned future upgrade:** replace or validate the heuristic against a
pretrained LID model such as GlotLID or AfroLID on a human-verified test set,
if model training later shows that stronger language filtering is needed. This
upgrade was not implemented in the current work.

### 3.5 External-text cleaning

The external pipeline applies the same Amharic/Qubee normalization and noise
removal, then deduplicates exact normalized text across datasets in the order
AfriSenti → EthioSenti → EthioEmo → EthioHate. This removes 18,654 duplicate
rows (including 11,963 EthioSenti overlaps) and 45 empty-after-clean rows. The
final auxiliary corpus is 81,974 rows as reported above.

### 3.6 ABSA draft annotation

The 3,087 in-target Play reviews were annotated under
`docs/annotation/guidelines.md` as version `absa_v1`. The work was performed as
**assistant-generated draft annotation** (`annotator: assistant_draft`,
`review_status: pending_review`), using nine language-homogeneous batches and
schema/evidence validation before merging. This is not human gold data.

Aspect inventory (nine task aspects plus `other`):

- `ui`
- `transaction_speed`
- `reliability`
- `customer_service`
- `security`
- `payment_experience`
- `app_performance`
- `delivery_experience`
- `product_quality`
- `other` (with a short note for unlisted features such as loans or rewards)

Each aspect has one sentiment label (`positive`, `negative`, `neutral`), an
evidence string validated as a verbatim substring, and a confidence label
(`high`, `medium`, `low`).

Results:

| Metric | Count |
|---|---:|
| Reviews annotated | 3,087 |
| Reviews with ≥1 aspect | 1,416 |
| Reviews with no aspect | 1,671 |
| Aspect rows | 1,723 |
| Positive / Negative / Neutral aspect rows | 628 / 942 / 153 |
| High / Medium / Low confidence rows | 593 / 956 / 174 |

Main aspect counts: `app_performance` 484, `ui` 341, `reliability` 287,
`other` 199, `payment_experience` 151, `security` 114, `transaction_speed` 64,
`customer_service` 57, `delivery_experience` 18, `product_quality` 8.

Quality check: a 120-row audit found 106/120 rows fully acceptable (88.3%) and
43/56 aspect rows acceptable (76.8%) before cleanup; 14 flagged rows were
cleaned, mostly for over-labeling generic praise. No post-cleanup re-audit was
performed. Native-speaker review is still required before using these labels
as training ground truth; Oromo/mixed examples and the 174 low-confidence rows
need the most attention.

Why this approach: the project needs multi-aspect, per-aspect labels at a scale
that manual annotation by a small student group cannot complete immediately.
The guidelines and validation scripts provide a structured, auditable draft
that native reviewers can correct. It is explicitly not presented as final
ground truth.

#### 3.6.1 Single-student test label audit (TASK 013)

TASK 013 replaced the infeasible full native-speaker gold-label plan with one
lightweight student audit of 60 reviews drawn deterministically from the 463
frozen `test` reviews (`student_01`; self-reported `am`/`om`/`mixed`; one
reviewer, no second review or adjudication). The sample contains all 42 unique
mandatory hard cases (23 low-confidence reviews + 20 rare-aspect reviews with
one overlap) plus 18 core no-aspect reviews (10 `am`, 5 `om`, 3 `mixed`).
Original labels were not modified; the audit produces a separate
`student_*` subset.

The student returned decisions for all 60 rows: **29 approved, 25 corrected,
6 unsure**, leaving **54 verified for metrics** (`unsure` excluded).

| Language | Sample | Approved | Corrected | Unsure | Verified | Draft → final aspect rows | Changed rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| `am` | 45 | 23 | 17 | 5 | 40 | 45 → 57 | 17 |
| `om` | 8 | 2 | 6 | 0 | 8 | 4 → 9 | 6 |
| `mixed` | 7 | 4 | 2 | 1 | 6 | 7 → 9 | 2 |
| **Total** | **60** | **29** | **25** | **6** | **54** | **56 → 75** | **25** |

Draft aspect presence (42 with / 18 without) became 55 with / 5 without in the
final audit records (verified: 53 with / 1 without). Aspect rows increased
from 56 to 75 (73 verified). Row-level change categories were `no_change` 35,
`aspect_added` 19, `aspect_remapped` 2, `confidence_changed` 7,
`evidence_changed` 2, `sentiment_changed` 2 (categories may co-occur). New
aspect identities were `product_quality` 13, `ui` 3, `payment_experience` 2,
`other` 2, `reliability` 1; removals were `app_performance` 1 and `other` 1.

Important caveat: `product_quality` rose from 2 to 15, including 9 additions on
the core no-aspect rows; several additions attach it to generic app/service
reviews despite the guideline definition (quality/authenticity/condition of a
purchased product). The decisions are preserved as recorded and not altered,
but this pattern flags residual taxonomy/guideline ambiguity. The audit is a
single-student effort with a hard-case-enriched sample; it is not a
native-speaker gold set or a prevalence estimate for all 463 test reviews. The
remaining 403 test reviews are un-audited `assistant_draft` / `pending_review`
labels. Artifacts live in `data/annotation/audit/`; details and limitations are
in `docs/research/12_test_audit.md`.

### 3.7 Deterministic train/validation/test split (TASK 010A)

Before model work, the 3,087 annotated in-target Play reviews were assigned to
a versioned split manifest, `data/splits/absa_splits.jsonl` (`split_v1`, seed
42), using only the Python standard library:

| Partition | Reviews | Share |
|---|---:|---:|
| Train | 2,161 | 70.0% |
| Validation | 463 | 15.0% |
| Test | 463 | 15.0% |
| **Total** | **3,087** | **100.0%** |

- **Assignment unit and leakage guards:** one review is the unit, so all
  aspects of a review stay together. Reviews with identical exact
  `normalized_text` are grouped into one split (the pool currently has 0
  duplicate normalized-text groups). No `review_id` or normalized text occurs
  in more than one split.
- **Stratification:** multi-label iterative greedy assignment balances language
  (`am` 1,542/330/330; `mixed` 255/55/55; `om` 364/78/78), aspect presence
  (with aspect 990/213/213; without 1,171/250/250), all 10 aspect classes, and
  aspect–sentiment labels, with exact split capacities.
- **Coverage:** train/validation/test contain 1,202/260/261 aspect rows. Every
  aspect class appears in every split, but the smallest classes are tiny:
  `product_quality` 5/1/2 rows and `delivery_experience` 12/3/3. Some
  aspect–sentiment cells have zero support in at least one split (for example
  `product_quality × negative` is 3/0/1 and `customer_service × neutral` is
  0/1/0); the full table is in `docs/research/08_split.md` and
  `data/splits/split_stats.json`.
- **Application coverage:** 38 applications occur in the annotated pool; train
  contains 37, validation 30, and test 24. Application was not a stratification
  label, so per-application test metrics are unreliable for rare apps.
- **Validation:** all 10 structural checks pass, raw/processed/annotation files
  are unchanged, and repeated builds are byte-identical. The manifest SHA-256
  is `6178fddeadcfd03244ca430fb69daa172ae438f82eed2af3a4e3b00806c03e5b`.
- **Frozen test:** `test` is reserved for one final evaluation after model and
  hyperparameter choices are fixed. It must not be used for tokenizer or
  vocabulary choices, MLM adaptation, tuning, or model selection.
- **TASK 009 caveat:** the AfriBERTa tokenizer extension's 150 lexemes were
  selected from all 3,087 Play target rows before this split. The tokenizer was
  intentionally not redone; accordingly, the test split is held out for model
  evaluation but is not fully independent of tokenizer selection.

Further method details, tables, and limitations: `docs/research/08_split.md`.

---

## 4. Tokenization

### 4.1 Base tokenizer and the decision to extend rather than train from scratch

The project uses the official **AfriBERTa** tokenizer:

| Property | Value |
|---|---|
| Model/repository | `castorini/afriberta_large` |
| Revision | `231d92411ab8a99add67eda412ee948c74a4b179` |
| License | MIT |
| Tokenizer class | `XLMRobertaTokenizer` |
| Base vocabulary size | 70,006 |

The project did **not** replace AfriBERTa's tokenizer with a new BPE/WordPiece
tokenizer trained from scratch. Instead, it audited the official tokenizer and
extended its vocabulary with a small, auditable set of domain lexemes. This
keeps compatibility with the pretrained model and follows the instructor's
allowed vocabulary-extension route.

### 4.2 Audit corpus and baseline

The audit corpus combined normalized Play target rows and external `am`/`om`
rows. Exact-text deduplication removed 26 duplicates:

- 85,061 raw rows → **85,035 unique texts** (Play 3,087; external 81,948).
- Baseline tokenizer: **2,415,222 tokens**, 1.3726M words, 1.7596 tokens/word,
  0.3240 tokens/char, 41.78% multi-piece word occurrences, and 8,398 `<unk>`
  tokens (0.3477%).
- Play slice alone: 47,352 tokens, 1.8391 tokens/word, 38.97% multi-piece
  word rate, 1.2312% UNK.

The baseline tokenizer has a quirk: `<unk>` exists at IDs 3 and 4; encoding OOV
characters uses ID 3 while the configured `unk_token_id` is 4. The extension
preserves this mapping and flags it for verification before model resizing.

### 4.3 Candidate selection algorithm

Selection was deliberately restricted to **Play-domain** occurrences to avoid
pulling political/social Twitter vocabulary or placeholder noise from the much
larger external corpus into the vocabulary.

Eligibility rules (`configs/t009_tokenizer.toml`):

- Play occurrence count ≥ 2 and total occurrence count ≥ 2;
- word length ≥ 3;
- base tokenizer splits the word into at least 2 pieces;
- exclude placeholders/noise (`url`, `username`, `http`, `https`, `www`) and
  common English function words/contractions.

Scoring rule:

`score = play_count × (base_token_count − 1)`

with deterministic tie-breaking. The ranked result was 973 eligible candidates;
the top **150 lexemes** were selected: **107 Amharic, 13 mixed, 30 Oromo**.
Examples include `birr`, `ተመችቶኛል`, `telebirr`, `baay'ee`, `betam`,
`አፕዴት`, `አፕሊኬሽን`, `ቴሌብር`, `ወድጄዋለሁ`, `cbe`, and `bareedadha`.

### 4.4 Extension method and results

Using Hugging Face `transformers`/`tokenizers`, two entries were requested per
selected lexeme:

1. a leading-space variant `▁lexeme` with `single_word=False`; and
2. a plain variant `lexeme` with `single_word=True`.

The pair handles spacing at mid-sentence vs. start-of-text occurrences without
changing any old token ID.

- Requested entries: **300**
- New vocabulary IDs: **292** (IDs 70,006–70,297)
- Reused existing base-token IDs: **8**
- Final tokenizer length: **70,298** (base 70,006)
- Saved artifacts: `tokenizer/afriberta_extended/`,
  `tokenizer/extension_metadata.json`, `tokenizer/base_tokenizer_stats.json`,
  `tokenizer/extension_candidates.tsv`, `tokenizer/word_fragmentation.tsv`

Validation passed all checks: old token IDs unchanged, new IDs contiguous and
appended, every selected lexeme is a single token at start, leading-space
variants are used mid-sentence, and token counts decrease.

| Slice | Before | After | Reduction |
|---|---:|---:|---:|
| Overall | 2,415,222 | 2,409,605 | 5,617 (−0.23%) |
| Play target | 47,352 | 44,917 | 2,435 (−5.14%) |
| Play Amharic | 30,922 | 29,247 | 1,675 (−5.42%) |
| Play Oromo | 7,109 | 6,713 | 396 (−5.57%) |
| External | 2,367,870 | 2,364,688 | 3,182 (−0.13%) |

The extension's gain is meaningful on the Play target domain; overall gain is
small because 96% of the audit corpus is external social-media text. The
extension is intentionally scoped and small rather than overfitting to external
vocabulary.

### 4.5 Tokenization limitations

- Exact decoding has 7/500 whitespace-only differences in the validation
  sample (for example `deserve` → `des erve`); content round-trip has no
  regression from baseline (445/500 content-ok for both). The baseline itself
  is not lossless for all Unicode/OOV cases.
- 8 of the 300 requested entries reused existing base vocabulary IDs; only the
  292 new IDs needed new embedding rows, which TASK 010 added.
- 72,776 fragmented word types remain in the audit output; 150 lexemes cannot
  cover all Amharic/Oromo morphology.
- The 150 extension lexemes were selected from all 3,087 Play target rows
  before TASK 010A created the split. The extension was kept unchanged; future
  test-set interpretation must record this mild tokenizer-selection
  transductivity.
- External political/social vocabulary remains outside the extension's domain
  scope by design.

### 4.6 Embedding resize results (TASK 010, Step 6)

AfriBERTa was loaded as `XLMRobertaForMaskedLM` (XLM-R architecture, 10 layers,
hidden size 768, tied word embeddings) at pinned revision
`231d92411ab8a99add67eda412ee948c74a4b179`.

- Input and output embeddings resized from **70,006 × 768** to
  **70,298 × 768**; output LM-head bias resized from 70,006 to **70,298**.
- All old embedding rows and bias entries preserved exactly.
- The 292 new embedding rows were initialized with the **mean of the old input
  rows** (deterministic); the new LM-head bias entries were set to zero.
- `<unk>` IDs 3/4 behavior from TASK 009 preserved; 300 added entries resolved;
  new IDs `70,006`–`70,297` contiguous.
- CPU smoke test: logits shape **`[3, 11, 70,298]`**, finite; after saving and
  reloading, max absolute logit difference was **0.0**.
- Checkpoint saved at `models/afriberta_extended_resized/` (local, gitignored,
  **508,762,398 bytes**); all 22 resize checks and 17 reload/validate checks
  passed.
- Full details: `docs/research/09_embedding_resize.md` and
  `models/afriberta_extended_resized/resize_report.json`.

This step adds a usable resized checkpoint before adaptation; full-pool
one-epoch MLM training on that checkpoint is reported in section 4.7.

### 4.7 Full-pool one-epoch MLM adaptation results (TASK 011, Step 7)

- Starting point: resized `XLMRobertaForMaskedLM` from TASK 010, vocab
  **70,298**, unchanged extended tokenizer.
- Training pool: all **2,161 Play `train`** reviews plus a deterministic
  seed-42 external sample of **4,000 texts** (2,000 `am`, 2,000 `om`), for
  **6,161** training texts. Twenty-six exact Play-text overlaps in the
  external corpus were excluded before sampling; exact-ID and exact-text
  leakage guards passed.
- Validation: exactly the **463 Play `validation`** reviews, with fixed
  masking seeds **42, 43, 44** reused for baseline and post-adaptation
  evaluation. The frozen **463 test** reviews contributed zero training or
  validation rows.
- Full-pool CPU run: **771 optimizer steps** covering all **6,161 texts once**
  (1.0 epoch, 100% of the pool; per-device batch 4, gradient accumulation 2,
  effective batch 8 with a partial final batch), max length 128, peak LR
  `5e-5`, 77 warmup steps, seed 42. Training runtime **2,978.18 s (49 min
  38 s)**; TensorBoard logged 771 training-loss and 3 validation-loss events
  at steps 257, 514, and 771 under `runs/t011_mlm/tensorboard/`.
- Fixed-mask validation mean loss improved **5.321945 → 4.496408**
  (**-0.825538**, **-15.512%**); mean perplexity **204.78 → 89.69**. All three
  seeds improved:
  - seed 42: `5.407022 → 4.558700`
  - seed 43: `5.200497 → 4.403842`
  - seed 44: `5.358317 → 4.526681`
- Best validation checkpoint was step 771; saved locally at
  `models/afriberta_mlm_adapted/` (gitignored; checkpoint files total
  508,762,434 bytes).
  `model.safetensors` SHA-256:
  `91bb995f17b6ff79c35a883ce6ff8eba678b9445069185fc274b2127858ff771`.
- Reload smoke test: finite logits shape **`[3, 11, 70,298]`**,
  `max_abs_diff = 0.0`; `validate` passed **81/81 checks**.
- An earlier 50-step, 400-example development pilot is superseded and archived
  locally under `models/afriberta_mlm_adapted_pilot50/` and
  `runs/t011_mlm_pilot50/`.
- This is an MLM adaptation result only; it is not ABSA accuracy. Full details:
  `docs/research/10_mlm_adaptation.md` and
  `models/afriberta_mlm_adapted/mlm_report.json`.

### 4.8 Custom ABSA aspect/per-aspect sentiment heads (TASK 012, Step 8)

- **Architecture:** custom PyTorch `AbsaModel` on the TASK 011 adapted
  `XLMRobertaModel` encoder (vocab 70,298, hidden 768, 10 layers), with
  attention-mask mean pooling, dropout 0.1, a custom `Linear(768 → 10)` sigmoid
  aspect head, and a custom `Linear(768 → 30)` sentiment head reshaped
  `[10, 3]`. Total parameters: 125,295,400.
- **Data usage:** only **2,161 Play `train`** reviews (1,202 aspect rows) for
  training and **463 Play `validation`** reviews (260 aspect rows) for
  selection, threshold tuning, and reporting. Frozen `test` rows loaded/used =
  **0**; train/validation ID and exact-text overlaps = 0.
- **Training:** full fine-tuning, max 5 epochs, batch 4, grad accumulation 2,
  max length 128, encoder LR `2e-5`, head LR `1e-3`, weight decay `0.01`,
  warmup 0.1, seed 42, early-stopping patience 2. Train-only capped
  `pos_weight` (cap 20) and sentiment class weights (cap 3). Selected by
  validation mean(aspect macro F1, gold-conditioned sentiment macro F1) at
  threshold 0.5. Actual run: **4 epochs**, best **epoch 2 / step 542**,
  **2,462.38 s** training / **2,494.86 s** total.
- **Validation results (draft labels only):**
  - Default threshold 0.5: aspect micro P/R/F1
    `0.3085 / 0.6846 / 0.4253`, macro F1 `0.3331`;
    gold-aspect-conditioned sentiment accuracy/micro F1 `0.8346`, macro F1
    `0.7395`; end-to-end pair macro F1 `0.2020`, micro F1 `0.3680`.
  - Validation-tuned thresholds: aspect macro F1 `0.4014` / micro F1 `0.4812`;
    end-to-end pair macro F1 `0.2292` / micro F1 `0.4266` (optimistic because
    tuned on the same validation set).
  - Gold sentiment confusion matrix (rows gold, columns predicted;
    positive/negative/neutral): `[[84, 13, 1], [9, 123, 7], [2, 11, 10]]`;
    neutral F1 is 0.4878 versus 0.8705 positive and 0.8601 negative.
  - Per-language validation (default): `am` aspect macro F1 0.3447 /
    gold-sentiment macro 0.7610 / end-to-end macro 0.2265; `mixed` 0.4505 /
    0.6797 / 0.2462; `om` 0.3537 / 0.5648 / 0.2850.
- **Artifacts:** selected checkpoint locally under `models/t012_absa_heads/`
  (`model.safetensors` SHA-256
  `a3448dcd60700a47a76cb7808b521a02fa7603f003e08edef06ee2cc49ee058e`);
  TensorBoard and predictions/errors under `runs/t012_absa/`; validation suite
  passed **174/174 checks**; reload smoke outputs finite with `max_abs_diff =
  0.0`. Full details: `docs/research/11_absa_heads.md`.

### 4.9 Frozen-test evaluation and error analysis (TASK 015, Step 9)

- **Frozen inputs:** the 463-row `test` split (330 `am`, 78 `om`, 55 `mixed`;
  213 with aspects / 261 aspect rows; 250 without aspects). No model, tokenizer,
  threshold, split, or label was changed and no test-based model selection was
  performed. The audit subset is 60 rows (`student_01`): 54 verified (40 `am`,
  8 `om`, 6 `mixed`; 73 aspect rows) and 6 `unsure` excluded.
- **Two label views reported separately:**
  - Full 463 draft labels (AI `assistant_draft / pending_review`): default 0.5
    aspect micro/macro F1 `0.4064 / 0.2898`, gold-conditioned sentiment
    accuracy/macro F1 `0.8276 / 0.7432`, end-to-end pair micro/macro F1
    `0.3405 / 0.2035`. Validation-tuned thresholds: aspect `0.4165 / 0.2726`,
    pair `0.3603 / 0.1772` (gold-sentiment unchanged).
  - Audited 54 verified rows: default aspect micro/macro F1 `0.3111 / 0.2740`,
    gold-sentiment accuracy/macro F1 `0.7260 / 0.6547`, pair micro/macro F1
    `0.2333 / 0.1870`. Tuned: aspect `0.2963 / 0.2268`, pair `0.2667 / 0.1802`.
- **Confusion matrices** for gold-aspect-conditioned sentiment (rows gold,
  columns predicted; positive/negative/neutral):
  - Full draft: `[[78, 16, 1], [6, 126, 10], [2, 10, 12]]`; F1 positive
    0.8619, negative 0.8571, neutral 0.5106.
  - Audited: `[[25, 5, 4], [4, 24, 3], [1, 3, 4]]`; F1 positive 0.7813,
    negative 0.7619, neutral 0.4211.
- **Errors and baselines:** full default had 82 aspect FN / 441 aspect FP / 29
  sentiment error records (552 total), tuned 135/218/17 (370); audited default
  45/79/7 (131), tuned 53/42/2 (97). Oracle-aspect majority-sentiment baseline
  pair micro/macro F1 is `0.5441 / 0.2820` (full draft) and `0.4247 / 0.2816`
  (audited); all-no-aspect is 0. The model trails the oracle-aspect baseline
  because aspect detection dominates end-to-end error.
- **Observed patterns:** default 0.5 over-predicts aspects; validation-tuned
  thresholds raise precision but suppress recall and lower macro aspect F1 in
  both views. `product_quality` (support 2 draft / 15 audited, TASK 013
  ambiguity caveat) is never predicted; `delivery_experience` (support 3) is not
  learned. Qualitative errors include missed payment/reliability aspects under
  tuned thresholds, polarity inversion on mixed praise/complaint reviews, and
  aspect spillover in code-switched text. Full details and examples:
  `docs/research/13_final_evaluation.md`.
- **Validation:** `validate`, `run --overwrite`, and `check` passed (9 outputs,
  protected inputs unchanged); two runs produced byte-identical deterministic
  artifacts; CPU inference took 27.5 s and truncated 5/463 inputs at 128 tokens.

### 4.10 Local Gradio demonstration (TASK 015, Step 10)

- Implemented `scripts/t015_gradio_app.py` using the unchanged TASK 012
  checkpoint locally on CPU; installed pinned `gradio==6.34.0` in `.venv` and
  updated `requirements.txt`/`requirements.lock` (resolution forced
  `tomlkit` 0.15.3 → 0.14.0). Launch:
  `.venv/bin/python scripts/t015_gradio_app.py serve --config configs/t015_final_eval_demo.toml`
  (default `http://127.0.0.1:7860`).
- Interface shows raw vs normalized text, full-input and complex-word tokenizer
  pieces/IDs, default and validation-tuned predicted aspects/sentiments, all
  aspect and per-aspect sentiment probabilities, truncation notice, and a
  concise research-prototype notice pointing to this report for evaluation
  methodology and label scope. Detailed label-audit limitations remain in
  Section 4.9, `docs/research/13_final_evaluation.md`, and
  `docs/research/14_gradio_demo.md`. The app handles empty/whitespace input and
  tokenizer/model errors.
- `smoke` verified deterministic fixed Amharic/Oromo/mixed examples, tokenizer
  inspection, truncation, error handling, and an actual local Gradio API
  roundtrip (status passed, Gradio 6.34.0, elapsed 11.2 s). The fixed Amharic
  project example produces `payment_experience: positive` at 0.5 and none at
  tuned thresholds, illustrating that the prototype does not match the
  illustrative UI-positive/transaction-speed-negative interpretation. Full
  details: `docs/research/14_gradio_demo.md`.

---

## 5. Pretrained or Built From Scratch?

| Component | Built from scratch or pretrained? | Explanation |
|---|---|---|
| Raw Play Store data | Collected by this project | Public Google Play reviews fetched with `google-play-scraper`; not generated or translated |
| External Amharic/Oromo data | Existing public datasets | Pinned releases from AfriSenti, EthioSenti, EthioEmo, EthioHate; cleaned locally |
| Cleaning/normalization pipeline | Built by this project | Deterministic Python rules; no learned model |
| Language-ID baseline | Built by this project | Rule-based heuristic; not a pretrained LID model |
| ABSA draft labels | Created by this project, model-assisted | Structured LLM-assisted drafting under guidelines; requires native-speaker verification |
| Student test audit | Created by this project, single student reviewer | `student_01` reviewed 60 test reviews under the TASK 013 protocol (29 approved / 25 corrected / 6 unsure); separate 54-verified subset; not native-speaker gold |
| AfriBERTa backbone | **Pretrained** | `castorini/afriberta_large`; not trained from scratch |
| Tokenizer | **Pretrained tokenizer, extended** | Base AfriBERTa tokenizer; 292 new IDs added; no from-scratch BPE/WordPiece training |
| Embedding resize | **Pretrained model, resized** | AfriBERTa embeddings resized to 70,298 tokens; old rows preserved, 292 new rows mean-initialized |
| MLM adaptation | **Pretrained model, MLM-adapted (full one-epoch pass)** | 771 CPU steps over all 6,161 Play train + deterministic external texts once; fixed-mask validation loss improved 5.321945 → 4.496408 on all 3 seeds |
| Aspect and sentiment heads | **Pretrained encoder, custom heads built and full-fine-tuned** | Custom PyTorch mean-pooled aspect/sentiment heads on the adapted AfriBERTa checkpoint, trained on Play `train` and selected/reported on Play `validation` (draft labels); evaluated on the frozen test split in TASK 015 (draft and student-audited views, not native gold); local Gradio prototype implemented |

In short: the **data pipeline, tokenizer extension, and custom ABSA heads are
our implementation**; the **language backbone is pretrained AfriBERTa**; the
tokenizer is an extension of the pretrained tokenizer rather than a new
tokenizer from scratch; the resized checkpoint was further adapted for one full
epoch over the MLM training pool; and the custom ABSA heads were full-fine-tuned
for validation evaluation on draft labels. TASK 013 adds a single-student audit
of 60 test labels, not a native-speaker gold set. TASK 015 evaluates the saved
checkpoint on the frozen test split (draft and audited views separately) and
adds a local Gradio demo. Native-speaker gold label review, taxonomy cleanup,
and further model improvement remain future work.

---

## 6. Algorithms, Tools, and Rationale End-to-End

| Stage | Algorithm / technique | Tool | Purpose | Why chosen | Status |
|---|---|---|---|---|---|
| 1. Collection | Continuation-token pagination, newest-first ordering, throttling/retry, `review_id` dedupe | `google-play-scraper` 1.2.7; Python | Fetch Play reviews reproducibly | Public source relevant to app reviews; works with known package IDs; open-source and lightweight | Implemented (58,659 raw reviews; 41 apps) |
| 1. External acquisition | Pinned dataset download, language mapping, SHA-256 checks | `urllib`/Python, pandas, `data/external/` manifests | Build auxiliary Amharic/Oromo corpus | Official/pinned releases; supports low-resource languages; reproducible licenses/checksums | Implemented (81,974 clean rows) |
| 2. Normalization | Unicode/regex rules for Fidel, Qubee, punctuation, noise | `scripts/textnorm.py`, Python stdlib | Reduce orthographic variation without translation | Explainable, deterministic, no extra models, preserves code-switching | Implemented |
| 2. Cleaning | Exact normalized-text dedupe; length/letter noise filters | Python | Remove boilerplate and empty/noise records | Prevents repeated short reviews from dominating training | Implemented |
| 2. LID | Script ratio + marker/suffix heuristic | `scripts/t004_build_processed.py` | Separate `am`/`om`/`en`/`mixed`/`unknown` | Transparent baseline, no model dependency | Implemented; future GlotLID/AfroLID validation planned |
| Annotation | Guideline-based multi-aspect labeling with evidence/confidence | Python validation tools + LLM-assisted batch drafting | Create draft ABSA labels for all target Play rows | Scales annotation while keeping auditable fields; native review still required | Implemented as `assistant_draft`; not human gold |
| Label audit | Deterministic hard-case-enriched sampling + offline HTML solo review | `scripts/t013_test_audit.py` (stdlib), offline HTML worksheet | Check a practical sample of test labels and document corrections | Feasible solo QA; preserves original labels and validates evidence/label contract | Implemented for 60 test rows (`student_01`): 29 approved / 25 corrected / 6 unsure; 54 verified; not native gold |
| Pre-modeling split | Seeded multi-label greedy stratification; normalized-text grouping; exact capacity targets | Python stdlib only (`random.Random(42)`, largest remainder) | Create leakage-safe frozen 70/15/15 train/validation/test manifest | Transparent, deterministic, no extra dependencies; test reserved for final evaluation | Implemented; 10 validation checks pass |
| 3. Tokenization | Official tokenizer audit; frequency × split scoring; vocabulary insertion | Hugging Face `transformers` 5.27.1, `tokenizers` 0.23.3, `sentencepiece` 0.2.3 | Reduce fragmentation on Amharic/Oromo/domain terms | Preserves pretrained tokenizer behavior and old IDs; small, auditable extension | Implemented; validation passed |
| 4a. Embedding resize | `resize_token_embeddings` to 70,298; mean-init 292 new rows; old rows preserved; save/reload smoke test | PyTorch 2.16.0+cpu, Transformers 5.27.1, Safetensors 0.8.0 | Make pretrained AfriBERTa compatible with extended tokenizer | Deterministic, auditable initialization; structural validation before any training | Implemented; 22 resize + 17 validate checks pass |
| 4b. MLM adaptation | One-epoch MLM on Play train + deterministic external sample; fixed-mask validation evaluation on seeds 42/43/44 | Hugging Face `Trainer`, `DataCollatorForLanguageModeling`, TensorBoard, CPU PyTorch | Adapt the resized checkpoint to Amharic/Oromo/domain text | Full-pool single-epoch CPU experiment with validation selection and no test leakage | Implemented: all 6,161 examples once over 771 steps; val loss 5.321945 → 4.496408 |
| 5. Modeling | Shared AfriBERTa encoder + custom mean-pooled aspect and per-aspect sentiment heads; full fine-tuning | PyTorch custom `AbsaModel`, Transformers encoder, HF-style training loop, TensorBoard | Predict aspects and polarity per aspect | Directly satisfies ABSA objective and custom-head requirement | Implemented as validation prototype (TASK 012); draft labels, frozen test reserved |
| 5. Evaluation | Aspect/sentiment precision/recall/F1, confusion matrices, support, per-language breakdown, baselines, qualitative errors | PyTorch metrics/report JSON, validation/test predictions/errors JSONL | Measure aspect and sentiment performance honestly | Matches instructor requirements and exposes language/bias gaps | Implemented for validation (draft), frozen test (draft full view + 54 verified student-audited rows); no native-speaker gold |
| 6. Deployment | Interactive review input → normalization/tokenization → aspects + sentiment | Gradio 6.34.0 local app (`scripts/t015_gradio_app.py`); optional FastAPI not implemented | Demonstrate the pipeline live | Installer-friendly interactive demo expected by instructor | Implemented local prototype and smoke-tested; online deployment not implemented |
| Experiment tracking | Training/validation loss curves and run logs | TensorBoard via TensorBoard callback/logger | Demonstrate training behavior | Required live artifact for training evidence | Implemented for TASK 011 (`runs/t011_mlm/tensorboard/`) and TASK 012 (`runs/t012_absa/tensorboard/`); W&B not configured |

### 6.1 Model adaptation and classification design

Embedding resize, full-pool one-epoch MLM adaptation, TASK 012 custom ABSA
validation prototype, TASK 013 single-student label audit, TASK 015 frozen-test
evaluation, and local Gradio demo are implemented; native-speaker gold label
review, taxonomy cleanup, and further model improvements remain proposed and
subject to task approval.

1. **Embedding resize (TASK 010 — implemented):** load the extended tokenizer
   and AfriBERTa model, resize embeddings to `len(tokenizer) = 70,298`, keep
   old row alignment, initialize the 292 new rows with the mean of existing
   input rows, save a reloadable checkpoint, and verify it with a CPU smoke
   test. Old rows and output bias preserved; new output bias set to zero.
2. **MLM adaptation (TASK 011 — implemented, full one-epoch pass):** run
   masked-language-modeling adaptation over all normalized Play `train` text
   plus the deterministic external sample; use the 463 `validation` reviews and
   fixed masks for baseline and checkpoint selection; log training/validation
   loss to TensorBoard; never use the frozen `test` split. The 771-step run
   covered all 6,161 pool texts once and improved mean validation loss from
   5.321945 to 4.496408 (-15.512%; all seeds improved). Full details are in
   `docs/research/10_mlm_adaptation.md`.
3. **Custom heads (TASK 012 — implemented validation prototype):**
   full-fine-tune the adapted AfriBERTa encoder with a custom attention-mask
   mean-pooling module, 10-output sigmoid aspect head, and 10 × 3 per-aspect
   sentiment head. Train only on the Play `train` split and select/tune only on
   Play `validation`; never touch the frozen test split. Actual run: 4 epochs,
   selected epoch 2; validation aspect macro F1 `0.3331` (default threshold) /
   `0.4014` (tuned), gold-conditioned sentiment macro F1 `0.7395`, end-to-end
   pair macro F1 `0.2020` / `0.2292` on draft labels. Full details are in
   `docs/research/11_absa_heads.md`.
4. **Evaluation (implemented for validation and frozen test in TASK 015):**
   aspect detection precision/recall/F1 and support, gold-aspect-conditioned and
   end-to-end sentiment micro/macro F1, confusion matrices, per-language
   (`am`/`om`/`mixed`) breakdowns, baselines, and qualitative error analysis
   are implemented on the 463 validation reviews and frozen 463 test reviews
   with draft labels, plus separately on the 54 verified single-student audited
   rows (6 unsure excluded). Thresholds tuned on validation make tuned metrics
   optimistic; no test labels were used for selection or tuning. These are not
   native-speaker gold results, and full label cleanup remains future work.
5. **Deployment (implemented local prototype in TASK 015):** a Gradio 6.34.0
   app shows raw vs. normalized text, tokenizer splits for complex words and
   the full model input, default and validation-tuned predicted
   aspects/sentiments, all probabilities, truncation/error handling, and a
   concise research-prototype notice pointing to the evaluation report for
   methodology and label scope. It is local-only; online deployment and
   optional FastAPI remain unimplemented.

---

## 7. Current Results Summary

### Data results

| Dataset | Records | Notes |
|---|---:|---|
| Raw Play reviews | 58,659 | 41 apps, schema `raw_v1`, immutable source files |
| Clean Play reviews | 35,734 | After normalization, exact-text dedupe, and noise filtering |
| In-target Play reviews | 3,087 | `am` 2,202 / `mixed` 365 / `om` 520 |
| External clean corpus | 81,974 | `am` 62,576 / `om` 19,398; auxiliary only |
| ABSA draft annotations | 3,087 reviews, 1,723 aspect rows | Not human ground truth; native review required |
| Student-audited test subset (`TASK 013`) | 60 test reviews; 54 verified, 6 unsure | Single student, hard-case enriched; not native gold; 403 test rows still draft |
| ABSA split manifest (`split_v1`) | 3,087 reviews | 2,161 train / 463 validation / 463 test; seed 42; test frozen |

### Tokenizer results

- Base tokenizer: AfriBERTa (`XLMRobertaTokenizer`, 70,006 tokens).
- Extended tokenizer: 70,298 tokens; 150 domain lexemes; 292 new IDs, 8 reused.
- Validation: passed content/decode and ID-integrity checks with the documented
  whitespace-only strict-decode caveat.
- Token reduction: **5.14%** on Play target; **0.23%** on the combined audit
  corpus.

### Split results

- Manifest: 3,087 reviews assigned exactly once; **2,161 train / 463
  validation / 463 test** (70/15/15, seed 42, `split_v1`).
- No review ID or exact normalized text crosses splits (0 exact normalized-text
  duplicate groups in the pool); all 10 validation checks pass and repeated
  builds are byte-identical.
- All 10 aspect classes appear in every split, with aspect counts within about
  1 row of proportional expectation and sentiment counts within about 5 rows.
  Rare-class support is explicitly small: `product_quality` 5/1/2 and
  `delivery_experience` 12/3/3 across train/validation/test.
- The `test` split is frozen for final evaluation only. Tokenizer caveat: TASK
  009 lexeme selection used all Play target rows before the split.

### Embedding resize results

- Resolved model: `XLMRobertaForMaskedLM` (`XLMRobertaConfig`, 10 layers,
  hidden size 768, tied embeddings), revision
  `231d92411ab8a99add67eda412ee948c74a4b179` (MIT).
- Tokenizer: 70,006 → **70,298**; 292 new IDs, 8 reused; old IDs unchanged.
- Embeddings: `70006×768 → 70298×768`; output LM-head bias **70,298**;
  old rows/bias preserved exactly; new rows mean-initialized; new bias zeros.
- Smoke test: finite CPU logits **`[3, 11, 70,298]`**; reload max-abs diff
  **0.0**.
- All 22 resize checks and 17 reload/validate checks passed.
- Checkpoint: `models/afriberta_extended_resized/` (local, gitignored,
  **508,762,398 bytes**).

### MLM adaptation results (TASK 011, Step 7)

- Model: resized `XLMRobertaForMaskedLM` at 70,298 tokens; unchanged extended
  tokenizer; 125,927,066 parameters; CPU `float32`.
- Training pool: 2,161 Play `train` + 4,000 deterministic external texts
  (2,000 `am`, 2,000 `om`, seed 42) = **6,161 texts**; full-pool one-epoch run
  processed **all 6,161 examples** over 771 optimizer steps (100%, 1.0 epoch)
  in **2,978.18 s (49 min 38 s)**; final optimizer step has a partial batch.
- Validation: 463 Play reviews with fixed masks for seeds 42, 43, 44;
  combined mask SHA-256
  `e999a5d60c8a6d3cf4f3c5be2f4fe259d46467fbb7095f95005b5b9dbf9c1927`;
  frozen test rows used for training/validation = **0**.
- Mean validation loss **5.321945 → 4.496408** (-0.825538, **-15.512%**);
  mean perplexity **204.78 → 89.69**. Per-seed losses improved:
  seed 42 `5.407022 → 4.558700`; seed 43 `5.200497 → 4.403842`;
  seed 44 `5.358317 → 4.526681`.
- Validation checkpoints were evaluated at steps 257 (`4.741997`),
  514 (`4.572184`), and 771 (`4.496408`).
- Best validation checkpoint: **step 771**; saved locally at
  `models/afriberta_mlm_adapted/` (gitignored; `model.safetensors` SHA-256
  `91bb995f17b6ff79c35a883ce6ff8eba678b9445069185fc274b2127858ff771`).
- Reload smoke test: finite logits `[3, 11, 70,298]`, `max_abs_diff = 0.0`;
  validation suite passed **81/81 checks**.
- TensorBoard events and metrics are local/gitignored under `runs/t011_mlm/`.
  The earlier 50-step pilot is archived locally under
  `runs/t011_mlm_pilot50/` and `models/afriberta_mlm_adapted_pilot50/`.
  This is an MLM result only, not ABSA aspect/sentiment accuracy.

### Custom ABSA head validation results (TASK 012, Step 8)

These are **draft-label validation results** on the 463 Play `validation`
reviews (260 aspect rows); frozen `test` rows used = 0. Tuned thresholds are
optimistic because they were tuned on the same validation set.

| Metric | Default threshold 0.5 | Tuned thresholds |
|---|---:|---:|
| Aspect micro P / R / F1 | 0.3085 / 0.6846 / 0.4253 | 0.4325 / 0.5423 / 0.4812 |
| Aspect macro P / R / F1 | 0.2674 / 0.5099 / 0.3331 | 0.4134 / 0.4293 / 0.4014 |
| Gold-aspect sentiment accuracy / micro F1 | 0.8346 | 0.8346 |
| Gold-aspect sentiment macro F1 | 0.7395 | 0.7395 |
| End-to-end pair micro F1 | 0.3680 | 0.4266 |
| End-to-end pair macro F1 | 0.2020 | 0.2292 |

- Gold-aspect sentiment confusion matrix (rows gold, columns predicted;
  positive/negative/neutral): `[[84, 13, 1], [9, 123, 7], [2, 11, 10]]`.
  Per-class F1: positive 0.8705, negative 0.8601, neutral 0.4878.
- Per-language default results: `am` aspect macro F1 0.3447 / gold-sentiment
  macro 0.7610 / end-to-end macro 0.2265; `mixed` 0.4505 / 0.6797 / 0.2462;
  `om` 0.3537 / 0.5648 / 0.2850.
- Baselines: all-no-aspect aspect/pair F1 = 0; majority sentiment (negative,
  oracle gold aspects) gold-sentiment accuracy/pair micro F1 0.5346, pair macro
  F1 0.2275. Aspect detection is the main end-to-end bottleneck.
- Actual training: full fine-tune, 4 epochs (early stopped), selected epoch 2 /
  step 542, 2,462.38 s training / 2,494.86 s total; validation suite passed
  174/174 checks; checkpoint and TensorBoard artifacts are local/gitignored.
  Full details: `docs/research/11_absa_heads.md`.

### Single-student test audit results (TASK 013)

- Sample: deterministic 60 test reviews — 45 `am`, 8 `om`, 7 `mixed`; 42
  mandatory low-confidence/rare-aspect hard cases + 18 core no-aspect reviews.
  Reviewer `student_01` (self-reported `am`/`om`/`mixed`); single reviewer, no
  second review or adjudication.
- Decisions: **29 approved / 25 corrected / 6 unsure**; **54 verified**.
  By language: `am` 40 verified (17 changed rows), `om` 8 (6), `mixed` 6 (2).
- Aspect coverage: draft 42 with / 18 without → final 55 with / 5 without;
  aspect rows 56 → 75 (73 verified final). Final aspect sentiment rows: 31
  negative / 9 neutral / 35 positive.
- Changes: 25 rows changed; `aspect_added` 19, `aspect_remapped` 2,
  `confidence_changed` 7, `sentiment_changed` 2, `evidence_changed` 2, plus 35
  `no_change` rows and 1 reviewer note. New aspect identities:
  `product_quality` 13, `ui` 3, `payment_experience` 2, `other` 2,
  `reliability` 1.
- Caveat: `product_quality` increased 2 → 15, with 9 additions on core
  no-aspect rows and several generic app/service reviews; decisions were not
  altered but signal guideline/taxonomy ambiguity. This is not native-speaker
  gold, not a prevalence estimate, and 403 test labels remain un-audited draft
  labels.
- Validation: `validate-response` passed 60/60; `build` wrote the subset,
  changelog, stats, and manifest; `check` reports `student_review_built` with
  protected inputs unchanged. Details: `docs/research/12_test_audit.md`.

### Frozen-test evaluation results (TASK 015, Step 9)

Evaluated the unchanged TASK 012 checkpoint on the frozen 463-review test split
with default `0.5` and TASK 012 validation-tuned thresholds. The full test view
uses AI draft labels; the 54-row student-audited view is separate and not
native-speaker gold.

| View / thresholds | Aspect micro / macro F1 | Gold-sentiment accuracy / macro F1 | Pair micro / macro F1 |
|---|---:|---:|---:|
| Full 463 draft, default 0.5 | 0.4064 / 0.2898 | 0.8276 / 0.7432 | 0.3405 / 0.2035 |
| Full 463 draft, tuned | 0.4165 / 0.2726 | 0.8276 / 0.7432 | 0.3603 / 0.1772 |
| Audited 54 verified, default 0.5 | 0.3111 / 0.2740 | 0.7260 / 0.6547 | 0.2333 / 0.1870 |
| Audited 54 verified, tuned | 0.2963 / 0.2268 | 0.7260 / 0.6547 | 0.2667 / 0.1802 |

- Gold-aspect-conditioned sentiment confusion matrices (rows gold, columns
  predicted; positive/negative/neutral): full draft
  `[[78, 16, 1], [6, 126, 10], [2, 10, 12]]` (F1 0.8619 / 0.8571 / 0.5106);
  audited `[[25, 5, 4], [4, 24, 3], [1, 3, 4]]` (F1 0.7813 / 0.7619 / 0.4211).
- Error records (counts, not unique reviews): full default 82 aspect FN / 441
  aspect FP / 29 sentiment; tuned 135 / 218 / 17; audited default 45 / 79 / 7;
  tuned 53 / 42 / 2. See `docs/research/13_final_evaluation.md`.
- Default aspect precision/recall is `0.2887 / 0.6858` full and `0.2617 /
  0.3836` audited; tuned raises precision and lowers recall. `product_quality`
  is never predicted (support 2 draft / 15 audited, with TASK 013 ambiguity) and
  `delivery_experience` has support 3. The model trails oracle-aspect
  majority-sentiment pair micro F1 (`0.5441` full, `0.4247` audited) because
  aspect errors dominate.
- `validate`, `run --overwrite`, and `check` passed; 9 outputs verified,
  protected inputs unchanged, deterministic artifacts byte-identical across two
  runs; inference 27.51 s on CPU; 5/463 examples truncated at 128 tokens.

### Local Gradio demonstration (TASK 015, Step 10)

- `scripts/t015_gradio_app.py` loads the local TASK 012 checkpoint and shows raw
  and normalized text, tokenizer pieces/IDs, default/tuned predicted aspects and
  sentiments, all probabilities, truncation/error notices, and a concise
  research-prototype notice. `serve` defaults to `http://127.0.0.1:7860`;
  inference requires no external API. `gradio==6.34.0` is pinned and `tomlkit`
  was forced from 0.15.3 to 0.14.0 by Gradio's dependency constraint.
- Smoke test passed: deterministic fixed Amharic/Oromo/mixed examples, local
  Gradio API roundtrip, tokenizer output, empty/whitespace input, exception
  handling, and long-input truncation (2,559 chars / 722 untruncated tokens →
  128 tokens). The Amharic project example returned `payment_experience:
  positive` at 0.5 and none at tuned thresholds, exposing the prototype's
  mismatch with the illustrative interpretation. Full details:
  `docs/research/14_gradio_demo.md`.

### Remaining gaps

- No native-speaker-verified gold ABSA labels; 403 test labels remain
  un-audited drafts.
- `product_quality` taxonomy/guideline ambiguity requires review, and rare
  aspects/Oromo support make per-label metrics unstable.
- The model predicts aspects/sentiments without evidence spans; no retrained
  model or second-pass labels exist (TASK 014 cancelled).
- Local Gradio only; no online deployment or FastAPI service.

---

## 8. Limitations, Risks, and Ethics

1. **Afaan Oromoo scarcity:** only 520 Play target rows were identified as
   `om`, with no distinct Oromo Play locale. External Oromo text helps
   tokenization/adaptation but is not ABSA-labeled.
2. **Language labels are heuristic:** the LID baseline is not SOTA, audit
   labels were AI-produced, and the rules were tuned on the audit sample.
   Short English fragments, transliterated Amharic, Latin Oromo, and Somali
   are known confusion sources.
3. **Draft annotation is not ground truth:** all 3,087 original ABSA records
   remain `assistant_draft`/`pending_review`. TASK 013 provides only a
   single-student audit of 60 test reviews (54 verified, 6 unsure); the other
   403 test labels are un-audited draft labels, and native-speaker validation
   (especially for Oromo/mixed and low-confidence rows) remains required before
   final ABSA evaluation claims.
4. **Aspect coverage is long-tailed:** delivery experience (18) and product
   quality (8) are extremely sparse; `other` is frequent (199) and contains
   unlisted aspects such as loans/rewards. In validation, `product_quality`
   has only 1 row and `delivery_experience` 3 rows; several aspect–sentiment
   cells have zero validation support.
5. **External domain mismatch:** external corpora are social-media/Twitter
   text and should not be reported as in-domain banking/e-commerce accuracy or
   used as an ABSA test set.
6. **Tokenizer caveats:** strict whitespace-exact decoding changes on a small
   validation subset; 72,776 fragmented word types remain; the duplicate
   `<unk>` ID quirk (IDs 3 and 4) must be checked during model resizing. The
   150 extension lexemes were also selected from all 3,087 Play target rows
   before TASK 010A, so the held-out test split is valid for model evaluation
   but is not fully independent of tokenizer selection.
7. **Split limitations:** the split is seeded/stratified rather than temporal
   or application-stratified. Only 24 of 38 applications have any test review,
   rare aspect–sentiment cells (for example `product_quality × negative`,
   `customer_service × neutral`) have zero support in one or more splits, and
   exact-text deduplication does not detect paraphrased near-duplicates.
8. **MLM adaptation is one epoch:** the 292 new embedding rows began as
   mean-initialized values, and TASK 011 adapted the model for one full epoch
   (771 CPU optimizer steps, all 6,161 training texts once). This is a single
   pass, not multi-epoch tuning or a hyperparameter search; the new
   representations are adapted but not exhaustively trained.
9. **Compliance:** no Telegram scraping was performed because of platform
   terms; no Google Maps scraping; external raw text is not redistributed in
   the repository.
10. **MLM scope and limits:** the validation loss improvement is a
    language-modeling result on 463 Play reviews with three fixed mask seeds;
    it does not establish ABSA aspect or sentiment quality. The external
    adaptation sample is social/benchmark text with possible domain mismatch,
    and sequences are truncated at 128 tokens (27 training and 4 validation
    texts).
11. **Current submission scope:** TASK 012 implements custom ABSA aspect and
    per-aspect sentiment heads; TASK 013 adds a single-student audit of 60 test
    reviews, not native-speaker gold; TASK 015 evaluates the frozen test split
    on both draft and student-audited views and provides a local Gradio demo.
    Native-speaker verification and online/FastAPI deployment have not been
    executed; reported test metrics must not be described as native gold.
12. **Aspect detection is the main bottleneck:** at default threshold 0.5 the
    aspect head has low precision (0.3085) and high recall (0.6846); tuned
    thresholds raise precision to 0.4325 but lower recall to 0.5423.
    End-to-end pair macro F1 is only 0.2020 default / 0.2292 tuned even though
    gold-conditioned sentiment macro F1 is 0.7395.
13. **Threshold and validation optimism:** per-aspect thresholds were tuned on
    the same 463 validation reviews used for reporting, and only one split and
    one seed were evaluated; tuned metrics are optimistic and validation
    estimates are uncertain. `neutral` sentiment F1 is weak (0.4878).
14. **Training scope:** full fine-tuning only (no frozen-encoder baseline), CPU
    runtime bounded to 4 completed epochs (best epoch 2), and 12 train / 4
    validation reviews truncated at 128 tokens.
15. **Deployment:** TASK 015 provides a local-only Gradio 6.34.0 prototype;
    online deployment and FastAPI do not exist. Gradio added a sizable web
    dependency stack and forced a `tomlkit` 0.15.3 → 0.14.0 downgrade. TASK
    012/015 reports and artifacts remain local/gitignored except tracked
    config/script/documentation files.
16. **Student audit limits (TASK 013):** one student reviewer, no second
    review/adjudication/agreement measure, and self-reported language coverage;
    the 60-review sample is hard-case enriched (42/60 with aspects), so rates
    are not a prevalence estimate for the 463 test reviews. Six rows are
    `unsure` and excluded from verified metrics. The audit preserved a large
    `product_quality` increase (2 → 15; 9 additions on core no-aspect rows),
    including generic app/service reviews inconsistent with the guideline
    definition; this flags taxonomy ambiguity and should be reviewed before
    treating those labels as authoritative. Original labels were not modified.
17. **Frozen-test evaluation caveats (TASK 015):** the 463-review full test view
    uses AI draft labels, while the 54 verified rows are single-student,
    hard-case-enriched, and exclude 6 unsure rows; neither is native gold. Test
    metrics are frozen-checkpoint evaluations without confidence intervals or
    repeated seeds. Gold-aspect-conditioned sentiment macro F1 is 0.7432 full
    draft / 0.6547 audited, but end-to-end pair macro F1 is only 0.2035 / 0.1870
    default because aspect detection dominates errors. Tuned thresholds lower
    macro aspect F1 on both test views (0.2898 → 0.2726 full; 0.2740 → 0.2268
    audited) despite raising precision.
18. **Model and demo weaknesses:** `product_quality` has zero predicted aspects
    in both views, `delivery_experience` has support 3, neutral sentiment F1 is
    weak (0.5106 full / 0.4211 audited under gold aspects), and errors include
    missed payment/reliability aspects under tuned thresholds, polarity
    inversions, and aspect spillover on code-switched/mixed reviews. The model
    predicts no evidence spans; 5/463 test inputs were truncated at 128 tokens;
    the Gradio app is local-only and was verified through CLI/API smoke tests,
    not online deployment or committed screenshots.

---

## 9. Reproducibility and Repository Map

### Environment

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.lock` records the full pinned environment. The tokenizer,
embedding-resize, MLM, and ABSA-head work uses `torch==2.16.0+cpu` (CPU wheel
index), `transformers`, `tokenizers`, `safetensors`, `sentencepiece`,
`protobuf`, `accelerate==1.16.0`, and `tensorboard==2.22.0`; Play collection
uses `google-play-scraper`; data utilities use `pandas`. TASK 012 added no new
dependencies. TASK 015 added `gradio==6.34.0` (and its web-stack dependencies,
including `gradio_client==2.7.2`, `fastapi==0.168.5`, `uvicorn==0.58.0`,
`starlette==1.11.2`, `httpx==0.29.0`, and other newly installed packages) and
regenerated `requirements.lock`; Gradio's `<0.15.0` constraint forced
`tomlkit` 0.15.3 → 0.14.0. Verify the installed environment with
`.venv/bin/pip check` before a fresh run.

### Key commands

```bash
# Stage 1 — Play Store collection (raw data; incremental)
.venv/bin/python scripts/t003_collect_play.py --max-per-variant 200000

# External benchmarks (pinned sources; raw/corpus gitignored)
.venv/bin/python scripts/t005_fetch_external.py
.venv/bin/python scripts/t005_fetch_external.py --verify

# Stage 2 — normalization, cleaning, heuristic language ID
.venv/bin/python scripts/t004_build_processed.py
.venv/bin/python scripts/t004_audit_language.py --make
.venv/bin/python scripts/t004_audit_language.py --score

# ABSA draft annotation outputs
.venv/bin/python scripts/t008_annotation_tools.py make-pool
.venv/bin/python scripts/t008_annotation_tools.py validate

# TASK 013 — single-student test label audit
.venv/bin/python scripts/t013_test_audit.py prepare
.venv/bin/python scripts/t013_test_audit.py validate-response
.venv/bin/python scripts/t013_test_audit.py build
.venv/bin/python scripts/t013_test_audit.py check

# Pre-modeling split — deterministic 70/15/15 manifest and validation
.venv/bin/python scripts/t010a_make_split.py make
.venv/bin/python scripts/t010a_make_split.py validate

# Stage 3 — tokenizer audit, selection, extension, validation
.venv/bin/python scripts/t009_extend_tokenizer.py audit
.venv/bin/python scripts/t009_extend_tokenizer.py select
.venv/bin/python scripts/t009_extend_tokenizer.py extend
.venv/bin/python scripts/t009_extend_tokenizer.py validate

# Step 6 — resize AfriBERTa embeddings for the extended tokenizer
.venv/bin/python scripts/t010_resize_embeddings.py resize
.venv/bin/python scripts/t010_resize_embeddings.py validate

# Step 7 — full-pool one-epoch AfriBERTa MLM adaptation and validation
.venv/bin/python scripts/t011_mlm_adapt.py run \
  --config configs/t011_mlm_adaptation.toml
.venv/bin/python scripts/t011_mlm_adapt.py validate \
  --config configs/t011_mlm_adaptation.toml
.venv/bin/tensorboard --logdir runs/t011_mlm/tensorboard

# Step 8 — custom ABSA aspect/sentiment heads and validation
.venv/bin/python scripts/t012_absa_heads.py run \
  --config configs/t012_absa_heads.toml
.venv/bin/python scripts/t012_absa_heads.py validate \
  --config configs/t012_absa_heads.toml
.venv/bin/tensorboard --logdir runs/t012_absa/tensorboard

# Step 9 — frozen-test evaluation, both label views, and error analysis
.venv/bin/python scripts/t015_final_eval.py validate \
  --config configs/t015_final_eval_demo.toml
.venv/bin/python scripts/t015_final_eval.py run --overwrite \
  --config configs/t015_final_eval_demo.toml
.venv/bin/python scripts/t015_final_eval.py check \
  --config configs/t015_final_eval_demo.toml

# Step 10 — local Gradio demo and deterministic smoke test
.venv/bin/python scripts/t015_gradio_app.py serve \
  --config configs/t015_final_eval_demo.toml
.venv/bin/python scripts/t015_gradio_app.py smoke \
  --config configs/t015_final_eval_demo.toml \
  --output runs/t015_final_eval/gradio_smoke.json
```

### Repository layout

```
.
├── AGENTS.md                 project context and working rules
├── TASK.md                   current task (TASK 015 completed and committed)
├── PROGRESS.md               completed-task log, decisions, and limitations
├── README.md                 project front page and quick start
├── configs/                  tracked TOML configs (external, split, tokenizer, resize, MLM, ABSA heads, test audit, final eval/demo)
├── data/
│   ├── raw/                  immutable Play/probe raw data and checksums
│   ├── external/             pinned external manifests/checksums
│   ├── processed/            cleaned Play and external data summaries
│   ├── annotation/           ABSA draft pool/labels plus TASK 013 audit sample/results
│   └── splits/               frozen split manifest and validation statistics
├── docs/
│   ├── final_report.md       this end-to-end documentation
│   ├── research/             stage research reports 01–14
│   ├── annotation/           annotation guidelines, audit, test-audit protocol
│   └── presentation/         speaker notes and project overview handout
├── models/                   tracked model cards; resized/MLM/ABSA checkpoints gitignored
├── runs/                     local gitignored TensorBoard events, masks, manifests, predictions, reports, and smoke tests
├── tokenizer/                tokenizer audit, candidates, extension metadata/artifacts
└── scripts/                  collection, cleaning, annotation, audit, split, tokenizer, resize, MLM, ABSA, evaluation, and Gradio scripts
```

### Supporting reports

- `docs/research/01_data_sources.md` — source research and strategy
- `docs/research/02_play_probe.md` — Play Store language probe
- `docs/research/03_collection.md` — Play collection method and API ceiling
- `docs/research/04_normalization.md` — normalization, cleaning, LID audit
- `docs/research/05_external_data.md` — external Amharic/Oromo acquisition
- `docs/research/06_play_expansion.md` — expansion from 5 to 41 apps
- `docs/research/07_tokenizer.md` — tokenizer audit, extension, and limitations
- `docs/research/08_split.md` — deterministic ABSA split, checks, and caveats
- `docs/research/09_embedding_resize.md` — AfriBERTa embedding resize, checks, and checkpoint
- `docs/research/10_mlm_adaptation.md` — full-pool one-epoch MLM adaptation, fixed masks, metrics, logs, and limitations
- `docs/research/11_absa_heads.md` — custom ABSA heads, training, validation metrics, confusion matrices, error analysis, and limitations
- `docs/research/12_test_audit.md` — TASK 013 single-student test audit sample, decisions, changes, and limitations
- `docs/research/13_final_evaluation.md` — TASK 015 frozen-test evaluation, metrics, error analysis, caveats, and validation evidence
- `docs/research/14_gradio_demo.md` — TASK 015 local Gradio demo design, smoke-test results, dependencies, and limitations
- `docs/annotation/guidelines.md` — ABSA label definitions and rules
- `docs/annotation/annotation_report.md` — draft label statistics and QA audit
- `docs/annotation/test_audit_protocol.md` — TASK 013 solo-review workflow and edge-case rules
- `docs/presentation/ABSA_Presentation.md` — slide-by-slide speaker notes
- `docs/presentation/ABSA_Project_Overview.docx` — standalone project overview handout
- `models/README.md` and `models/*/README.md` — collection and per-checkpoint model cards

### Dataset attribution and licenses

- **AfriSenti:** CC BY 4.0; cite Muhammad et al. (2023), *AfriSenti: A Twitter
  Sentiment Analysis Benchmark for African Languages*, EMNLP 2023 /
  SemEval-2023 Task 12.
- **EthioEmo:** MIT; cite Belay et al. (2025).
- **EthioSenti / EthioHate:** MIT (EthioNLP).
- **AfriBERTa tokenizer/model:** `castorini/afriberta_large`, MIT, revision
  pinned in `configs/t009_tokenizer.toml` and
  `configs/t010_embedding_resize.toml`.

Raw external payloads and the derived external corpus are gitignored and can
be regenerated with the pinned fetch script. The resized, MLM-adapted, and
ABSA-head model checkpoints and `runs/` artifacts are also gitignored because
they are large; they are regenerated with the pinned resize, MLM, ABSA, and TASK 015
evaluation/demo scripts. Model cards in `models/README.md` and
`models/*/README.md` are tracked and document checkpoint roles, hashes, usage,
and limitations. TASK 015 test artifacts are also local/gitignored and
can be reproduced with `scripts/t015_final_eval.py` and `t015_gradio_app.py`. Play raw data remains in the repository as immutable source-of-truth
evidence, with
checksums.

---

## 10. Conclusion

At this point, this project has built a reproducible end-to-end ABSA research
prototype for Amharic and Afaan Oromoo:

- **58,659** authentic Play Store reviews from **41** Ethiopian apps;
- **35,734** cleaned Play reviews, including **3,087** in-target reviews;
- **81,974** cleaned auxiliary Amharic/Oromo texts;
- **3,087** structured draft ABSA annotations with **1,723** aspect rows;
- a **single-student audit** of **60 test reviews** (`TASK 013`): 29 approved /
  25 corrected / 6 unsure, 54 verified for metrics, and 403 test labels still
  un-audited draft labels (not native-speaker gold);
- a deterministic, leakage-checked **2,161 / 463 / 463** split manifest
  (`split_v1`, seed 42) with the test split frozen for final evaluation;
- an audited and validated **AfriBERTa tokenizer extension** (70,006 → 70,298)
  with a **5.14%** Play-domain token reduction;
- a validated **resized AfriBERTa checkpoint** (70,298 × 768 embeddings,
  22 resize checks + 17 reload/validate checks, finite `[3, 11, 70,298]` CPU
  smoke logits);
- a locally saved **MLM-adapted checkpoint** from one full epoch (771 CPU
  steps) over all 6,161 training texts once; fixed-mask validation loss
  improved **5.321945 → 4.496408** (-15.512%; all 3 seeds improved; 81/81
  validation checks passed), with TensorBoard events and run artifacts under
  `runs/t011_mlm/`;
- a locally saved **custom ABSA head checkpoint** full-fine-tuned for 4 epochs
  (selected epoch 2) on the 2,161 Play `train` reviews and evaluated on the
  463 Play `validation` reviews (validation draft-label aspect macro F1
  **0.3331** default / **0.4014** tuned; gold-conditioned sentiment macro F1
  **0.7395**; pair macro F1 **0.2020 / 0.2292**; 174/174 checks passed);
- a **frozen-test evaluation** of that unchanged checkpoint with two separate
  views: all 463 reviews with AI draft labels (default aspect micro/macro F1
  **0.4064 / 0.2898**, gold-conditioned sentiment macro F1 **0.7432**, pair
  micro/macro F1 **0.3405 / 0.2035**) and the 54 verified student-audited rows
  (aspect **0.3111 / 0.2740**, gold-conditioned sentiment **0.7260 / 0.6547**,
  pair **0.2333 / 0.1870**), plus tuned-threshold results, confusion matrices,
  baselines, per-language/aspect breakdowns, and error analysis;
- a **local Gradio 6.34.0 demonstration** (`scripts/t015_gradio_app.py`) showing
  raw/normalized text, tokenizer pieces/IDs, default/tuned predictions,
  probabilities, truncation/error handling, and a concise research-prototype
  notice; the smoke test passed deterministic fixed-example and local
  API-roundtrip checks.

The remaining work requires separate approval: native-speaker/taxonomy label
verification and gold-set construction (starting with `product_quality` and
rare aspects), further model or calibration improvements selected strictly on
validation, evidence-span support if required, and optional online deployment.
No claim of native-speaker-gold performance should be made from the current
draft or single-student-audited test results.
