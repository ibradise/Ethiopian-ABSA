# Aspect-Based Sentiment Analysis for Ethiopian E-Commerce & Banking

**Project documentation and implementation report**

**Author:** Ibrahim Muhaba<br>
**Date:** 2026-12-22

## Status of This Submission

This repository currently contains the completed **data collection, cleaning,
draft annotation, tokenizer-extension, deterministic split-manifest, and
AfriBERTa embedding-resize** work. MLM adaptation, ABSA classification heads,
evaluation, and deployed demo are **planned but not yet implemented**.

This distinction is important: this report describes the engineering that was
actually executed, and clearly labels later stages as planned work. No model
accuracy, F1 score, confusion matrix, MLM curve, or live Gradio demonstration
is claimed for stages that have not been run.

| Pipeline stage | Current status | Main result |
|---|---|---|
| Stage 1 — Data collection | Implemented | 58,659 raw Play Store reviews from 41 Ethiopian apps; 81,974 cleaned external Amharic/Oromo rows |
| Stage 2 — Normalization, cleaning, language ID | Implemented | 35,734 cleaned Play rows; 3,087 in-target Amharic/Oromo/mixed reviews |
| ABSA draft annotation | Implemented as draft | 3,087 annotated reviews; 1,723 aspect rows with polarity and evidence |
| Stage 3 — Tokenization | Implemented | Official AfriBERTa tokenizer audited and extended: 70,006 → 70,298 tokens |
| Pre-modeling — ABSA split | Implemented | Deterministic 70/15/15 manifest (2,161 / 463 / 463), seed 42, test frozen |
| Stage 4 — Embedding resize | Implemented | AfriBERTa embeddings resized 70,006×768 → 70,298×768; 292 new rows mean-initialized; reload verified |
| Stage 4 — MLM adaptation | Not implemented | Planned: bounded AfriBERTa MLM adaptation on train + external text, validation-tracked |
| Stage 5 — Evaluation | Not implemented | Planned: F1/precision/recall, confusion matrices, error analysis |
| Stage 6 — Deployment | Not implemented | Planned: Gradio interface; optional FastAPI |

Detailed stage reports are in `docs/research/01_data_sources.md` through
`docs/research/09_embedding_resize.md`, and annotation documentation is in
`docs/annotation/`.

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

| Required area | Required tools/techniques | What was used or planned |
|---|---|---|
| Data collection | Play Store Scraper, BeautifulSoup, Scrapy, Telethon, EthioNLP, Hugging Face | Play Store via `google-play-scraper`; external corpora from pinned Hugging Face/GitHub releases including EthioNLP datasets; Telethon evaluated but rejected due to platform ToS. BeautifulSoup/Scrapy were not required for the Play API-based collection. |
| Normalization | Amharic Fidel normalization, Qubee normalization, noise removal, code-switching handling | Deterministic rules in `scripts/textnorm.py` and `scripts/t004_build_processed.py`; code-switched text preserved |
| Tokenization | Custom BPE/WordPiece or vocabulary extension using Hugging Face Tokenizers | Official AfriBERTa tokenizer extended with 150 domain lexemes using Hugging Face `transformers`/`tokenizers`; no from-scratch tokenizer |
| Fine-tuning/adaptation | AfriBERTa, XLM-RoBERTa, MLM adaptation/PEFT, Hugging Face Trainer, PyTorch | AfriBERTa tokenizer used; embedding resize implemented with PyTorch 2.16.0+cpu (`XLMRobertaForMaskedLM`); MLM adaptation/PEFT and Trainer planned, not yet implemented |
| Evaluation | F1, precision, recall, confusion matrix, qualitative analysis | Planned, not yet implemented |
| Deployment | Gradio/Streamlit, optionally FastAPI | Gradio planned, not yet implemented |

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
provide additional Amharic and Oromo text for **tokenizer work and planned MLM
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

This step adds a usable resized checkpoint but does **not** adapt or train the
new rows.

---

## 5. Pretrained or Built From Scratch?

| Component | Built from scratch or pretrained? | Explanation |
|---|---|---|
| Raw Play Store data | Collected by this project | Public Google Play reviews fetched with `google-play-scraper`; not generated or translated |
| External Amharic/Oromo data | Existing public datasets | Pinned releases from AfriSenti, EthioSenti, EthioEmo, EthioHate; cleaned locally |
| Cleaning/normalization pipeline | Built by this project | Deterministic Python rules; no learned model |
| Language-ID baseline | Built by this project | Rule-based heuristic; not a pretrained LID model |
| ABSA draft labels | Created by this project, model-assisted | Structured LLM-assisted drafting under guidelines; requires native-speaker verification |
| AfriBERTa backbone | **Pretrained** | `castorini/afriberta_large`; not trained from scratch |
| Tokenizer | **Pretrained tokenizer, extended** | Base AfriBERTa tokenizer; 292 new IDs added; no from-scratch BPE/WordPiece training |
| Embedding resize | **Pretrained model, resized** | AfriBERTa embeddings resized to 70,298 tokens; old rows preserved, 292 new rows mean-initialized |
| MLM adaptation | Planned, not implemented | Will further adapt the resized pretrained AfriBERTa; not yet run |
| Aspect and sentiment heads | Planned, not implemented | Custom heads on top of AfriBERTa planned for Stage 4/5; no head training yet |

In short: the **data pipeline and tokenizer extension are our implementation**;
the **language backbone is pretrained AfriBERTa**; the tokenizer is an
extension of the pretrained tokenizer rather than a new tokenizer from scratch;
the saved resized checkpoint is structurally prepared but untrained; and the
MLM adaptation/classification heads are future work.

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
| Pre-modeling split | Seeded multi-label greedy stratification; normalized-text grouping; exact capacity targets | Python stdlib only (`random.Random(42)`, largest remainder) | Create leakage-safe frozen 70/15/15 train/validation/test manifest | Transparent, deterministic, no extra dependencies; test reserved for final evaluation | Implemented; 10 validation checks pass |
| 3. Tokenization | Official tokenizer audit; frequency × split scoring; vocabulary insertion | Hugging Face `transformers` 5.27.1, `tokenizers` 0.23.3, `sentencepiece` 0.2.3 | Reduce fragmentation on Amharic/Oromo/domain terms | Preserves pretrained tokenizer behavior and old IDs; small, auditable extension | Implemented; validation passed |
| 4a. Embedding resize | `resize_token_embeddings` to 70,298; mean-init 292 new rows; old rows preserved; save/reload smoke test | PyTorch 2.16.0+cpu, Transformers 5.27.1, Safetensors 0.8.0 | Make pretrained AfriBERTa compatible with extended tokenizer | Deterministic, auditable initialization; structural validation before any training | Implemented; 22 resize + 17 validate checks pass |
| 4b. MLM adaptation | Bounded masked-language-modeling adaptation on train + external text | Planned: Hugging Face Transformers/Trainer; PEFT if needed | Adapt pretrained AfriBERTa to domain/languages | Use pretrained representation rather than training from scratch; resource-conscious adaptation | **Not implemented** |
| 5. Modeling | Shared AfriBERTa encoder + custom aspect and per-aspect sentiment heads | Planned: PyTorch custom modules | Predict aspects and polarity per aspect | Directly satisfies ABSA objective and custom-head requirement | **Not implemented** |
| 5. Evaluation | Precision/recall/F1, confusion matrices, per-language and qualitative error analysis | Planned: scikit-learn/metrics, reports/plots | Measure aspect and sentiment performance honestly | Matches instructor requirements and exposes language/bias gaps | **Not implemented** |
| 6. Deployment | Interactive review input → normalization/tokenization → aspects + sentiment | Planned: Gradio (Streamlit alternative), optional FastAPI | Demonstrate the pipeline live | Installer-friendly interactive demo expected by instructor | **Not implemented** |
| Experiment tracking | Loss curves and run logs | Planned: TensorBoard or W&B | Demonstrate training behavior | Required live artifact for training evidence | **Not implemented** |

### 6.1 Model adaptation and classification design

The embedding resize is implemented; the remaining steps are proposed and
subject to task approval.

1. **Embedding resize (TASK 010 — implemented):** load the extended tokenizer
   and AfriBERTa model, resize embeddings to `len(tokenizer) = 70,298`, keep
   old row alignment, initialize the 292 new rows with the mean of existing
   input rows, save a reloadable checkpoint, and verify it with a CPU smoke
   test. Old rows and output bias preserved; new output bias set to zero.
2. **MLM adaptation:** run a bounded masked-language-modeling adaptation on
   normalized Play text from the `train` split plus external text; use
   `validation` for model/checkpoint choices and never use the frozen `test`
   split for MLM adaptation or tuning. Log loss curves. PyTorch 2.16.0+cpu is
   now installed and pinned; adaptation has not yet been run.
3. **Custom heads:** use the AfriBERTa encoder as the shared backbone and add
   custom classification heads for aspect identification and per-aspect
   sentiment (`positive`/`negative`/`neutral`). The exact multi-label vs.
   span-tagging formulation will be finalized before training; any evaluation
   must report aspect-level and per-language results separately.
4. **Evaluation:** aspect detection F1/precision/recall, aspect-sentiment F1 and
   confusion matrices, per-language (`am`/`om`/`mixed`) breakdowns, and
   qualitative error analysis on false aspects, polarity errors, and Oromo
   limitations.
5. **Deployment:** a Gradio demo showing raw vs. normalized text, tokenizer
   splits for complex words, and predicted aspects/sentiment; Streamlit is an
   acceptable alternative and FastAPI is optional.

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

### What is not yet available

- No MLM adaptation has been run; no MLM loss curves or adaptation metrics
  exist yet.
- No aspect or sentiment classification head has been trained.
- No test F1, precision, recall, or confusion matrix exists yet.
- No Gradio/Streamlit/FastAPI application exists yet.

---

## 8. Limitations, Risks, and Ethics

1. **Afaan Oromoo scarcity:** only 520 Play target rows were identified as
   `om`, with no distinct Oromo Play locale. External Oromo text helps
   tokenization/adaptation but is not ABSA-labeled.
2. **Language labels are heuristic:** the LID baseline is not SOTA, audit
   labels were AI-produced, and the rules were tuned on the audit sample.
   Short English fragments, transliterated Amharic, Latin Oromo, and Somali
   are known confusion sources.
3. **Draft annotation is not ground truth:** all ABSA records remain
   `assistant_draft`/`pending_review`; native-speaker validation, especially
   for Oromo/mixed and low-confidence rows, is required before training.
4. **Aspect coverage is long-tailed:** delivery experience (18) and product
   quality (8) are extremely sparse; `other` is frequent (199) and contains
   unlisted aspects such as loans/rewards.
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
8. **Embedding initialization is untrained:** the 292 new embedding rows use
   the mean of existing rows and the new LM-head bias entries are zero. These
   values are deterministic placeholders for later adaptation, not learned
   representations.
9. **Compliance:** no Telegram scraping was performed because of platform
   terms; no Google Maps scraping; external raw text is not redistributed in
   the repository.
10. **Current submission scope:** MLM adaptation, classification heads,
    evaluation, and deployment have not been executed. Any future report must
    add actual metrics and results rather than treating this planned pipeline
    as completed work.

---

## 9. Reproducibility and Repository Map

### Environment

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.lock` records the full pinned environment. The tokenizer and
embedding-resize work uses `torch==2.16.0+cpu` (CPU wheel index),
`transformers`, `tokenizers`, `safetensors`, `sentencepiece`, and `protobuf`;
Play collection uses `google-play-scraper`; data utilities use `pandas`.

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
```

### Repository layout

```
.
├── AGENTS.md                 project context and working rules
├── TASK.md                   current task (TASK 010 completed, committed)
├── PROGRESS.md               completed-task log, decisions, and limitations
├── README.md                 project front page and quick start
├── configs/                  tracked TOML configuration for Stages 2, external, split, tokenizer, resize
├── data/
│   ├── raw/                  immutable Play/probe raw data and checksums
│   ├── external/             pinned external manifests/checksums
│   ├── processed/            cleaned Play and external data summaries
│   ├── annotation/           ABSA draft pool, labels, and statistics
│   └── splits/               frozen split manifest and validation statistics
├── docs/
│   ├── final_report.md       this end-to-end documentation
│   ├── research/             stage research reports 01–09
│   └── annotation/           annotation guidelines and audit report
├── models/                   local gitignored resized checkpoint
├── tokenizer/                tokenizer audit, candidates, extension metadata/artifacts
└── scripts/                  collection, cleaning, annotation, split, tokenizer, resize scripts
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
- `docs/annotation/guidelines.md` — ABSA label definitions and rules
- `docs/annotation/annotation_report.md` — draft label statistics and QA audit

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
be regenerated with the pinned fetch script. The resized model checkpoint is
also gitignored because it is large; it is regenerated with the pinned resize
script. Play raw data remains in the repository as immutable source-of-truth
evidence, with checksums.

---

## 10. Conclusion

At this point, this project has built a reproducible Phase 1 foundation for
Amharic/Afaan Oromoo ABSA:

- **58,659** authentic Play Store reviews from **41** Ethiopian apps;
- **35,734** cleaned Play reviews, including **3,087** in-target reviews;
- **81,974** cleaned auxiliary Amharic/Oromo texts;
- **3,087** structured draft ABSA annotations with **1,723** aspect rows;
- a deterministic, leakage-checked **2,161 / 463 / 463** split manifest
  (`split_v1`, seed 42) with the test split frozen for final evaluation;
- an audited and validated **AfriBERTa tokenizer extension** (70,006 → 70,298)
  with a **5.14%** Play-domain token reduction;
- a validated **resized AfriBERTa checkpoint** (70,298 × 768 embeddings,
  22 resize checks + 17 reload/validate checks, finite `[3, 11, 70,298]` CPU
  smoke logits).

The next approved stages must use the saved resized checkpoint to perform
bounded MLM adaptation using train and validation only (never the frozen test
split), train custom aspect/sentiment heads, report quantitative and
qualitative evaluation, validate draft labels with native speakers where
possible, and provide an interactive Gradio demonstration.
