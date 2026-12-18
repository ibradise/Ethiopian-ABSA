# TASK 008 — ABSA Draft Annotation Report

**Date:** 2026-12-10
**Status:** Completed — **approved 2026-12-19**
**Labels:** `assistant_draft` / `pending_review` — **not ground truth**

## 1. Scope

- Source: `data/processed/play/reviews.jsonl` (TASK 007 output).
- In-target pool: **3,087** reviews — Amharic **2,202**, Afaan Oromoo
  **520**, mixed **365**.
- One annotation per review; each review can have 0..n aspects.
- External benchmark corpus (81,974 rows) was **not** annotated.
- Star ratings were not used as labels (and are not in the annotation pool).

## 2. Output files

| File | Rows | Purpose |
|---|---|---|
| `data/annotation/annotation_pool.jsonl` | 3,087 | 3 in-target languages, raw + normalized text |
| `data/annotation/absa_annotations.jsonl` | 3,087 | nested draft labels (source of truth) |
| `data/annotation/absa_annotations.tsv` | 3,394 data rows | flat review table (`none` row for no-aspect) |
| `data/annotation/annotation_stats.json` | — | coverage, aspect/sentiment/confidence counts |
| `docs/annotation/guidelines.md` | — | aspect definitions, sentiment/evidence rules |
| `scripts/t008_annotation_tools.py` | — | `make-pool`, `merge`, `validate`, `validate-batch` |

Schema per nested record:

```json
{"review_id":"...", "application":"...", "language":"am",
 "aspects":[{"aspect":"ui","sentiment":"positive","evidence":"...","confidence":"high"}],
 "annotator":"assistant_draft", "annotation_version":"absa_v1",
 "review_status":"pending_review"}
```

`other` aspects include a short `note` (e.g. `loan`, `transaction history`).

## 3. How labels were produced

1. Pool built by `make-pool`; 3,087 reviews split into 9 language-homogeneous
   batches (6 Amharic, 1 mixed, 2 Oromo).
2. Each batch was annotated against `guidelines.md` by a separate LLM agent
   pass with strict JSONL output; no keyword-only auto-labeler.
3. Every batch was checked with `validate-batch` (coverage, schema, exact
   evidence substring, metadata match) before merging.
4. Merged output checked with `validate` (3,087 unique reviews, 3,087 valid
   records, flat TSV + stats export).
5. Independent 120-row audit (60 Amharic / 30 mixed / 30 Oromo, seed 2026)
   was run; flagged issues were reviewed and 14 sample rows were cleaned
   (mostly removing aspect labels from generic praise/complaints, one missed
   transfer failure added, one `other`→`ui` remap).

## 4. Final label statistics

### Coverage

| Language | Reviews | With aspect | No aspect | Aspect rows |
|---|---:|---:|---:|---:|
| am | 2,202 | 1,030 | 1,172 | — |
| mixed | 365 | 216 | 149 | — |
| om | 520 | 170 | 350 | — |
| **Total** | **3,087** | **1,416** | **1,671** | **1,723** |

- 45.9% of reviews have ≥1 aspect; 54.1% are generic/no-feature.
- Mean aspects per review with aspect: 1.22.

### Aspect distribution

| Aspect | Count | Positive | Negative | Neutral |
|---|---:|---:|---:|---:|
| app_performance | 484 | 138 | 320 | 26 |
| ui | 341 | 285 | 41 | 15 |
| reliability | 287 | 35 | 250 | 2 |
| other | 199 | 29 | 99 | 71 |
| payment_experience | 151 | 29 | 98 | 24 |
| security | 114 | 49 | 54 | 11 |
| transaction_speed | 64 | 44 | 18 | 2 |
| customer_service | 57 | 13 | 43 | 1 |
| delivery_experience | 18 | 3 | 15 | 0 |
| product_quality | 8 | 3 | 4 | 1 |
| **Total** | **1,723** | **628** | **942** | **153** |

- Confidence: high **593**, medium **956**, low **174**.
- Reviews with at least one low-confidence aspect: **174** (5.6%).
- Dominant complaints: `reliability` (250 negative), `app_performance`
  (320 negative), `payment_experience` (98 negative). Dominant praise:
  `ui` (285 positive), `app_performance` (138 positive), `security`
  /`transaction_speed` positive (49 / 44).

## 5. QA audit (before cleanup)

- 120 sampled rows: **106/120 fully OK (88.3%)**; 14 rows flagged, all minor,
  no major errors.
- Aspect rows in sample: 56; **43 OK (76.8%)**.
- Empty-label rows in sample: 64; **63 OK**.
- Main error type: over-labeling generic praise/complaints (10 rows);
  aspect mapping slips (3), bad evidence (2), missed aspect (1); polarity
  errors: 0.
- Language pattern: Amharic 5 flagged, mixed 4, Oromo 5 — Oromo was weakest
  (5/11 sampled Oromo aspect rows flagged), mostly generic-praise over-labeling
  and unclear text.
- **Post-cleanup re-audit was not performed**; audit results are diagnostic,
  not a second gold standard.

## 6. Known limitations / review guidance

- All labels are LLM-generated drafts by a non-native speaker; **native review
  is required** before using them as training data.
- Conservative convention: generic praise/complaint with no identifiable feature
  gets `aspects: []`, but this boundary is subjective; especially Oromo/mixed
  short texts vary between `[]`, `ui`, and `app_performance`.
- `neutral` is used for factual statements, questions, and balanced/unclear
  polarity; sometimes a clearly mixed review was split into aspects instead.
- `other` absorbs genuine un-listed features (loan, rewards, transaction
  history, data packages, lottery, etc.); taxonomy may need adding `loan`
  / `rewards` as first-class aspects later.
- Sarcasm, profanity, and heavily garbled/OCR-like reviews were labeled
  `low` confidence or `[]`; these should be checked first during review.
- Evidence strings are validated verbatim substrings, but a traceable quote can
  still be the wrong evidence for an aspect (2 audit cases).

## 7. Recommended next step

- Annotation files approved; proceed to **TASK 009 — custom subword tokenizer**
  (BPE/WordPiece on Play + external normalized text, with Amharic/Oromo split
  inspection) when the user defines it.
- Optional pre-tokenizer cleanup: native review of 174 low-confidence reviews
  and a small Oromo/mixed sample; decide whether `loan`/`rewards` become
  separate aspects.
