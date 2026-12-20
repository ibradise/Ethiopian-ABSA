# Pre-Modeling Data Governance — Deterministic ABSA Train/Validation/Test Split (TASK 010A)

**Date:** 2026-12-20  
**Status:** Implemented — awaiting user review (not committed)  
**Scope:** Split the 3,087 draft-annotated in-target Play reviews into frozen train/validation/test partitions. No model resize, MLM adaptation, tokenizer change, annotation change, or raw/processed data change was performed.

## Summary

- Split **3,087** annotated reviews into **2,161 train / 463 validation / 463 test** (exact 70/15/15) using split version `split_v1`, seed **42**, and only the Python standard library.
- Unit of assignment is one review (`review_id`); all aspects of a review stay in the same split. Exact duplicate normalized text is grouped before assignment; the current pool has **0** duplicate normalized-text groups.
- No `review_id` or normalized text occurs in more than one split. All **10** structural validation checks pass.
- Language, has-aspect, aspect, and sentiment distributions remain close to proportional (aspect counts within about 1 row of proportional expectation; sentiment counts within about 5 rows). All 10 aspects appear in all three splits, but the rare classes are very small — see the explicit rare-class table below.
- Manifest and statistics are deterministic: repeated execution produces byte-identical outputs. The test split is marked **frozen** for final evaluation only.

## 1. Inputs, Outputs, and Contract

| Artifact | Path | Rows | SHA-256 |
|---|---|---:|---|
| Annotation labels (read-only) | `data/annotation/absa_annotations.jsonl` | 3,087 | `3f8d480ec0cfea424775f59b7db73e8a51677276d2f12bd5a4451728bcfe7de4` |
| Annotation pool (read-only) | `data/annotation/annotation_pool.jsonl` | 3,087 | `8da8cd6e6cf972cfa9bf7fb1f766854843137a9b82107829246c195cee271949` |
| Split config | `configs/t010a_split.toml` | — | `ceb5e0752c45a9d43669eb0161ecaea3105a4212b18db03fdc308ce1d654b6aa` |
| Split manifest | `data/splits/absa_splits.jsonl` | 3,087 | `6178fddeadcfd03244ca430fb69daa172ae438f82eed2af3a4e3b00806c03e5b` |
| Split statistics | `data/splits/split_stats.json` | — | `7c23d5fbb1596e4c85d390d638b7eaaa2707c98e69d6785f3a9bd787e163d7cc` |

The manifest is JSONL. Each row contains at minimum:

- `review_id` — join key to the annotation pool and labels;
- `split` — `train`, `validation`, or `test`;
- `language` — copied from the pool/annotation record (`am`, `om`, or `mixed`);
- `application` — copied from the pool/annotation record;
- `has_aspect` — boolean (`aspects` is non-empty);
- `split_version` — `split_v1`.

The manifest intentionally does not duplicate review text or aspect labels. Join it on `review_id` to the annotation pool and `data/annotation/absa_annotations.jsonl`.

`data/splits/split_stats.json` records version, seed, ratios, config/source/manifest hashes, frozen split names, all checks, and counts by split for language, aspect presence, aspect, sentiment, confidence, application, and aspect × sentiment.

## 2. Splitting Method and Rationale

### 2.1 Review-level and duplicate-text grouping

- The assignment unit is `review_id`, so all multi-label aspects and per-aspect sentiments for a review remain together.
- Reviews are grouped by exact `normalized_text` before assignment; if duplicates existed, the entire group would receive one split. There are zero duplicate groups in the current in-target pool, so all groups are singletons.
- The manifest is sorted deterministically by `(split order, review_id)` and serialized with sorted JSON keys.

### 2.2 Stratification labels

For each review, the splitter builds the following multi-label set:

- `language:<am|om|mixed>`
- `has_aspect:<yes|no>`
- `aspect:<aspect>` for each annotated aspect
- `aspect_sentiment:<aspect>:<sentiment>` for each annotated aspect–sentiment pair

`application` and `confidence` are reported in statistics but are not stratification labels. Applications are numerous and very sparse, and confidence was not part of the requested stratification contract.

### 2.3 Exact targets and deterministic assignment

1. Compute split targets with largest-remainder rounding at `[0.70, 0.15, 0.15]`: **2,161 / 463 / 463**.
2. Compute a proportional target vector for every label using the same largest-remainder rule over the full label totals.
3. Use `random.Random(42)` for deterministic tie-breaking and candidate ordering.
4. Iterate until all review groups are assigned:
   - choose the label with the smallest positive remaining count (ties chosen with the seeded RNG);
   - shuffle the remaining groups carrying that label with the same RNG;
   - for each group, evaluate only splits with enough remaining capacity;
   - score a split by the normalized reduction in label deficits:

     `sum_label group_label_count * (desired[label][split] - assigned[label][split]) / target[split]`

   - choose the highest score, breaking ties by lower projected split fill and then lower split index;
   - assign the group and update capacities and label counts.
5. Assert that every split capacity is exactly filled and every review is assigned once.

The algorithm is greedy and deterministic, not an optimization solver. Exact capacity enforcement and multi-label balancing are discrete; small deviations from fractional proportions are expected and are reported below.

### 2.4 Automated validation checks

The script validates and records these 10 checks in `split_stats.json`; all passed:

- `annotation_rows_match_expected_total`
- `manifest_rows_match_expected_total`
- `manifest_review_ids_unique`
- `every_annotation_covered_exactly_once`
- `counts_match_targets`
- `counts_match_config_expected`
- `no_review_id_cross_split`
- `no_normalized_text_cross_split`
- `duplicate_text_groups_kept_together`
- `test_marked_frozen`

The `make` and `validate` commands also rebuild outputs in memory and compare exact bytes, ensuring deterministic output.

## 3. Split Overview

| Partition | Rows | Share | Share of 3,087 |
|---|---:|---:|---:|
| Train | 2,161 | 70.0% | 70.0% |
| Validation | 463 | 15.0% | 15.0% |
| Test | 463 | 15.0% | 15.0% |
| **Total** | **3,087** | **100.0%** | **100.0%** |

### 3.1 Language

| Language | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|
| `am` | 2,202 | 1,542 | 330 | 330 |
| `mixed` | 365 | 255 | 55 | 55 |
| `om` | 520 | 364 | 78 | 78 |
| **Total** | **3,087** | **2,161** | **463** | **463** |

`am` is 71.3% of the pool, `mixed` 11.8%, and `om` 16.8%; all three language groups keep the same 70/15/15 shape.

Language × aspect-presence support:

| Stratum | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| `am` with aspect | 720 | 155 | 155 | 1,030 |
| `am` without aspect | 822 | 175 | 175 | 1,172 |
| `mixed` with aspect | 152 | 32 | 32 | 216 |
| `mixed` without aspect | 103 | 23 | 23 | 149 |
| `om` with aspect | 118 | 26 | 26 | 170 |
| `om` without aspect | 246 | 52 | 52 | 350 |

### 3.2 Aspect presence

| Has aspect? | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Yes (≥1 aspect) | 1,416 | 990 | 213 | 213 |
| No aspect | 1,671 | 1,171 | 250 | 250 |
| **All reviews** | **3,087** | **2,161** | **463** | **463** |

The with-aspect share is 45.9% overall, 45.8% in train, and 46.0% in validation and test.

### 3.3 Confidence (diagnostic; not stratified)

| Confidence | Total rows | Train | Validation | Test |
|---|---:|---:|---:|---:|
| `high` | 593 | 407 | 88 | 98 |
| `medium` | 956 | 672 | 144 | 140 |
| `low` | 174 | 123 | 28 | 23 |
| **Aspect rows** | **1,723** | **1,202** | **260** | **261** |

Confidence labels come from the draft annotation and are diagnostic only. Because confidence was not a stratification label, its split proportions are approximate; low-confidence validation/test rows are slightly unevenly distributed.

## 4. Aspect and Sentiment Coverage

### 4.1 Aspect rows by split

Each review may have multiple aspects; counts below are aspect rows, not review counts. Proportional expectation is `total × (0.70, 0.15, 0.15)`.

| Aspect | Total rows | Train | Validation | Test | Proportional T / V / Te |
|---|---:|---:|---:|---:|---|
| `app_performance` | 484 | 338 | 73 | 73 | 338.8 / 72.6 / 72.6 |
| `customer_service` | 57 | 39 | 9 | 9 | 39.9 / 8.55 / 8.55 |
| `delivery_experience` | 18 | 12 | 3 | 3 | 12.6 / 2.7 / 2.7 |
| `other` | 199 | 139 | 30 | 30 | 139.3 / 29.85 / 29.85 |
| `payment_experience` | 151 | 105 | 23 | 23 | 105.7 / 22.65 / 22.65 |
| `product_quality` | 8 | 5 | 1 | 2 | 5.6 / 1.2 / 1.2 |
| `reliability` | 287 | 201 | 43 | 43 | 200.9 / 43.05 / 43.05 |
| `security` | 114 | 80 | 17 | 17 | 79.8 / 17.1 / 17.1 |
| `transaction_speed` | 64 | 45 | 10 | 9 | 44.8 / 9.6 / 9.6 |
| `ui` | 341 | 238 | 51 | 52 | 238.7 / 51.15 / 51.15 |
| **All aspect rows** | **1,723** | **1,202** | **260** | **261** | **1,206.1 / 258.45 / 258.45** |

All 10 aspect classes are present in train, validation, and test. Every aspect count is within about one row of proportional expectation. The totals of aspect rows by split sum to 1,723 but need not equal review counts because a review can carry multiple aspects.

### 4.2 Sentiment rows by split

Sentiment is counted per aspect row (one sentiment per annotated aspect).

| Sentiment | Total rows | Train | Validation | Test | Proportional T / V / Te |
|---|---:|---:|---:|---:|---|
| `negative` | 942 | 661 | 139 | 142 | 659.4 / 141.3 / 141.3 |
| `neutral` | 153 | 106 | 23 | 24 | 107.1 / 23.0 / 23.0 |
| `positive` | 628 | 435 | 98 | 95 | 439.6 / 94.2 / 94.2 |
| **All sentiment rows** | **1,723** | **1,202** | **260** | **261** | **1,206.1 / 258.45 / 258.45** |

The largest deviation is positive sentiment in train (435 vs. 439.6 expected, about −4.6 rows). Test positive is 95 vs. 94.2 expected; test negative is 142 vs. 141.3 expected.

## 5. Rare-Class Support and Application Coverage

### 5.1 Very small aspect classes

| Aspect | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|
| `product_quality` | 8 | 5 | 1 | 2 |
| `delivery_experience` | 18 | 12 | 3 | 3 |
| `customer_service` | 57 | 39 | 9 | 9 |
| `transaction_speed` | 64 | 45 | 10 | 9 |

These classes are too sparse for reliable per-class test conclusions. `product_quality` has only 2 test rows and `delivery_experience` 3 test rows; metrics on those classes must be reported with support counts and treated as exploratory.

### 5.2 Aspect–sentiment cells with small or zero support

The following table lists every nonzero aspect–sentiment class that has at least one split with zero support or a very small total. All other nonzero aspect–sentiment combinations have support in all three splits, but many of those are also small.

| Aspect | Sentiment | Total | Train | Validation | Test |
|---|---|---:|---:|---:|---:|
| `customer_service` | `neutral` | 1 | 0 | 1 | 0 |
| `delivery_experience` | `positive` | 3 | 2 | 1 | 0 |
| `product_quality` | `negative` | 4 | 3 | 0 | 1 |
| `product_quality` | `neutral` | 1 | 1 | 0 | 0 |
| `product_quality` | `positive` | 3 | 1 | 1 | 1 |
| `reliability` | `neutral` | 2 | 1 | 0 | 1 |
| `transaction_speed` | `neutral` | 2 | 1 | 1 | 0 |

`delivery_experience × neutral` has **0 rows in the full labeled dataset**, so it is absent from every split by necessity. Full aspect × sentiment counts for all three splits are in `split_stats.json` under `aspect_sentiments`.

### 5.3 Application coverage

There are **38** applications in the annotated pool. Application was not a stratification label; counts per split and per application are stored in `split_stats.json` under `applications`.

| Split | Applications with ≥1 review | Missing applications |
|---|---:|---|
| Train | 37 / 38 | `foyat` |
| Validation | 30 / 38 | `abay`, `amhara_bank`, `coopapp`, `enat`, `nibtera`, `tsedey`, `zemen_gebeya`, `zmall` |
| Test | 24 / 38 | `abay`, `allstore`, `anbesa`, `awash_online`, `coop_alhuda`, `deliver_addis`, `enat`, `foyat`, `hibret`, `hijra`, `milkii`, `qetita`, `zemen_gebeya`, `zmall` |

Because many applications have very few annotated reviews, per-application test evaluation is unreliable and 14 applications have no test review. Aggregate metrics should not be interpreted as robust per-app performance.

## 6. Leakage Guards and Verification Performed

Commands run:

```bash
python3 -m py_compile scripts/t010a_make_split.py
python3 scripts/t010a_make_split.py make
python3 scripts/t010a_make_split.py validate
```

Verification results:

- `make` wrote exactly 3,087 manifest rows with train `2,161`, validation `463`, test `463`.
- `validate` passed all 10 checks and confirmed that existing manifest/statistics bytes equal a fresh deterministic recomputation.
- Re-running `make` produced byte-identical `absa_splits.jsonl` and `split_stats.json` (SHA-256 verified before and after).
- All 3,087 annotation IDs are covered exactly once; `review_id` sets are disjoint across splits.
- Every exact normalized text occurs in exactly one split; duplicate-text groups (none currently) would stay together.
- The input annotation/pool hashes in `split_stats.json` match the unchanged source files.
- `data/raw/`, `data/processed/`, and `data/annotation/` were not modified.

## 7. Frozen Test Policy and TASK 009 Caveat

### 7.1 Frozen test split

`split_v1` marks `test` as frozen in `configs/t010a_split.toml` and `split_stats.json`. Future tasks must:

1. use only `train` for parameter updates and `validation` for model selection/tuning;
2. reserve `test` for one final evaluation after model/settings are fixed;
3. never use test text for tokenizer/vocabulary selection, MLM adaptation, hyperparameter tuning, or model selection;
4. avoid changing assignments in `split_v1`; if the dataset or split policy must change, create a new versioned split and document it.

The manifest and stats are stored in `data/splits/` and are intended to be committed with the task after user review.

### 7.2 TASK 009 tokenizer caveat

The AfriBERTa tokenizer extension from TASK 009 was selected **before** this split. Its 150 domain lexemes were chosen using the full 3,087-row Play target text, so the extended tokenizer has seen all target rows, including rows now assigned to validation and test. This is a mild transductive limitation for a fully independent tokenizer evaluation: the test split is not fully unseen with respect to tokenizer/vocabulary selection.

Per the TASK 010A scope, the tokenizer was **not** rebuilt or changed. Future reports must record this caveat when interpreting model results: the held-out test split is valid for model evaluation, but claims about tokenizer generalization should not treat it as tokenizer-selection-independent. If a completely clean tokenizer comparison is later required, train a fresh tokenizer using train-only text and version it as a separate experiment.

## 8. Limitations and Caveats

- **Draft annotations:** all labels are `assistant_draft` / `pending_review`, from an LLM-assisted drafting workflow; the exact LLM model/version was not logged. They are not human/native-speaker gold labels, so split metrics inherit annotation noise.
- **Heuristic language labels:** `am`/`om`/`mixed` labels come from the documented rule-based language-ID baseline, not native verification; language-group results inherit its errors.
- **Rare classes:** `product_quality` (8) and `delivery_experience` (18) are tiny; several aspect–sentiment cells have zero or one example in validation/test.
- **Multi-label review structure:** aspect rows exceed review counts because reviews can have multiple aspects with different sentiments. Review-level splitting prevents review leakage, but per-aspect classes are not independent.
- **Application sparsity:** 38 applications are unevenly represented; several appear in only one split or not at all in test. No application stratification was requested or applied.
- **Random/stratified split, not temporal:** the split is seeded and shuffled across the annotated pool; it does not hold out newest reviews or simulate deployment drift.
- **Exact-text leakage only:** duplicate checks use exact `normalized_text`; near-duplicate or paraphrased reviews are not detected.
- **No model work:** TASK 010A creates no embeddings resize, no MLM adaptation, no classification heads, no evaluation metrics, and no Gradio app. `torch` is not installed and no model dependency was added.
- **Discrete balancing:** exact capacities and greedy multi-label assignment can leave small row-level deviations; these are reported above rather than hidden.

## 9. Reproduction

Run from the repository root:

```bash
python3 -m py_compile scripts/t010a_make_split.py
python3 scripts/t010a_make_split.py make
python3 scripts/t010a_make_split.py validate
```

`make` reads `configs/t010a_split.toml`, writes `data/splits/absa_splits.jsonl` and `data/splits/split_stats.json`, and checks deterministic recomputation. `validate` does not write files; it compares existing outputs with a fresh deterministic computation and fails on any mismatch. Do not edit the annotation files or split config without creating a new split version.

## 10. Artifacts

| Artifact | Purpose |
|---|---|
| `configs/t010a_split.toml` | Inputs, split ratios, seed, version, frozen split, validation expectations |
| `scripts/t010a_make_split.py` | Deterministic splitting, statistics, validation, and CLI |
| `data/splits/absa_splits.jsonl` | 3,087-row review-to-split manifest |
| `data/splits/split_stats.json` | Counts, distributions, hashes, checks, and test-freeze policy |
| `docs/research/08_split.md` | This report |
