# TASK 013 — Single-Student Test Label Audit

**Status:** Completed — validated 60-row student response built; awaiting user
review and commit approval.
**Response exported:** 2026-12-26T09:44:36.424Z (UTC)
**Reviewer:** `student_01` (single student reviewer; self-reported `am`, `om`,
`mixed`)

## 1. Why this replaces the full TASK 013 plan

The earlier TASK 013 design required native-speaker review of all 926
validation/test reviews plus independent second review and adjudication. That
is not feasible for a solo class project and was replaced with one lightweight
student audit of **60 test reviews**.

This audit does **not** produce `gold_v1`. It produces a separate
`student_*` reviewed subset from one reviewer (`student_01`) with no
independent second review or inter-annotator agreement claim. All original
labels remain `assistant_draft` / `pending_review`.

## 2. Sample design

The sampling unit is one test review from `split_v1` (`test` = 463 reviews:
330 `am`, 78 `om`, 55 `mixed`; 213 with aspects, 250 without). Selection uses
deterministic SHA-256 rank ordering with seed `20261225`.

| Component | Reviews | Details |
|---|---:|---|
| Mandatory hard cases | 42 | All 23 test low-confidence reviews + all 20 test rare-aspect reviews (`product_quality`, `delivery_experience`, `transaction_speed`, `customer_service`); 1 overlap |
| Core no-aspect sample | 18 | Fixed-seed stratified from remaining no-aspect test reviews: 10 `am`, 5 `om`, 3 `mixed` |
| **Total sample** | **60** | **45 `am`, 8 `om`, 7 `mixed`; 42 with aspects, 18 no-aspect; 56 draft aspect rows** |

Selection-group counts: 1 low-confidence + rare-aspect overlap, 22
low-confidence only, 19 rare-aspect only, 18 core no-aspect. The sample is
intentionally enriched for hard aspect cases; it is not a prevalence-
representative audit of the full test split.

Prepared files:

- `configs/t013_test_audit.toml`
- `scripts/t013_test_audit.py`
- `scripts/t013_test_audit_template.html`
- `docs/annotation/test_audit_protocol.md`
- `data/annotation/audit/test_audit_sample.jsonl` (60 rows)
- `data/annotation/audit/test_audit_sample_manifest.json`
- `data/annotation/audit/worksheets/test_audit_student_01.html`

Source hashes are checked before every prepare/validate/build/check run;
original annotations, pool, split, guidelines, raw/processed data, tokenizer,
and local model files were not modified.

## 3. Review workflow and tooling

The student opens the local HTML worksheet and marks each of the 60 rows:
**Approve as-is**, **Save correction**, or **Unsure**. The worksheet shows only
review text, normalized text, language/application, and draft labels; it does
not contain model predictions, metrics, thresholds, checkpoints, or selection
groups.

Commands:

```bash
.venv/bin/python scripts/t013_test_audit.py prepare
.venv/bin/python scripts/t013_test_audit.py validate-response
.venv/bin/python scripts/t013_test_audit.py build
.venv/bin/python scripts/t013_test_audit.py check
```

After the student saves the exported JSON at
`data/annotation/audit/responses/test_audit_student_01.json`, `build` validates
the response and creates:

- `data/annotation/audit/test_audit_reviewed_subset.jsonl` — 60-row separate
  student-reviewed subset;
- `data/annotation/audit/test_audit_changelog.jsonl` — per-row draft/final
  aspects and change categories;
- `data/annotation/audit/test_audit_stats.json` — decisions, corrections,
  aspect/sentiment distributions, and limitations;
- `data/annotation/audit/test_audit_manifest.json` — hashes of inputs and
  artifacts.

## 4. Validation performed

Before review:

- `py_compile` passed for `scripts/t013_test_audit.py`.
- Generated worksheet JavaScript passed `node --check`.
- `check` passed with status `prepared_awaiting_student_review`: sample and
  manifest are 60 rows, all mandatory/low-confidence/rare-aspect counts match,
  worksheet embedded data is limited to allowed fields, and protected input
  hashes match.
- A temporary synthetic response (not committed and not used as real data)
  exercised `validate-response`, `build`, and `check`, including valid
  approved/corrected/unsure rows; malformed responses with missing rows,
  invalid evidence, and corrected-equals-draft were rejected.

After review:

- `validate-response` passed for all 60 rows with no schema, evidence, label
  contract, or coverage errors. The exported response was moved unchanged from
  the initial path to `data/annotation/audit/responses/test_audit_student_01.json`.
- `build` wrote the reviewed subset, changelog, statistics, and manifest from
  the validated response without editing any reviewer decision.
- `check` passes with status `student_review_built`, `sample_size: 60`,
  `protected_inputs: "ok"`, and no errors. Original annotation, pool, split,
  and guidelines files remain byte-identical.
- `py_compile`, worksheet JavaScript syntax, and deterministic rebuild checks
  pass after the documented updates.

## 5. Results

The student returned decisions for all 60 sample rows:

- **29 approved**, **25 corrected**, **6 unsure**;
- **54 verified for metrics** (`approved` + `corrected`; `unsure` excluded).

### 5.1 Decisions by language

| Language | Sample | Approved | Corrected | Unsure | Verified | Draft aspect rows | Final aspect rows | Verified final rows | Changed rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `am` | 45 | 23 | 17 | 5 | 40 | 45 | 57 | 55 | 17 |
| `om` | 8 | 2 | 6 | 0 | 8 | 4 | 9 | 9 | 6 |
| `mixed` | 7 | 4 | 2 | 1 | 6 | 7 | 9 | 9 | 2 |
| **Total** | **60** | **29** | **25** | **6** | **54** | **56** | **75** | **73** | **25** |

### 5.2 Decisions by selection group

| Selection group | Sample | Approved | Corrected | Unsure | Verified |
|---|---:|---:|---:|---:|---:|
| Low-confidence + rare-aspect overlap | 1 | 0 | 1 | 0 | 1 |
| Mandatory low-confidence only | 22 | 12 | 8 | 2 | 20 |
| Mandatory rare-aspect only | 19 | 16 | 3 | 0 | 19 |
| Core no-aspect | 18 | 1 | 13 | 4 | 14 |
| **Total** | **60** | **29** | **25** | **6** | **54** |

### 5.3 Aspect coverage and label changes

- Aspect presence changed from **42 with / 18 without** draft aspects to
  **55 with / 5 without** final aspects. Among the 54 verified rows, **53 have
  at least one aspect** and **1 has none**.
- Aspect rows changed from **56 draft → 75 final**, with **73 verified final
  aspect rows**.
- Draft and final aspect-row counts (final includes all 60 rows; verified
  excludes the 6 `unsure` rows):

| Aspect | Draft | Final | Verified final |
|---|---:|---:|---:|
| `ui` | 6 | 9 | 9 |
| `transaction_speed` | 9 | 9 | 9 |
| `reliability` | 3 | 4 | 3 |
| `customer_service` | 9 | 9 | 9 |
| `security` | 4 | 4 | 4 |
| `payment_experience` | 3 | 5 | 4 |
| `app_performance` | 9 | 8 | 8 |
| `delivery_experience` | 3 | 3 | 3 |
| `product_quality` | 2 | 15 | 15 |
| `other` | 8 | 9 | 9 |
| **Total** | **56** | **75** | **73** |

- Final aspect sentiment rows: **31 negative / 9 neutral / 35 positive**
  (draft: 24 negative / 11 neutral / 21 positive).
- Change categories (row-level; categories can co-occur): `no_change` **35**,
  `aspect_added` **19**, `aspect_remapped` **2**, `confidence_changed` **7**,
  `evidence_changed` **2**, `sentiment_changed` **2**. Reviewer notes are
  present on **1** row.
- New aspect identities inserted across changed rows: `product_quality` **13**,
  `ui` **3**, `payment_experience` **2**, `other` **2**, `reliability` **1**.
  Removed aspect identities: `app_performance` **1**, `other` **1**.

### 5.4 Qualitative observation and limitations

- **Taxonomy caveat:** `product_quality` rose from 2 to 15, with 13 additions;
  9 of those additions were on `core_no_aspect` rows (13/18 core rows were
  corrected). Several additions attach `product_quality` to short generic app
  praise or service reviews even though `docs/annotation/guidelines.md` defines
  it as the quality/authenticity/condition of a purchased product and assigns
  generic praise to `aspects: []`. Reviewer decisions were preserved as
  recorded and were not altered; this pattern flags taxonomy ambiguity and
  should be considered before treating `product_quality` audit labels as
  authoritative ground truth.
- This is a **single student audit only**: no independent second review, no
  adjudication, no inter-annotator agreement, and no native-speaker gold claim.
- The sample is enriched for low-confidence and rare-aspect cases (42/60 with
  aspects), so these decision rates are not a prevalence-representative
  estimate for all 463 test reviews.
- Six `unsure` rows remain in the audit records but are excluded from
  `verified_for_metrics`; **403** test reviews were not audited and retain
  `assistant_draft` / `pending_review` labels.
- No model evaluation or test-set metric was computed in TASK 013.

The statistics in this section are computed from the validated response by
`scripts/t013_test_audit.py`; the built artifacts are
`data/annotation/audit/test_audit_reviewed_subset.jsonl`,
`test_audit_changelog.jsonl`, `test_audit_stats.json`, and
`test_audit_manifest.json`. Response SHA-256:
`40f2e51418614276716096d199b653b8d14eb7939bcc6bdc939a00c112161036`;
reviewed-subset SHA-256:
`b134b06e5166e0ef252b5c35979e88ac8b3f808c313faf0875f5381f01981c2b`.
