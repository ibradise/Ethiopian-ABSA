# TASK.md — Current Task

> **Rule:** This file contains ONLY the current task. Do not work on anything else, and do not start the next task without user approval.

---

## TASK 013 — Solo Stratified Test Label Audit (60 Reviews)

**Status:** Completed — validated response built; awaiting user review and commit approval
**Date:** 2026-12-26
**Stage:** Phase 1 → lightweight annotation quality assurance before final evaluation
**Depends on:** TASK 008 draft labels (`absa_v1`), TASK 010A split (`split_v1`), TASK 012 validation prototype

**Result:** 60/60 decisions from `student_01` — **29 approved, 25 corrected,
6 unsure**; **54 verified for metrics**. Response validated, artifacts built,
and `check` passes with status `student_review_built`; protected inputs
unchanged. This is a single-student audit, not native-speaker gold.

### Objective

Give the student a practical, single-reviewer audit of a fixed stratified sample
of **60 test reviews** from `split_v1`. The student reviews the worksheet
manually and exports decisions; the script validates the response and builds a
separate student-reviewed subset, changelog, statistics, and integrity manifest.

This is **not** the earlier full native-speaker `gold_v1` task. There is one
student reviewer (`student_01`), no independent second reviewer, no
adjudication, and no claim of native-speaker gold labels. Original draft labels
remain `assistant_draft` / `pending_review`.

### Scope Boundaries

**In scope:**

- Review only the **463 test reviews** in `split_v1`; construct a deterministic
  **60-review** sample:
  - **42 mandatory hard cases:**
    - all **23** test reviews with any draft `confidence == "low"`;
    - all **20** test reviews containing a rare aspect:
      `product_quality`, `delivery_experience`, `transaction_speed`, or
      `customer_service`;
    - these sets overlap by 1 review, giving 42 unique reviews.
  - **18 core no-aspect reviews:** 10 `am`, 5 `om`, 3 `mixed`, selected with a
    fixed seed from remaining test no-aspect reviews.
  - Expected sample totals: **60** reviews; **45 `am` / 8 `om` / 7 `mixed`**;
    **42 with aspects / 18 without**.
- A self-contained offline HTML worksheet showing original and normalized text
  plus draft labels only. It must not show model predictions, metrics,
  thresholds, checkpoints, or split membership.
- Student decisions for every sample row: `approved`, `corrected`, or `unsure`.
  `unsure` rows stay in the audit record but are excluded from verified metrics.
- Validation of response schema, coverage, vocabulary, aspect uniqueness,
  `other` notes, and evidence as an exact substring of original or normalized
  text.
- A separate student-reviewed subset, row-level changelog, summary statistics,
  and integrity manifest. Original annotation and split files stay byte-identical.
- Protocol and report documentation. No claims beyond a single student audit.

**Out of scope:**

- Reviewing train or validation labels; reviewing all 463 test rows.
- Producing `gold_v1`, claiming native-speaker verification, or a second-review /
  inter-annotator agreement workflow.
- Changing the 10-aspect / 3-sentiment / 3-confidence taxonomy or the split.
- Model inference, retraining, threshold tuning, test evaluation, Gradio demo,
  or deployment. Those belong to a later approved task.
- Modifying `data/raw/`, `data/processed/`, `data/annotation/annotation_pool.jsonl`,
  `data/annotation/absa_annotations.jsonl`, `data/splits/`, `tokenizer/`,
  `models/`, or `docs/presentation/`.

### Label Contract

Each final aspect object retains fields `aspect`, `sentiment`, `evidence`,
`confidence`, and `note` (`""` when not needed):

- Aspects (10): `ui`, `transaction_speed`, `reliability`, `customer_service`,
  `security`, `payment_experience`, `app_performance`, `delivery_experience`,
  `product_quality`, `other`.
- Sentiments (3): `positive`, `negative`, `neutral`.
- Confidence (3): `high`, `medium`, `low`.
- Evidence: non-empty exact substring of `review_text` or `normalized_text`.
- `other` requires a non-empty `note`; aspect identities must be unique per row;
  `aspects: []` means no evaluated aspect.
- Reviewers must follow `docs/annotation/guidelines.md` and
  `docs/annotation/test_audit_protocol.md`; do not translate, rewrite, or
  fabricate review text or evidence.

### Reviewer Workflow

1. Open `data/annotation/audit/worksheets/test_audit_student_01.html` in a
   browser. The worksheet embeds only the prepared sample and draft labels.
2. For each of the 60 rows:
   - **Approve as-is** if draft labels are correct;
   - edit aspect fields/add/remove aspects and click **Save correction**;
   - mark **Unsure** if unable to verify confidently (do not guess).
3. Progress auto-saves in browser local storage. When all 60 rows have a
   decision, export the JSON response.
4. Save/place the exported file at
   `data/annotation/audit/responses/test_audit_student_01.json` and tell the
   assistant it is ready.
5. The assistant runs response validation and builds the reviewed subset. Any
   schema/evidence errors are reported for correction; the assistant must not
   invent or edit reviewer decisions.

### Deliverables

- `configs/t013_test_audit.toml` — hashes, fixed sampling parameters, label
  contract, reviewer metadata, and output paths.
- `scripts/t013_test_audit.py` — stdlib-only tooling with commands:
  - `prepare` — verify inputs, build deterministic sample/sample manifest and
    offline HTML worksheet;
  - `validate-response` — validate the exported reviewer response;
  - `build` — validate response and write reviewed subset, changelog, stats,
    and integrity manifest;
  - `check` — verify protected hashes, deterministic sample/worksheet rebuild,
    and built artifacts if present; report pending review state honestly.
- `docs/annotation/test_audit_protocol.md` — concise solo-review instructions
  and edge-case rules.
- `docs/research/12_test_audit.md` — method, reviewer coverage, corrections,
  results, and limitations from the real validated response.
- `data/annotation/audit/`:
  - `test_audit_sample.jsonl` — 60 sample rows and selection strata;
  - `test_audit_sample_manifest.json` — sampling parameters, counts, hashes;
  - `worksheets/test_audit_student_01.html` — local review page;
  - `responses/test_audit_student_01.json` — validated user-exported decisions;
  - `test_audit_reviewed_subset.jsonl`, `test_audit_changelog.jsonl`,
    `test_audit_stats.json`, `test_audit_manifest.json` — built from the valid
    response.

### Acceptance Criteria

- [x] `TASK.md` replaced with the approved 60-review solo audit plan.
- [x] Source inputs pass expected hash/count checks; originals remain unchanged.
- [x] Sample is exactly 60 unique test reviews: all 23 low-confidence and all 20
      rare-aspect rows (42 unique), plus 18 no-aspect rows with 10 `am` / 5 `om`
      / 3 `mixed`; totals are 45 `am` / 8 `om` / 7 `mixed` and 42 with aspects.
- [x] HTML is deterministic, offline, shows draft labels/text only, includes
      validation and local progress/export, and leaks no model predictions or
      thresholds.
- [x] `validate-response` checks schema, sample hash/version, reviewer ID,
      60/60 coverage, decision validity, label contract, evidence substrings,
      aspect uniqueness, and notes.
- [x] `build` produces only after a valid response: reviewed subset has 60 rows
      in sample order, changelog covers all rows, stats summarize decisions and
      changes, manifest records hashes; `approved` must match draft and
      `corrected` must differ.
- [x] `check` and `py_compile` pass; deterministic sample/worksheet/subset/
      changelog/stats regeneration matches existing files.
- [x] Report clearly labels this a single student audit, not native-speaker
      gold; full test remains draft/unverified and `unsure` rows are excluded
      from verified counts.
- [x] Student reviewed all 60 rows and provided the exported response; assistant
      validated/built the response and asks for approval before committing.

### Known Limitations

- One reviewer, no independent second review; no inter-annotator agreement or
  adjudication.
- The sample is enriched for low-confidence and rare-aspect cases (42/60 with
  aspects), so it is not a prevalence-representative estimate of full-test
  label accuracy.
- If the reviewer is unsure about a language or label, `unsure` must be used;
  the response cannot be auto-filled, and unverified rows are reported.
- The audit observed a notable increase in `product_quality` (2 draft → 15
  final; 9 additions on core no-aspect rows), including generic app/service
  reviews. Reviewer decisions were preserved, not altered; this signals
  taxonomy/guideline ambiguity for later review.
- Full-test evaluation must still disclose that 403 un-audited test labels
  remain AI-drafted in a later task.

### Next Task (requires separate approval)

After a valid student response and build, propose **TASK 014 — Evaluation of
TASK 012 Prototype on Student-Audited Test Subset & Error Analysis**, with full
463-test draft-label metrics reported only with the draft-label caveat, followed
by the Gradio demo task.
