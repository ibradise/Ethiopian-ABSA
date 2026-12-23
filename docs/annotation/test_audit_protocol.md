# Test Audit Protocol — TASK 013 (Single Student Reviewer)

This is a **solo student audit** of 60 test reviews, not a full gold-label or
native-speaker annotation campaign. Read `docs/annotation/guidelines.md` first;
the same aspect, sentiment, confidence, evidence, and no-aspect conventions
apply.

## 1. What you review

The worksheet contains a fixed stratified sample of 60 test reviews from
`split_v1`:

- all 23 test reviews with any draft low-confidence aspect;
- all 20 test reviews containing a rare aspect (`product_quality`,
  `delivery_experience`, `transaction_speed`, `customer_service`);
- one review satisfies both rules, so 42 unique hard cases are mandatory;
- 18 additional no-aspect reviews: 10 `am`, 5 `om`, 3 `mixed`.

Totals: 60 reviews; 45 `am`, 8 `om`, 7 `mixed`; 42 with aspects, 18 without.
The sample is intentionally enriched for hard cases and is not a representative
estimate of error prevalence across all 463 test reviews.

You are the only reviewer (`student_01`). There is no independent second
review and no adjudication. Do not claim native-speaker gold labels; record your
decisions honestly as a student audit.

## 2. How to review a row

For each row inspect **original review text** and **normalized text**, then the
current draft aspects/evidence:

1. **Approve as-is** only when all draft aspects, sentiments, evidence quotes,
   confidence values, and notes are acceptable.
2. **Save correction** when something is wrong: edit the aspect, sentiment,
   evidence, confidence, or note; add a missing aspect; or remove an incorrect
   aspect. A correction must differ from the draft.
3. **Unsure** when you cannot confidently judge the language or label. An
   unsure row stays in the audit response but is excluded from verified
   metrics. It is better to mark unsure than to guess.

The form must remain a valid label contract for every decision: empty aspects
are allowed only when no feature/aspect is evaluated. Use **Reset form to
draft** if you want to discard edits before approving or marking unsure.

Model predictions, thresholds, metrics, and split memberships are not shown in
the worksheet. Judge only from the review text and guidelines.

## 3. Label contract reminder

- Aspects (10): `ui`, `transaction_speed`, `reliability`, `customer_service`,
  `security`, `payment_experience`, `app_performance`, `delivery_experience`,
  `product_quality`, `other`.
- Sentiments (3): `positive`, `negative`, `neutral`.
- Confidence (3): `high`, `medium`, `low`.
- Each aspect appears at most once per review.
- Evidence must be a **verbatim contiguous substring** of `review_text` or
  `normalized_text`; do not paraphrase, translate, or fix spelling.
- `other` requires a short `note` (for example `loan` or `agent`).
- `aspects: []` means generic praise/complaint, greetings, spam, names, or
  text that does not evaluate a feature. Do not infer facts not in the review.

## 4. Edge cases

Follow `docs/annotation/guidelines.md`; especially:

- Generic praise/complaint without a feature → `aspects: []`.
- Mixed review with two features → separate aspects and separate sentiments.
- A transfer failure/delay may involve `reliability` and/or
  `transaction_speed` only when the text explicitly supports each; do not split
  one issue into near-duplicate aspects.
- Questions that do not evaluate a feature → no aspect unless they clearly
  complain about the feature.
- Sarcasm or unclear code-switching → use the intended meaning only if clear;
  otherwise mark `low` confidence or `Unsure`.
- A star rating is not a sentiment label.

## 5. Saving and exporting

- Progress is stored in **your browser's local storage**; closing the page is
  safe, but clearing browser data loses local progress.
- Review all 60 rows. The **Export response JSON** button becomes enabled when
  every row has a decision.
- Export `test_audit_student_01.json` and save it at:
  `data/annotation/audit/responses/test_audit_student_01.json`.
- Tell the assistant the file is ready. The assistant validates the response
  and builds the reviewed subset, changelog, statistics, and manifest. The
  assistant does not modify or invent reviewer decisions.

## 6. Limitations to report

- Single reviewer, one pass; no inter-annotator agreement, second review, or
  adjudication.
- Hard-case enrichment means the sample is not a prevalence estimate for all
  463 test reviews.
- `unsure` rows are excluded from `verified_for_metrics`; the remaining
  un-audited test labels stay `assistant_draft` / `pending_review`.
- Any later correction after the response is built requires a new response
  version and explicit audit note.
