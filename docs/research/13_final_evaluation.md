# 13 — Final Evaluation of the TASK 012 Custom ABSA Heads (TASK 015, Step 9)

## 1. Objective and scope

Evaluate the saved TASK 012 custom ABSA checkpoint on the frozen 463-review
`test` split, reporting two label views separately:

1. **Full test draft view:** all 463 test reviews with the original
   `assistant_draft / pending_review` labels.
2. **Student-audited verified view:** the 54 test reviews (`student_01`) whose
   labels were marked `approved` or `corrected` in TASK 013; the 6 `unsure`
   reviews are excluded.

This task did not train, fine-tune, or alter the model, tokenizer, thresholds,
split, or labels. TASK 012 trained only on `train` and selected/tuned only on
`validation`. TASK 014 (an AI second-pass label review/retraining) was
cancelled because the token budget was exhausted during calibration; no
TASK 014 labels or checkpoint exist.

Neither test view is native-speaker gold. The full view is mostly un-audited AI
draft labels (403 of 463 test reviews were not in the 60-review audit sample).
The audited view is one student reviewer's hard-case-enriched review, not an
independent or representative gold set.

## 2. Frozen inputs and model contract

- Split: `data/splits/absa_splits.jsonl`, `split_v1`, 3,087 reviews
  (`2,161 train / 463 validation / 463 test`, seed 42).
- Test: 463 reviews (`am` 330, `mixed` 55, `om` 78); 213 with at least one
  aspect (261 draft aspect rows), 250 without aspects. Test IDs SHA-256:
  `f1df63b31130d941066a8449f741a66a483d1044b1286d1f48837a2798c5378b`.
- Audit subset: `data/annotation/audit/test_audit_reviewed_subset.jsonl`,
  60 rows (`am` 45 / `om` 8 / `mixed` 7), SHA-256
  `b134b06e5166e0ef252b5c35979e88ac8b3f808c313faf0875f5381f01981c2b`.
  Decisions: 29 approved, 25 corrected, 6 unsure. The 54 verified rows contain
  `am` 40, `mixed` 6, `om` 8; 53 with aspects (73 verified aspect rows), 1
  without.
- Labels:
  - `data/annotation/absa_annotations.jsonl` SHA-256
    `3f8d480ec0cfea424775f59b7db73e8a51677276d2f12bd5a4451728bcfe7de4`.
  - `data/annotation/annotation_pool.jsonl` SHA-256
    `8da8cd6e6cf972cfa9bf7fb1f766854843137a9b82107829246c195cee271949`.
- Checkpoint: `models/t012_absa_heads/model.safetensors` (501,201,792 bytes,
  SHA-256 `a3448dcd60700a47a76cb7808b521a02fa7603f003e08edef06ee2cc49ee058e`),
  TASK 012 config SHA-256
  `164efdd2d8265e818d84a4679a2e06b64a79a1d09e018715468ccbf05b4a8dca`,
  tokenizer SHA-256
  `d6e52d176e1ad679f8b4f8190371e51140ec2b308d46ed29f7345b3f33c2db1f`,
  thresholds SHA-256
  `a06556df13124ffa409105e7a6ae6b2a6ec3da61d29c5591ec7b5aa785a81ca9`.
- Model: custom `AbsaModel` on the TASK 011 MLM-adapted `XLMRobertaModel`,
  attention-mask mean pooling, 10 sigmoid aspect outputs, and `10 × 3` softmax
  sentiment outputs. Vocab 70,298, hidden 768, 10 layers, max length 128.
  The model predicts aspects and per-aspect sentiments only; it does **not**
  predict evidence spans.
- Thresholds:
  - Default: `0.5` for all 10 aspects.
  - Validation-tuned (from TASK 012 validation, never tuned on test):
    `ui 0.75`, `transaction_speed 0.5`, `reliability 0.65`,
    `customer_service 0.45`, `security 0.7`, `payment_experience 0.95`,
    `app_performance 0.7`, `delivery_experience 0.75`,
    `product_quality 0.5`, `other 0.75`.
    These tuned results inherit validation-selection optimism.

## 3. Evaluation protocol

- Aspect detection: micro and macro precision, recall, and F1 over aspect
  presence per review, with per-aspect support/predicted counts and exact
  presence match rate. Macro averages use aspects with gold support.
- Gold-conditioned sentiment: sentiment is evaluated only on gold aspect rows,
  using per-aspect sentiment heads. This measures sentiment classification given
  oracle aspect detection.
- End-to-end pairs: predicted `(aspect, sentiment)` pairs versus gold pairs,
  with micro/macro pair-set precision/recall/F1 and exact pair-set match rate
  (an exact match requires every aspect/sentiment pair for the review to be
  correct, so both missing and extra aspects fail it).
- Baselines: all-no-aspect and majority-sentiment with oracle gold aspects.
- Error JSONL classifies aspect false negatives, aspect false positives, and
  gold-aspect sentiment errors. Counts are error-event records (one review can
  contribute several errors), not unique-review counts.
- CPU inference was batched at 16 examples. Tokenization truncated 5/463
  examples at 128 tokens (untruncated token range 3–403; mean truncated length
  17.123). Long reviews can lose tail content.

## 4. Overall results

### 4.1 Main metrics

| View / thresholds | Aspect micro F1 | Aspect macro F1 | Gold-sentiment accuracy | Gold-sentiment macro F1 | Pair micro F1 | Pair macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Full 463 draft, default 0.5 | 0.4064 | 0.2898 | 0.8276 | 0.7432 | 0.3405 | 0.2035 |
| Full 463 draft, tuned | 0.4165 | 0.2726 | 0.8276 | 0.7432 | 0.3603 | 0.1772 |
| Audited 54 verified, default 0.5 | 0.3111 | 0.2740 | 0.7260 | 0.6547 | 0.2333 | 0.1870 |
| Audited 54 verified, tuned | 0.2963 | 0.2268 | 0.7260 | 0.6547 | 0.2667 | 0.1802 |

Gold-conditioned sentiment is identical across default/tuned because changing
aspect thresholds changes which aspects are detected, not the sentiment head
scores assigned to gold aspects.

Detailed default/tuned aspect metrics:

| Aspect | Support (full) | Default P / R / F1 (full) | Tuned P / R / F1 (full) | Support (audited) | Default F1 (audited) | Tuned F1 (audited) |
|---|---:|---|---|---:|---:|---:|
| `ui` | 52 | 0.311 / 0.788 / 0.446 | 0.485 / 0.615 / 0.542 | 9 | 0.467 | 0.476 |
| `transaction_speed` | 9 | 0.120 / 0.333 / 0.176 | 0.120 / 0.333 / 0.176 | 9 | 0.375 | 0.375 |
| `reliability` | 43 | 0.337 / 0.744 / 0.464 | 0.413 / 0.605 / 0.491 | 3 | 0.235 | 0.333 |
| `customer_service` | 9 | 0.222 / 0.222 / 0.222 | 0.214 / 0.333 / 0.261 | 9 | 0.333 | 0.462 |
| `security` | 17 | 0.280 / 0.412 / 0.333 | 0.333 / 0.118 / 0.174 | 4 | 0.222 | 0.000 |
| `payment_experience` | 23 | 0.276 / 0.696 / 0.395 | 0.714 / 0.217 / 0.333 | 4 | 0.154 | 0.000 |
| `app_performance` | 73 | 0.350 / 0.849 / 0.496 | 0.407 / 0.630 / 0.495 | 8 | 0.412 | 0.400 |
| `delivery_experience` | 3 | 0.056 / 0.333 / 0.095 | 0.000 / 0.000 / 0.000 | 3 | 0.222 | 0.000 |
| `product_quality` | 2 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 15 | 0.000 | 0.000 |
| `other` | 30 | 0.185 / 0.500 / 0.270 | 0.220 / 0.300 / 0.254 | 9 | 0.320 | 0.222 |

Additional details:

- Full default aspect micro P/R = `0.2887 / 0.6858`; macro P/R = `0.2137 /
  0.4878`. Tuned micro P/R = `0.3663 / 0.4828`; macro P/R = `0.2906 / 0.3152`.
- Full default predicted a mean of `1.3391` aspects/review and no aspect for
  245/463 reviews (52.9%); tuned predicted mean `0.7430` and no aspect for
  306/463 (66.1%). Exact aspect-presence match was 230/463 default and 259/463
  tuned.
- Audited default aspect micro P/R = `0.2617 / 0.3836`; macro P/R =
  `0.2568 / 0.4153`. Tuned micro P/R = `0.3226 / 0.2740`; macro P/R =
  `0.2334 / 0.2736`. Default predicted mean `1.9815` aspects/review and no
  aspect for 21/54; tuned predicted mean `1.1481` and no aspect for 29/54.
- `product_quality` was never predicted (`predicted_count=0`) in either view.
  `delivery_experience` has support 3 in both views and is effectively
  unlearned. Tuned thresholds improve precision by suppressing predictions but
  damage recall and macro metrics on these small views.

### 4.2 Gold-aspect-conditioned sentiment

- Full 463 (261 aspect rows), default and tuned:
  - Confusion matrix rows gold, columns predicted, order
    `positive, negative, neutral`: `[[78, 16, 1], [6, 126, 10], [2, 10, 12]]`.
  - Per-sentiment F1: positive `0.8619`, negative `0.8571`, neutral `0.5106`.
  - Neutral support is only 24 and is confused mainly with negative; neutral
    remains the weak class.
- Audited 54 (73 aspect rows), default and tuned:
  - Confusion matrix `[[25, 5, 4], [4, 24, 3], [1, 3, 4]]`.
  - Per-sentiment F1: positive `0.7813`, negative `0.7619`, neutral `0.4211`.
  - The hard-case-enriched student subset gives lower sentiment scores than the
    full draft view; `mixed` has only 9 audited aspect rows.

### 4.3 Per-language breakdown

Default thresholds:

| View / language | Aspect micro / macro F1 | Gold-sentiment accuracy / macro F1 | Pair micro / macro F1 |
|---|---|---|---|
| Full `am` (330) | 0.4105 / 0.3117 | 0.8602 / 0.7850 | 0.3645 / 0.2392 |
| Full `mixed` (55) | 0.3765 / 0.3190 | 0.6585 / 0.5826 | 0.2471 / 0.2634 |
| Full `om` (78) | 0.4314 / 0.3239 | 0.8529 / 0.5968 | 0.3529 / 0.2279 |
| Audited `am` (40) | 0.2963 / 0.2787 | 0.7455 / 0.7043 | 0.2519 / 0.2391 |
| Audited `mixed` (6) | 0.3226 / 0.3206 | 0.5556 / 0.2564 | 0.1290 / 0.1000 |
| Audited `om` (8) | 0.4286 / 0.3333 | 0.7778 / 0.4667 | 0.2857 / 0.2857 |

Tuned thresholds lower full aspect macro F1 for every language (`am` 0.2740,
`mixed` 0.3477, `om` 0.2639). Audited `mixed` and `om` have very few rows;
their numbers are unstable descriptive statistics, not reliable language
estimates.

### 4.4 Baselines

| View | Baseline | Aspect F1 | Gold-sentiment accuracy / macro F1 | Pair micro / macro F1 |
|---|---|---:|---|---|
| Full 463 | All no aspect | 0.0000 | n/a | 0.0000 / 0.0000 |
| Full 463 | Majority sentiment (`negative`) with oracle aspects | not evaluated | 0.5441 / 0.2349 | 0.5441 / 0.2820 |
| Audited 54 | All no aspect | 0.0000 | n/a | 0.0000 / 0.0000 |
| Audited 54 | Majority sentiment (`negative`) with oracle aspects | not evaluated | 0.4247 / 0.1987 | 0.4247 / 0.2816 |

The TASK 012 model is below the oracle-aspect majority-sentiment baseline on
end-to-end pair micro F1 in both views. Aspect detection (especially false
positives at 0.5 and missed low-support aspects) is the dominant end-to-end
bottleneck: gold-conditioned sentiment is stronger than pair-level performance.
The oracle-aspect comparison is not a deployable baseline because it assumes
perfect aspect detection.

### 4.5 Error counts

| View / thresholds | False-negative aspects | False-positive aspects | Sentiment errors | Total error records | By language |
|---|---:|---:|---:|---:|---|
| Full default | 82 | 441 | 29 | 552 | `am` 373, `mixed` 117, `om` 62 |
| Full tuned | 135 | 218 | 17 | 370 | `am` 247, `mixed` 77, `om` 46 |
| Audited default | 45 | 79 | 7 | 131 | `am` 98, `mixed` 24, `om` 9 |
| Audited tuned | 53 | 42 | 2 | 97 | `am` 75, `mixed` 14, `om` 8 |

Error artifacts contain at most 8 examples per error category, while counts
cover all error events.

## 5. Qualitative error analysis

Representative errors from the full-test draft error files:

- **Payment aspect missed by tuned threshold** —
  `00b0b11a-7698-4ce2-8d6e-e6166ee2a39b` (`am`):
  `አታፍሩም ግን ለ15 birr 11.50 ብር ስትቆርጡ ይስተካከልልን`.
  Draft gold: `payment_experience: negative`. Default predicts
  `customer_service`, `payment_experience`, and `other` all negative; tuned
  misses `payment_experience` (probability `0.9288`, threshold `0.95`) and
  predicts `customer_service`/`other` negative instead. This illustrates both
  subtle payment complaints and threshold sensitivity.
- **Tuned threshold drops reliability** —
  `13c7ebdd-1fa8-4d41-b4b4-817b68684ff6` (`om`):
  `Waa app wacan laakiinse maalmahan waxa ku soo korodhay cilad weyn oo dhib ku noqon karta macaamiisha adeegsan jirtay appka Ebir. Waa maxay OTP waa dhib, xataa ma shaqaynayo oo Emailkayga wax ba u ma dirayo. Kolba waan eegayaa ilaa imika ma hayo waa saddex maalmood.`
  Draft gold: `reliability: negative`. Default predicts `ui`, `reliability`,
  `app_performance`, and `other` negative; tuned predicts only
  `app_performance` and misses reliability.
- **Aspect and polarity errors in code-switched text** —
  `14ac5a30-2f24-49b6-8e97-c7ecd3654d41` (`mixed`):
  `This app is so simple to use and secured. But while generating receipt or ደረሰኝ its required additional app XML viewer or PDF conversion app. Why? Can we view the receipt through jpg viewers?`
  Draft gold: `ui: positive`, `security: positive`, `other: negative`. Tuned
  misses security, predicts `ui` negative, `other` neutral, and adds
  `reliability`, `app_performance`, and `delivery_experience` false positives.
- **Sentiment polarity inversion** —
  `3196f44b-e61c-4ac4-ac54-eb1c75cdd774` (`am`): a review saying the app would
  not open and that removing an obstruction fixed the experience has draft gold
  `app_performance: positive`, but the model predicts negative polarity
  confidently. The review's mixed narrative/contrast is a clear sentiment error
  pattern rather than just a threshold issue.

Representative errors from the student-audited verified view:

- **Positive product/service review mapped to extra aspects** —
  `1d72a6fe-3535-4b4e-8df7-973b0c3d9e79` (`am`):
  `አገልግሎታችሁ እና የምታቀርቡት ምርት በጣም ምርጥ ነው. ዋጋው ግን ትንሽ የተጋነነ ይመስላል. ይሁን እንጂ ከሌሎች አንጻር አሪፍ ነው.`
  Gold: `customer_service: positive`, `product_quality: positive`,
  `other: negative`. Default predicts five aspects including `ui`,
  `transaction_speed`, `payment_experience`, and `app_performance`, and labels
  `other` neutral instead of negative; tuned still predicts `transaction_speed`
  positive and `other` neutral. This accumulates false-positive aspect pairs.
- **Positive UI comment predicted negative** —
  `2e49c0f7-5725-44a3-a41b-6f4c546783ee` (`mixed`): a long review says the app
  is great overall, that the online option loses money, and that the interface
  is well done. Gold: `ui: positive`, `customer_service: negative`,
  `payment_experience: negative`. Both thresholds predict `ui: negative` with
  high confidence (0.8834) and add several extra negative aspects
  (`reliability`, `app_performance`, `delivery_experience`); tuned also predicts
  `other: negative`. This demonstrates how mixing praise and complaints within
  one review causes aspect-sentiment spillover.
- **Neutral vs negative / positive ambiguity in short reviews** — additional
  audited sentiment errors include `2823f87b-...` (`am`, gold `ui: neutral`,
  predicted `ui: positive`) and `1fce37bf-...` (`mixed`, gold `ui: neutral`,
  predicted `ui: negative`). These short, nuanced, or code-switched reviews are
  consistent with the low neutral F1.

## 6. Interpretation and limitations

1. **These are not gold test results.** Full-test results rely on AI draft
   labels; 403 test rows were never student-audited. Audited results cover only
   54 rows chosen with a hard-case-enriched protocol and reviewed by one
   student, with 6 rows excluded as unsure.
2. **Aspect detection dominates errors.** Full-test default has 441 aspect false
   positives vs 82 false negatives; tuned reverses the trade-off (218 vs 135).
   The model over-predicts at 0.5 and loses recall at the validation-tuned
   thresholds.
3. **Rare classes are not usable yet.** `product_quality` (2 draft support, 15
   audited support) has zero predictions, and `delivery_experience` has support
   3. The TASK 013 audit also flagged `product_quality` ambiguity: many
   additions were generic app/service reviews rather than purchased-product
   quality. These labels require native-speaker/taxonomy review before being
   treated as authoritative.
4. **Tuned metrics are validation-selected, not test-selected.** No test labels
   were used to tune thresholds or the model, but the tuned values inherit the
   validation selection step and should not be compared as an unbiased method
   win.
5. **Sentiment is weaker than gold-conditioned sentiment once aspect errors are
   included.** Gold-conditioned macro F1 is 0.7432 (full draft) / 0.6547
   (audited), but end-to-end pair macro F1 is only 0.2035 / 0.1870 default.
   Neutral sentiment remains difficult (F1 0.51 full / 0.42 audited under
   gold aspects).
6. **Truncation and CPU scope.** Max length 128 truncates 5/463 test reviews;
   inference was CPU-only; no repeated seeds or confidence intervals were
   computed for this frozen-checkpoint evaluation.
7. **No evidence spans.** TASK 012 heads do not predict rationale spans, so
   evidence-based evaluation and evidence-highlighting deployment are not
   claimed.

## 7. Validation and determinism

- `configs/t015_final_eval_demo.toml` pins input/checkpoint hashes and the
  label/threshold contract; source data, split, annotations, audit subset, and
  TASK 012 checkpoint were not modified (`inputs_unchanged_during_run: true`).
- The final `run --overwrite` completed at `2026-12-27T19:23:24.033062+00:00`
  (started `19:22:50.681168+00:00`); CPU inference took 28.45 s.
- `t015_final_eval.py validate` passed input, label-map, and threshold checks.
- `t015_final_eval.py run --overwrite` and `check` passed with 9 output files
  verified and no failures. Checks include metric/file consistency, detailed
  metrics vs report consistency, and that error examples stay aligned with
  their summaries.
- A second full run on the same frozen inputs produced byte-identical outputs
  for all eight deterministic artifacts (predictions, error JSONL, detailed
  metrics JSON). `manifest.json` and `final_evaluation_report.json` contain
  timestamps/runtime and therefore vary by run.
- `py_compile` passed for `scripts/t015_final_eval.py`.
- Current artifact hashes:
  - `final_evaluation_report.json` (932,440 bytes):
    `0bc2f07346f67dc384dbd8e0399762740717adec368619fe84c3449ac958ee63`
  - `manifest.json` (16,639 bytes):
    `95e594c98e85b8e16cbf0dbf980a2cd8cac10badc6b4dae78ccdb203a3a6afdb`
  - `full_test_draft_metrics.json` (409,001 bytes):
    `4ede8ef757d0361793cc105cf33ee1fd9e611a97a2b44ac6066e2e73edbf9543`
  - `audited_verified_metrics.json` (397,820 bytes):
    `7ae10fe6d41fdf78e3d97e4dc5c353cdfb42d2eb777373d62544150e20077f78`
  - `full_test_draft_predictions.jsonl` (586,326 bytes):
    `b1eaab329f2a4a64e4d89ea9bea1d6df5790b43c1da6c6fc9ab10bb7fd0d00e9`
  - `audited_verified_predictions.jsonl` (72,424 bytes):
    `6e046b4386cd087fbb176c7155aef65c7061a11c1a926e9ce76d1c6e5ea58aed`
  - Error files:
    `full_test_draft_errors_default_0_5.jsonl` (403,820 bytes,
    `f7178fb5efbb4f0824c18316a561bb94ef7af1b1e88a864b9a7e58084e667bd8`),
    `full_test_draft_errors_tuned.jsonl` (257,339 bytes,
    `da92ea62b8f2870fcb64a137c2316093c745756a6986160813adf6351cec1cda`),
    `audited_verified_errors_default_0_5.jsonl` (98,598 bytes,
    `776af3929ed5a1c5cf800778f1a395885d451f300095309c57abd8f141a97576`),
    `audited_verified_errors_tuned.jsonl` (66,481 bytes,
    `fb24106748868970b0a810c77024cbbcfd8b8a7ac6225cd734d359eb510d888f`).

Full per-aspect, per-language, baseline, and error records are in
`runs/t015_final_eval/final_evaluation_report.json` and the per-view metrics
JSON files. The interactive local demonstration is documented in
`docs/research/14_gradio_demo.md`.
