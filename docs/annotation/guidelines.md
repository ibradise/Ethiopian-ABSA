# ABSA Annotation Guidelines (Draft v1)

**Task:** TASK 008 — `assistant_draft` labels for 3,087 in-target Play Store
reviews (Amharic, Afaan Oromoo, mixed). **These are drafts for user review, not
ground truth.**

## 1. Unit and output

Annotate **one review at a time**. A review may mention zero, one, or several
aspects. Each aspect gets **one** sentiment label and one short evidence quote.

```json
{"review_id":"...","application":"...","language":"am","aspects":[{"aspect":"ui","sentiment":"positive","evidence":"...","confidence":"high","note":""}],"annotator":"assistant_draft","annotation_version":"absa_v1","review_status":"pending_review"}
```

- `aspects: []` means **no feature/aspect is evaluated** (generic praise,
  greetings, names, spam, unintelligible text). Such reviews are kept.
- Allowed `aspect`: `ui`, `transaction_speed`, `reliability`,
  `customer_service`, `security`, `payment_experience`, `app_performance`,
  `delivery_experience`, `product_quality`, `other`.
- Allowed `sentiment`: `positive`, `negative`, `neutral`.
- Allowed `confidence`: `high`, `medium`, `low`.
- Only `aspect=="other"` needs a short `note`; otherwise `note` may be omitted
  or `""`.
- Copy `application` and `language` exactly from the input review.
- Do not add extra top-level fields. Do not change `review_text`.

## 2. Aspect definitions

| Aspect | Use for |
|---|---|
| `ui` | Ease of use, navigation, design, layout, clarity, language/UX |
| `transaction_speed` | Speed/latency of transfers, payments, loading transactions |
| `reliability` | Works/doesn't work, errors, crashes, stuck transfers, downtime, failed transactions |
| `customer_service` | Support, call center, branches, staff, response/resolution |
| `security` | Fraud, safety, OTP/PIN, trust, account security, unauthorized access |
| `payment_experience` | Deposits, withdrawals, top-ups, bills, airtime, fees, payment methods |
| `app_performance` | Installation, updates, login/registration, compatibility, battery/size, general app operation |
| `delivery_experience` | Product delivery/shipping for e-commerce (only delivery issues) |
| `product_quality` | Quality/authenticity/condition of a purchased product |
| `other` | A clear feature/domain aspect not covered above (use `note`, e.g. `loan`, `merchant`, `agent`, `card`) |

Choose the **most specific** aspect. If a sentence says "the app is fast", use
`app_performance` (not `transaction_speed`) unless it refers to a transfer or
payment. If "money doesn't arrive / transaction fails", use `reliability` (and
`transaction_speed` too if delay/slowness is explicitly mentioned). Do not split
one issue into several near-duplicate aspects.

## 3. Sentiment

- `positive`: explicit praise, satisfaction, recommendation, thanks for a good
  feature.
- `negative`: complaint, failure, frustration, criticism.
- `neutral`: factual/descriptive statement about an aspect, a question, or a
  clearly mixed/balanced evaluation whose overall polarity is not one-sided.
  For a mixed sentence with two different aspects, label each aspect
  separately (e.g. praise UI, criticize transfer speed).
- Do **not** use the star rating to set sentiment. Judge the text.
- Sarcasm/irony: label the intended meaning; mark `low` confidence if unsure.
- Profanity/insults: only aspects if a feature is actually evaluated, otherwise
  `aspects: []`.

## 4. Evidence

- `evidence` must be a **verbatim contiguous substring** of `review_text`
  (if spacing/punctuation differs, use a substring of `normalized_text`).
- Keep it short: the minimal phrase/clause supporting the aspect and sentiment
  (usually 1–6 words; avoid quoting the whole review unless very short).
- Do not paraphrase, translate, or fix spelling in evidence.
- Every aspect needs its own evidence; the same phrase may support two aspects
  only if it genuinely does.

## 5. Confidence

- `high`: clear aspect and clear polarity.
- `medium`: aspect/polarity is readable but implicit, short, or ambiguous.
- `low`: unclear language, possible sarcasm, mixed signals, or weak guess.
- Use `low` generously for unclear Oromo/mixed text; do not hide uncertainty.

## 6. No-aspect and edge cases

- Generic praise/complaint with no feature ("በጣም ጥሩ ነው", "nice app", "Bayee
  gaaridha") → `aspects: []`.
- Greetings, blessings, names, phone numbers, single words, unintelligible
  strings, pure spam → `aspects: []`.
- A review that only says "I like Telebirr/CBE" without saying why → no aspect
  (unless it clearly describes the app/service in general; keep conservative).
- Questions like "how do I register?" do not evaluate an aspect unless they
  complain about it; prefer `aspects: []` or `neutral` for a clear feature
  question (e.g. app compatibility/deposit feature).
- Multiple issues: include all distinct aspects with their own polarities.
- Code-switching (Amharic/Oromo/English) is normal; label meaning, not language.
- Do not infer facts not in the text.

## 7. Worked examples

1. "ቴሌብር አፑ ጥሩ ነው ግን ግብይት በጣም ይዘገያል"
   - `ui` / positive / evidence `ቴሌብር አፑ ጥሩ ነው` / medium
   - `transaction_speed` / negative / evidence `ግብይት በጣም ይዘገያል` / high
2. "ገንዘብ ከአካውንቴ አይወጣም"
   - `reliability` / negative / evidence `አይወጣም` / high (or `payment_experience`
     if the withdrawal feature itself is the focus; choose the most specific and
     be consistent)
3. "በጣም ጥሩ ነው" → `aspects: []`
4. "ሰላም ለሁሉም" → `aspects: []`
5. "App baayyee gaariidha, garuu dabalata kaffaltii baayee qaala" (mixed)
   - `app_performance` or `ui` / positive for the first clause (pick specific
     only if clear; otherwise omit generic praise)
   - `payment_experience` / negative for fees / high
6. "The login is slow and the app crashes when I open it"
   - `app_performance` / negative (one aspect; do not add `reliability` for the
     same crash unless a separate payment failure is mentioned)
