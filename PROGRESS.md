# PROGRESS.md

Log of completed tasks, technical decisions, files, test results, and limitations.

---

## TASK 001 — Data Source Research & Collection Strategy Report
**Status:** Completed — reviewed and approved by user (2026-11-17)
**Date:** 2026-11-17

### What was done
- Researched and verified (via live web evidence) Google Play sources for Telebirr,
  CBE Mobile Banking, CBEBirr Plus, beU Delivery, ZMall, telebirr partner/remit —
  package IDs and review counts recorded.
- Verified the current (2026) status of `google-play-scraper` v1.2.7: review fetching
  works via continuation-token loops (`count=199` workaround); `search()` broken
  (issue #238, irrelevant to us); rate limiting on large pulls.
- Reviewed existing datasets: AfriSenti (amh 9,483 / orm 2,494 tweets), rasyosef
  amharic-sentiment, EthioEmo (amh+orm), EthioSenti (Tigrinya only), Amharic news
  corpora (israel/, dagn/), EthioNLP/EthioLLM resources. No ABSA dataset exists for
  our domain/languages — our labeled set will be novel.
- Assessed Telegram/Telethon: technically feasible; current Telegram ToS prohibits
  scraping platform data to train AI/ML models → recommended deprioritizing it for
  review collection; documented limitation instead.

### Technical decisions
- Primary collection: Play Store reviews via `google-play-scraper` with throttling,
  raw JSONL storage, `reviewId` dedupe, storefront/lang variants to maximize recall.
- Language verification probe (~200 reviews/app) required **before** full collection.
- Afaan Oromoo gap plan: Play probe → AfriSenti orm + EthioEmo orm seed data →
  documented Oromo domain-adaptation corpora if needed.
- Excluded `michsethowusu/amharic-sentiments-corpus` (machine-generated labels —
  violates authentic-data rule).

### Files created
- `TASK.md`
- `docs/research/data_sources_report.md`

### Test results
- Research task only; no code executed.

### Known limitations
- Language mix of Play Store reviews not yet measured (needs probe run — proposed
  as the next task).
- Afaan Oromoo review scarcity confirmed by survey; mitigation plan documented.
- Telegram ToS restricts AI-training use of scraped content.

### Next recommended task
- **TASK 002 (approved & executed):** Play Store language-verification probe.

---

## TASK 002 — Play Store Language-Verification Probe
**Status:** Completed (awaiting user review)
**Date:** 2026-11-17

### What was done
- Created `.venv` (python3.12 venv via `--without-pip` + get-pip.py; system lacked
  `python3-venv`/sudo). Installed only `google-play-scraper 1.2.7` + `pandas 3.1.1`.
- Wrote `scripts/probe_play_reviews.py`: throttled probe (2s sleeps) fetching newest
  reviews for 5 apps × 3 storefront variants (`et-am`, `et-en`, `us-en`).
- Classified languages per review: Ethiopic script → amharic; Latin → keyword heuristic;
  empty → other. Manual sample audit confirmed classification quality.
- Probe ran successfully end-to-end, no errors.

### Key results
- **Amharic: GO** — `et`+`am` storefront yields 47–54% Amharic reviews
  (telebirr 94/199, CBE 56/103, CBEBirr 13/34).
- **Afaan Oromoo: effectively absent** from Play reviews (0/~1,700 probed) —
  confirmed; Oromo sentiment data to come from AfriSenti orm + EthioEmo orm datasets.
- `latin_unknown` bucket is mostly informal English + romanized text; small; refine
  during cleaning stage.
- Full collection recommendation: telebirr + CBE + CBEBirr Plus with `et-am`+`et-en`
  variants, deduped on review_id; beU/ZMall as supplementary (English-dominant).

### Files created
- `.venv/` (environment)
- `scripts/probe_play_reviews.py`
- `data/raw/probe/*.jsonl` (13 raw probe files, immutable) + `probe_summary.json/csv`
- `docs/research/play_probe_results.md`

### Test results
- Probe executed: all 5 apps × 3 variants attempted; 0 fetch errors
  (beu et-am returned 0 reviews — storefront had none; zmall et-am returned 1).

### Known limitations
- Newest-first probe; historical review depth unknown until full run.
- Language labels from heuristic classification, not a trained detector.
- Afaan Oromoo review scarcity confirmed — corpus limitation documented.

### Next recommended task
- **TASK 003 (proposed):** Full data collection run — throttled, continuation-token
  loops for telebirr / CBE / CBEBirr Plus (+beU/ZMall supplementary), raw JSONL with
  full metadata per AGENTS.md §7 schema, collection log per app. Awaiting approval.

