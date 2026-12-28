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
**Status:** Completed — reviewed, approved, and committed (2026-11-17)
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
- **TASK 003 (in progress):** full Play Store collection run.

---

## TASK 003 — Full Play Store Data Collection
**Status:** Completed — committed `c4a3c14`
**Date:** 2026-11-18

### What was done
- Wrote `scripts/collect_play_reviews.py`: resumable (skips existing `review_id`s),
  throttled (0.8 s), retry/backoff, continuation-token paging (`count=199`), per-run
  manifest at `data/raw/play/manifest.json`.
- Fixed a resume flaw found during testing: the "caught up" early-stop skipped older
  history when a previous run had capped mid-history. Removed; now always pages to end
  or cap.
- Ran capped test (300/variant, 2 apps), verified dedupe/resume, then full runs.
- Collected **33,016 unique reviews** (0 duplicate IDs) across telebirr, CBE,
  CBEBirr Plus, beU, ZMall; appended to immutable `data/raw/play/*.jsonl`.
- Analyzed language distribution by hand sampling — discovered that the
  `latin_unknown` pool contains transliterated Amharic and Afaan Oromoo in Latin script,
  not just English.

### Results
- telebirr: 17,711 (973 script-Amharic) — more history remains available
- CBE: 11,243 (462 script-Amharic) — history exhausted
- CBEBirr Plus: 2,467 (90 script-Amharic) — history exhausted
- beU 898 (21), ZMall 322 (5)
- Total: 1,729 script-Amharic + 17,500 Latin-script mixed (incl. transliterated
  Amharic/Oromo) + 13,217 heuristic-English
- Date coverage: 2014 → 2026-11-17

### Files created/modified
- `scripts/collect_play_reviews.py`
- `data/raw/play/*.jsonl` (10 files) + `manifest.json`
- `docs/research/collection_report.md`
- `TASK.md`, `PROGRESS.md`

### Test results
- Test run: dedupe and resume verified; second run produced 0 duplicates.
- Full runs: 0 unhandled errors; manifest statuses `complete` or `cap_reached` only.
- Duplicate audit: 33,016 records / 33,016 unique IDs.

### Known limitations
- Language labels are heuristic, not a trained classifier; `latin_unknown` mixes
  languages (transliterated Amharic, Oromo, Arabic, informal English).
- Play API exposes limited review history; `et-am` pools exhaust quickly.
- telebirr still has unexploited depth if more Amharic volume is needed later.

### Next recommended task
- **TASK 004 (completed):** Stage 2 — language identification and
  normalization/cleaning pipeline reading `data/raw/` and writing `data/processed/`
  (Fidel homophone normalization, Qubee normalization, dedupe, noise removal,
  code-switching/romanization handling), with raw-vs-processed demo output.

---

## Correction — TASK 003 revised (2026-11-19)

**What went wrong:** the first TASK 003 collection reused the TASK 002 probe's
`classify()` heuristic and stored `detected_language` inside raw records. Collection
must not contain interpretations; language ID belongs to Stage 2 with an evaluated
method. The labels were also demonstrably incomplete (transliterated Amharic and Oromo
were missed).

**Decision:** delete the affected raw output, make the collection script pure, and
re-fetch. The first TASK 003 run was never committed, so no history rewrite is needed.

**Script changes applied:**
- Removed all language-detection logic from collection.
- Added `schema_version: "raw_v1"` per record and manifest `_meta`.
- Added `collection_run_id`, `package_id`, `replied_at`.
- Added schema guard that blocks appending to files with a different schema; old
  manifests are archived rather than overwritten.
- Retained throttling, backoff retries, continuation paging, dedupe/resume, manifest,
  and interrupt handling.

**Tests run:** `py_compile` OK; schema guard blocks the existing old-schema files;
`build_record()` produces the new schema with no language field.

**Cleanup done (2026-11-19):** removed the old enriched `data/raw/play/` (33k dataset)
and the superseded `docs/research/collection_report.md`; removed `scripts/__pycache__/`.
`data/raw/probe/` was restored from git and is kept as the TASK 002 verification
evidence (heuristic labels, clearly marked provisional).

**Re-fetch (2026-11-19):** ran B+ deep collection
(`--max-per-variant 200000`) on the pure script. Result: **33,272 unique records**,
0 duplicates, 0 language fields, 1,741 (5.2%) with Ethiopic characters, 2014 → 2026.
Full report at `docs/research/collection_report.md`.

**Key finding — API ceiling:** Play returned empty pages before the cap for every
variant (telebirr 91 pages / 17,969 records; CBE 57 / 11,243; CBEBirr 13 / 2,466).
Expansion probes all failed to add reviews: `us`+`en` storefront returned the
identical set, `Sort.MOST_RELEVANT` 0 new, star filters 1/5 0 new, `lang=om` 1 new in
2,985. The collected volumes are the practical ceiling of this method.

**Bug found and fixed:** dedupe was seeded only from the target file, so a new
variant file could duplicate another variant's reviews. The `us`+`en` probe surfaced
it (identical set collected twice). Fix: `seen_for_app()` seeds the guard from all
`<app>_*.jsonl`; the duplicate files and their manifest entries were removed.
Also added `--variants country:lang` CLI option and corrected `status` so an empty
page marks a variant `complete` (with `stop_reason`) instead of `partial`.

**Tests run:** `py_compile` OK; re-fetch completed with 0 errors; global duplicate
audit 33,272/33,272 unique; no `language`/`detected_language` field present;
cross-variant duplicate check verified against `et`+`en` (100% overlap detected).

**Next:** user review of the re-fetched data and collection report, then approval to
commit; afterwards Stage 2 (normalization + language handling) is the proposed task.

---

## TASK 004 — Stage 2: Normalization, Cleaning & Language Identification
**Status:** Completed — committed `b92aaf7` (2026-12-06)
**Date:** 2026-12-06

### What was done
- Added light reproducibility: `configs/stage2.toml`, `requirements.lock`,
  `data/raw/play/SHA256SUMS`; build verifies raw checksums and derives a deterministic
  `processing_run_id` (UUID5 of config hash + raw checksums).
- Wrote `scripts/build_processed.py`: Amharic homophone normalization (vowel order
  preserved), Ethiopic punctuation → ASCII, URL/@mention removal, whitespace collapse,
  Latin case folding + repeat collapse for Qubee, exact-duplicate removal, noise removal,
  rule-based language ID (`am`/`om`/`en`/`mixed`/`unknown`).
- Wrote `scripts/audit_language_id.py` (`--make`, `--score`, `--rescore`).
- Created a stratified 300-review audit sample and labeled it with the AI assistant
  (provisional; human verification pending); computed per-class metrics.
- Fixed a rules flaw found by the audit: brand names (`telebirr`, `cbe`, …) were counted
  as Amharic-transliteration evidence, mislabeling English reviews as `mixed`.
  Removing brand tokens raised overall audit accuracy from 0.763 to 0.907.
- Wrote `docs/research/normalization_report.md`; updated `README.md`, `TASK.md`.

### Results
- Raw 33,272 → kept **21,185**; dropped 12,087 (`duplicate_text` 10,859,
  `empty_after_clean` 951, `no_letters` 277); every drop recorded in `dropped.jsonl`.
- Languages: `en` 16,387 · `unknown` 2,805 · `am` 1,485 · `om` 286 · `mixed` 222.
- Audit (300 rows, seed 42, labels produced by the AI assistant — provisional):
  accuracy **0.907**; F1 am 0.973, om 0.967, en 0.904, mixed 0.914, unknown 0.677.
- Build is idempotent (second run byte-identical `reviews.jsonl`); raw verified unchanged
  by checksums.

### Files created/modified
- `scripts/build_processed.py`, `scripts/audit_language_id.py`
- `configs/stage2.toml`, `requirements.lock`, `data/raw/play/SHA256SUMS`
- `data/processed/reviews.jsonl`, `dropped.jsonl`, `stats.json`,
  `language_audit_labeled.tsv`, `language_audit_metrics.json`,
  `language_audit_labels.tsv`
- `docs/research/normalization_report.md`, `README.md`, `TASK.md`, `PROGRESS.md`

### Test results
- `py_compile` OK for both scripts; build runs end-to-end without errors.
- Idempotence verified via SHA-256 of `reviews.jsonl` across two builds.
- Raw checksum verification passes; audit scoring runs (300 labeled rows).

### Known limitations
- Rule-based language ID: strong am/om precision (0.98/0.95) but English recall 0.84 on
  very short fragments; `unknown` (13.2%) is an "insufficient evidence" bucket.
- LID is a **documented heuristic baseline**, not SOTA. Audit labels are AI-produced
  and were used to tune the rules (optimistic); human verification + κ pending.
  Decision (2026-12-06): keep the baseline for Phase 1; a GlotLID/AfroLID-based upgrade
  is documented as future work (see `normalization_report.md`).
- Afaan Oromoo exists only in Latin script; 286 rows detected.
- Half of raw rows are exact-text duplicates (generic reviews); one copy kept.

## TASK 005 — External Amharic/Oromo Data Acquisition (2026-12-07)

**Status:** Completed — committed `ff120c5` (2026-12-09)

### What was done
- Downloaded and pinned four benchmarks: AfriSenti (official GitHub, CC BY 4.0),
  EthioSenti (MIT), EthioEmo (MIT), EthioHate (MIT). Only `am`/`om` rows kept.
- Added `scripts/textnorm.py` and refactored `scripts/build_processed.py` to
  import it (Stage 2 output unchanged).
- Added `scripts/fetch_external.py` (urllib + pandas, no new dependencies):
  pinned download, column/count verification, language filter, normalization,
  cross-dataset dedupe, manifests, SHA-256 checksums, `--verify`.
- Raw payloads and the derived corpus are gitignored; manifests, checksums,
  config, script, and report are tracked.

### Key corrections found
- `masakhane/afrisenti` HF mirror is broken: its `orm` train split is English
  (11,763 rows). Switched to the official GitHub release and its valid splits.
  Real AfriSenti Oromo = 2,492 (dev 396 + test 2,096); no public train split.
- EthioSenti is not Tigrinya-only (amh 9,480, oro 2,492, tig 55,764), but all
  its Amharic/Oromo rows duplicate AfriSenti → 0 net contribution.
- `data_sources_report.md` D1/D3/D4 corrected.

### Results
- Raw 156,437 → in-target 100,673 → after noise 100,628 → **kept 81,974**
  (am 62,576 / om 19,398); dropped 18,699 (`duplicate_text` 18,654,
  `empty_after_clean` 45).
- `external_fetch_run_id = 8412692b-57e9-5b91-817b-8e79497421f4`; config SHA-256
  `e6570ba1…f1df3`; 17 raw files verified.
- Full report: `docs/research/external_data_report.md`.

### Files created/modified
- `configs/external.toml`, `scripts/fetch_external.py`, `scripts/textnorm.py`
- `scripts/build_processed.py` (refactor only)
- `data/external/manifests/*.json`, `data/external/SHA256SUMS`,
  `data/external/README.md`
- `data/processed/external_corpus.jsonl`, `external_dropped.jsonl`,
  `external_stats.json` (gitignored)
- `docs/research/external_data_report.md`, `docs/research/data_sources_report.md`
- `.gitignore`, `README.md`, `TASK.md`, `PROGRESS.md`

### Test results
- Two consecutive fetches → byte-identical corpus and dropped files.
- `fetch_external.py --verify` passes (17 files, checksums + expected rows).
- Language purity: corpus contains only `am`/`om`.
- Stage 2 rebuilt after refactor: same build ID `39a1f791…` and
  `reviews.jsonl` SHA-256 `77cdc13b…0053b30a`; raw Play data untouched.
- Both scripts compile.

### Known limitations
- External data is tweets/social text; no ABSA labels and strong domain mismatch.
- Oromo remains smaller (19,398 vs 62,576 Amharic).
- Exact-duplicate dedupe only; paraphrase leakage across Twitter-derived sets
  remains possible.
- EthioHate contains offensive text; used only as unsupervised corpus.

## TASK 006 — Play Store Domain Expansion (2026-12-09)

**Status:** Completed — committed `eee9851`
**Stage:** Phase 1 → Stage 1 (Data Collection)

### What was done
- Extended `APPS` in `scripts/collect_play_reviews.py` from 5 to **41 apps**
  (36 new bank/payment/e-commerce/delivery apps; package IDs as in `TASK.md`).
- Collected with `et:am` + `et:en`, `Sort.NEWEST`, cap 5,000/variant in batches;
  M-PESA re-run at cap 20,000 after the first pass hit the cap.
- Appended new per-app files to `data/raw/play/`; old raw files untouched.
  Regenerated `SHA256SUMS` over `*.jsonl` only (manifest excluded so Stage 2
  build IDs stay deterministic).
- One combined Stage 2 run over old + new raw.
- Wrote `docs/research/play_expansion_report.md`; updated `TASK.md`,
  `README.md`.

### Key findings
- **No Oromo Play locale:** `et:om` and `et:so` return the `en` stream
  (100% overlap); `et:am` is a separate small Ethiopic stream. Oromo appears as
  Latin script inside `en`.
- M-PESA pagination is non-monotonic: pages 1–26 returned seen rows, pages
  27–32 new rows; a second pass added 1,034 more.
- 41 apps × 2 variants = 82 files; all manifest entries `complete`; 12 empty
  variant files retained as "attempted but 0" evidence.
- CBE Superapp (`com.cbe.superapp`) still returns 0; skipped.

### Results
- Raw **33,272 → 58,659** (+25,387); 82 raw files verified.
- Stage 2: kept **35,734**; dropped 22,925 (`duplicate_text` 20,693,
  `empty_after_clean` 1,722, `no_letters` 510).
- Languages: am **2,202** (was 1,485), om **520** (was 286), mixed **365**
  (was 222), en 28,161, unknown 4,486.
- In-target **1,993 → 3,087** (+54.9%): am +717, om +234, mixed +143.
- Old apps kept 21,185 → 20,372 because dedupe now runs globally across apps.
- `processing_run_id = d19bbfb5-8efa-5fdd-83eb-0fd1372668a8`;
  config SHA-256 `7436046b…924011`.

### Files created/modified
- `scripts/collect_play_reviews.py` (expanded `APPS`)
- `scripts/audit_language_id.py` (fixed `newlintase=` typo in `--score` path)
- `data/raw/play/*.jsonl` (72 new), `manifest.json`, `SHA256SUMS`
- `data/processed/reviews.jsonl`, `dropped.jsonl`, `stats.json`,
  `language_audit_metrics.json` (regenerated)
- `docs/research/play_expansion_report.md`, `TASK.md`, `PROGRESS.md`,
  `README.md`

### Test results
- Stage 2 verifies all raw checksums; old raw checksums unchanged.
- 41 app totals audited (`58,659`), all 82 variants `complete`.
- Frozen LID audit rescored: 296 rows, accuracy **0.916** (was 0.907);
  am 0.973 / om 0.967 / en 0.916 / mixed 0.914 / unknown 0.710 F1.
- New-app 40-row agent spot-check: 26/40 agreement; errors concentrated in
  Latin-script Oromo vs English, Somali→om, short/filler text.
- Both modified scripts compile.

### Known limitations
- Not a full re-labeled 300-row LID sample (would need native-speaker labels);
  acceptance box left unchecked with the deviation documented.
- In-target share stays low (~8.6%); most raw is English; many duplicates.
- Oromo remains scarce and hard to detect; Somali may be mislabeled as `om`.
- More raw data is not more labels; ABSA annotation is still the bottleneck.

### Next recommended task
- **TASK 008 (tokenizer):** Stage 3 — custom BPE/WordPiece tokenizer on Play +
  external `normalized_text`, with token-split inspection. (TASK 007 became the
  naming cleanup below.)
- Or, if prioritised: **ABSA annotation** of the expanded Play pool (needed
  before any model training).

## TASK 007 — Naming & Order Cleanup (2026-12-09)

**Status:** Completed — committed `a40465b`

### What changed
- Renamed scripts to task order: `t002_probe_play.py`,
  `t003_collect_play.py`, `t004_build_processed.py`,
  `t004_audit_language.py`, `t005_fetch_external.py`; `textnorm.py` unchanged
  (shared library).
- Renamed configs: `t004_cleaning.toml`, `t005_external.toml`.
- Split processed output: `data/processed/play/` (reviews, dropped, stats,
  `lid_audit_*`) and `data/processed/external/` (corpus, dropped, stats).
- Renamed reports to `docs/research/01_…`–`06_…` in task order.
- Audit script now derives paths from config and imports `detect_language`
  from `textnorm`; no dependency on a renamed script.
- Updated `.gitignore`, README, external README, report commands; historical
  entries above kept untouched.

### Rename map
| Old | New |
|---|---|
| `data/processed/reviews.jsonl` | `data/processed/play/reviews.jsonl` |
| `data/processed/dropped.jsonl` | `data/processed/play/dropped.jsonl` |
| `data/processed/stats.json` | `data/processed/play/stats.json` |
| `data/processed/language_audit_labeled.tsv` | `data/processed/play/lid_audit_labeled.tsv` |
| `data/processed/language_audit_labels.tsv` | `data/processed/play/lid_audit_labels.tsv` |
| `data/processed/language_audit_metrics.json` | `data/processed/play/lid_audit_metrics.json` |
| `data/processed/external_corpus.jsonl` | `data/processed/external/corpus.jsonl` |
| `data/processed/external_dropped.jsonl` | `data/processed/external/dropped.jsonl` |
| `data/processed/external_stats.json` | `data/processed/external/stats.json` |

### Results
- Stage 2 rerun: raw 58,659 → kept 35,734; am 2,202 / om 520 / mixed 365 /
  en 28,161 / unknown 4,486; drops 22,925 — identical to TASK 006.
- New `processing_run_id = cbe0b58d-67c8-5d00-be0a-3bd819b627fa`;
  config SHA-256 `64fe06aa…3360` (processed-dir change legitimately changes
  the config hash).
- LID rescore: 296 rows, accuracy 0.916 (unchanged).
- `t005_fetch_external.py --verify`: 17 files OK. All scripts compile.

### Next recommended task
- **TASK 008 (tokenizer):** Stage 3 — custom BPE/WordPiece tokenizer on Play +
  external `normalized_text`, with token-split inspection.
- Or **ABSA annotation** of the expanded Play pool before model training.

## TASK 008 — ABSA Draft Annotation (2026-12-10)

**Status:** Completed — approved 2026-12-19

### What was done
- Built `data/annotation/annotation_pool.jsonl` from the 3,087 in-target Play
  rows (`am` 2,202 / `mixed` 365 / `om` 520); no external rows included.
- Wrote guidelines (`docs/annotation/guidelines.md`) with 9 task aspects + `other`,
  3 sentiments, exact-evidence rule, confidence scale, no-aspect rule.
- Annotated all 3,087 reviews as `assistant_draft` in 9 language-homogeneous
  LLM batches; every batch validated before merge.
- Merged and validated full set; exported flat TSV and stats.
- Independent 120-row audit (60 am / 30 mixed / 30 om): 106/120 rows fully OK
  (88.3%), 43/56 aspect rows OK (76.8%); 14 minor flags, 0 polarity errors.
  Cleaned the 14 flagged rows (mostly generic-praise over-labeling).
- Wrote `docs/annotation/annotation_report.md`; updated README/TASK/PROGRESS.

### Files created/modified
- `scripts/t008_annotation_tools.py` (`make-pool`, `merge`, `validate`,
  `validate-batch`)
- `data/annotation/annotation_pool.jsonl` (3,087)
- `data/annotation/absa_annotations.jsonl` (3,087)
- `data/annotation/absa_annotations.tsv` (3,394 data rows)
- `data/annotation/annotation_stats.json`
- `docs/annotation/guidelines.md`, `docs/annotation/annotation_report.md`
- `TASK.md`, `README.md`, `PROGRESS.md`

### Final counts
- Reviews: 3,087; with aspect 1,416; no aspect 1,671; aspect rows 1,723.
- Sentiment rows: negative 942 / positive 628 / neutral 153.
- Confidence rows: high 593 / medium 956 / low 174; 174 reviews have a
  low-confidence aspect.
- Top aspects: app_performance 484, ui 341, reliability 287, other 199,
  payment_experience 151, security 114.

### Test results
- `validate-batch` passed for every batch; `validate` passed full merge
  (3,087 exact coverage, schema/evidence checks, TSV + stats writing).
- `py_compile` passed for `t008_annotation_tools.py`.
- Audit diagnostic only; no post-cleanup re-audit.

### Known limitations
- Draft labels only; non-native annotator, native review required.
- Oromo/mixed weakest; generic-praise boundary and `other` taxonomy need review.
- 174 low-confidence reviews and 2 audit bad-evidence cases should be checked.
- Approved by user; committed with TASK 008.

### Next recommended task
- **TASK 009 (tokenizer)** — TASK 008 approved; custom BPE/WordPiece on Play +
  external `normalized_text`, with Amharic/Oromo split inspection.

---

## TASK 009 — AfriBERTa Tokenizer Audit & Vocabulary Extension (2026-12-19)

**Status:** Completed — approved 2026-12-19
**Stage:** Phase 1 → Stage 3 (tokenization; official AfriBERTa tokenizer extension route)
**Depends on:** TASK 007 processed data (external/Play); TASK 008 labels not required

### Route decision

Replaced the earlier custom-BPE/WordPiece idea with the instructor-approved
alternative: **use the official AfriBERTa tokenizer and extend its vocabulary**.
No from-scratch tokenizer training was performed. No MLM adaptation, embedding
resize, ABSA head training, or Gradio work was done in this task.

### What was done

- Pinned `castorini/afriberta_large` tokenizer at revision
  `231d92411ab8a99add67eda412ee948c74a4b179` (MIT, `XLMRobertaTokenizer`,
  base vocab 70,006). No model weights downloaded; no `torch` installed.
- Built Stage 3 audit corpus from `normalized_text`: Play `am/mixed/om` +
  external `am/om`; exact dedupe; 85,061 raw → 85,035 unique (26 duplicate rows
  removed from external only).
- Wrote `scripts/t009_extend_tokenizer.py` with subcommands `audit`, `select`,
  `extend`, `validate`.
- Baseline audit: token counts, tokens/word, tokens/char, fragmentation,
  UNK behavior, per-language and per-source slices, top fragmented words,
  word fragmentation TSV.
- Selected 150 Play-domain lexemes (107 `am`, 13 `mixed`, 30 `om`) from 973
  eligible candidates; added leading-space + plain variants (300 requested
  entries) via `add_tokens` with old IDs preserved.
- Saved extended tokenizer and metadata; validated reload, old-ID stability,
  contiguous new IDs, single-token matching, content decode round-trip, and
  before/after token counts.
- Updated requirements/config/README/TASK and wrote
  `docs/research/07_tokenizer.md`.

### Results

- Corpus: 85,035 unique rows; 7,455,406 chars; 1,372,610 words; baseline
  **2,415,222 tokens**; 1.7596 tokens/word; 0.3240 tokens/char; 41.78%
  multi-piece word rate; 8,398 UNK tokens (0.3477%).
- Play baseline: 3,087 rows, 47,352 tokens, 1.8391 tokens/word, 1.2312% UNK.
  External baseline: 81,948 rows, 2,367,870 tokens, 1.7581 tokens/word,
  0.33% UNK.
- Selected 150 lexemes; 300 token entries = **292 new IDs + 8 reused existing
  base-token IDs**; extended length **70,298** (base 70,006); new IDs
  70,006–70,297; old IDs unchanged.
- Token reduction:
  - Overall: 2,415,222 → 2,409,605 (**-5,617; -0.2326%**)
  - Play target: 47,352 → 44,917 (**-2,435; -5.1423%**)
  - Play `am`: 30,922 → 29,247 (-1,675; -5.4169%)
  - Play `mixed`: 9,321 → 8,957 (-364; -3.9052%)
  - Play `om`: 7,109 → 6,713 (-396; -5.5704%)
  - External: 2,367,870 → 2,364,688 (-3,182; -0.1344%)
  - Language overall: `am` -0.1524%, `mixed` -3.9052%, `om` -0.5038%.
- Complex examples improved: `ተመችቶኛል` 4→1, `ወድጄዋለሁ` 3→1, `ቴሌብር` 2→1,
  `በርቱ` 2→1, `አፕሊኬሽን` 3→1, `telebirr` 3→1, `birr` 2→1, `cbe` 2→1,
  `baay'ee` 3→1, `bareedadha` 3→1; `መተግበሪያ`/`የሚያስተካክሉት`/`walqunnamtii` remain
  unchanged.

### Test results

- `audit`, `select`, `extend`, `validate` ran end-to-end successfully.
- Validation passed all required checks: base/extended lengths match metadata;
  extended length formula holds (70,006 + 292 = 70,298); all old IDs unchanged;
  new IDs contiguous; 300 requested entries resolved (292 new, 8 reused);
  selected lexeme count 150 in 100–300 range; token-entry cap 300 respected.
- Every selected lexeme encodes as one token at start; all leading-space
  variants are used mid-sentence.
- Decode sample (500 rows, seed 42): base content/exact 445/500 (89.0%);
  extended content 445/500 (89.0%), exact 438/500 (87.6%). **0 content
  regressions**; 7 whitespace-only exact regressions reported as limitation.
- No model compatibility/quality test performed (no resize/MLM/training in
  TASK 009).

### Files created/modified

- `configs/t009_tokenizer.toml`
- `scripts/t009_extend_tokenizer.py`
- `tokenizer/base_tokenizer_stats.json`
- `tokenizer/word_fragmentation.tsv` (72,776 fragmented word types)
- `tokenizer/extension_candidates.tsv` (973 eligible, 150 selected)
- `tokenizer/extension_metadata.json`
- `tokenizer/afriberta_extended/tokenizer.json`
- `tokenizer/afriberta_extended/tokenizer_config.json`
- `docs/research/07_tokenizer.md`
- `TASK.md`, `README.md`, `PROGRESS.md`, `requirements.txt`,
  `requirements.lock`

### Known limitations

- Overall gain is small (0.23%) because external social-media text is 96% of
  rows; Play-domain gain is meaningful (5.14%). External Oromo gain 0.42%,
  external Amharic 0.07%.
- Exact decode has 7/500 whitespace-only regressions versus baseline; content
  round-trip has no regressions. Baseline decode itself is not lossless for
  rare Unicode/OOV (445/500 content-ok).
- Base tokenizer quirk: OOV characters encode as `<unk>` ID 3 while
  `unk_token_id` is configured as 4; both decode as `<unk>`. Unchanged and
  documented for TASK 010.
- 8 of 300 requested entries reused existing base vocabulary IDs; only 292 new
  IDs need embedding rows in TASK 010.
- 150 lexemes do not cover all agglutinative Amharic/Oromo forms; 72,776
  fragmented word types remain; external rows are still unlabeled for ABSA.
- Approved by user and committed with TASK 009.

### Next recommended task

- **TASK 010 (after TASK 009 review/commit):** resize AfriBERTa embeddings to
  `len(tokenizer) = 70,298` and run small MLM adaptation on Play + external
  `normalized_text`; install model dependencies only with approval (torch not
  currently installed). Do not start ABSA head training until adaptation is
  reviewed.

---

## Documentation Deliverable — Final Report & README Submission (2026-12-19)

**Status:** Completed — prepared for repository submission

### What was done

- Wrote `docs/final_report.md` as the end-to-end submission document:
  project overview, problem/objectives, data sources and why, collected volumes
  and why, processing steps, algorithms/tools and rationale, pretrained-vs-
  scratch distinction, implemented results, limitations/ethics, reproduction,
  and the clearly labeled planned Stage 4–6 pipeline.
- Updated `README.md` with author information, documentation links,
  accurate implemented-vs-planned status, and repository map.
- Kept `TASK.md` clean with no active task; no model/training work started.

### Files created/modified

- `docs/final_report.md`
- `README.md`

### Validation

- Checked all Markdown relative links in `README.md` resolve.
- Verified author information and key counts against project reports and stats.
- `git diff --check` passes (no whitespace errors).

### Limitations / next step

- Report honestly separates implemented Stage 1–3/annotation/tokenizer work
  from unimplemented model adaptation, evaluation, and deployment.
- `docs/presentation/` remains untracked/stale and is not part of this
  documentation submission.
- Next implementation task remains TASK 010 after approval.

---

## TASK 010A — ABSA Train/Validation/Test Split (2026-12-20)

**Status:** Completed — reviewed and committed

### What was done

- Created a deterministic split manifest for all 3,087 annotated Play reviews
  at exact 70/15/15: **2,161 train / 463 validation / 463 test**, seed 42,
  version `split_v1`.
- Grouped reviews by exact `normalized_text` before assignment (currently 0
  duplicate groups) and assigned at the `review_id` level so all aspects of a
  review remain together.
- Implemented seeded multi-label iterative greedy stratification over language,
  aspect presence, aspect class, and aspect–sentiment labels, with largest-
  remainder target allocation and exact split capacities.
- Marked `test` frozen for final evaluation only; documented that later MLM
  adaptation/tuning must not use test text.
- Kept `data/raw/`, `data/processed/`, `data/annotation/`, and the TASK 009
  tokenizer unchanged. Documented the TASK 009 pre-split tokenizer-selection
  caveat.

### Results

- Language: `am` 1,542/330/330; `mixed` 255/55/55; `om` 364/78/78.
- Aspect presence: with aspect 990/213/213; no aspect 1,171/250/250.
- Aspect rows: 1,202/260/261 (total 1,723); all 10 aspect classes occur in
  every split. Aspect counts are within about 1 row of proportional expectation.
- Aspect rows per split: `product_quality` 5/1/2; `delivery_experience`
  12/3/3; `customer_service` 39/9/9; `transaction_speed` 45/10/9.
- Sentiment rows: negative 661/139/142; neutral 106/23/24; positive 435/98/95.
- Rare/zero aspect–sentiment cells are explicitly reported in
  `docs/research/08_split.md`; applications present: 37 train / 30 validation /
  24 test out of 38.

### Validation and test results

- `python3 -m py_compile scripts/t010a_make_split.py` passed.
- `python3 scripts/t010a_make_split.py make` wrote 3,087 manifest rows with
  counts 2,161 / 463 / 463.
- `python3 scripts/t010a_make_split.py validate` passed all 10 checks and
  matched a deterministic rebuild byte-for-byte.
- Re-ran `make` and verified SHA-256 values unchanged for both outputs.
- No modifications under `data/raw/`, `data/processed/`, or `data/annotation/`.

### Files created/modified

- `configs/t010a_split.toml`
- `scripts/t010a_make_split.py`
- `data/splits/absa_splits.jsonl`
- `data/splits/split_stats.json`
- `docs/research/08_split.md`
- `TASK.md`, `README.md`, `PROGRESS.md`, `docs/final_report.md`

### Artifact hashes

- Manifest: `6178fddeadcfd03244ca430fb69daa172ae438f82eed2af3a4e3b00806c03e5b`
- Stats: `7c23d5fbb1596e4c85d390d638b7eaaa2707c98e69d6785f3a9bd787e163d7cc`
- Config: `ceb5e0752c45a9d43669eb0161ecaea3105a4212b18db03fdc308ce1d654b6aa`

### Known limitations

- Labels remain `assistant_draft`/`pending_review` (AI-assisted; exact model
  not logged), with no native-speaker verification.
- Split is random/stratified, not temporal or application-stratified; many
  rare applications are absent from test and rare aspect classes have only
  1–3 test rows.
- Exact-text leakage guards do not detect paraphrased near-duplicates.
- TASK 009 tokenizer extension was selected from all 3,087 Play target rows
  before the split; kept unchanged as a documented mild transductive caveat.

### Next recommended task

- After user review/approval and commit of TASK 010A, proceed to **TASK 010**:
  resize AfriBERTa embeddings to 70,298 and run MLM adaptation using
  train/validation (never test); install `torch` only with approval.

---

## TASK 010 — AfriBERTa Embedding Resize for Extended Tokenizer (2026-12-22)

**Status:** Completed — committed

### What was done

- Installed CPU PyTorch and pinned `torch==2.16.0+cpu` in `requirements.txt` /
  `requirements.lock`; `requirements.txt` uses the PyTorch CPU index.
- Loaded `castorini/afriberta_large` at revision
  `231d92411ab8a99add67eda412ee948c74a4b179` (MIT); resolved as
  `XLMRobertaForMaskedLM` (`XLMRobertaConfig`, XLM-R, 10 layers, hidden size
  768, `tie_word_embeddings=True`).
- Loaded the TASK 009 extended tokenizer (70,298 tokens; 292 new IDs,
  8 reused base IDs) and resized input/output embeddings from `70,006 × 768`
  to `70,298 × 768`, plus LM-head bias to 70,298.
- Preserved all old embedding rows and old output bias exactly; initialized the
  292 new input rows with the mean of existing input rows and zeroed new
  LM-head bias entries.
- Verified `<unk>` IDs 3/4 behavior, all 300 added entry IDs, contiguous new
  IDs, tie configuration, finite CPU smoke logits `[3, 11, 70,298]`, and
  save/reload equivalence.
- Saved local checkpoint at `models/afriberta_extended_resized/` (gitignored):
  `config.json`, `model.safetensors`, tokenizer files, and
  `resize_report.json`; total checkpoint files 508,762,398 bytes.
- No raw, processed, annotation, split, or tokenizer files were modified.

### Validation and test results

- `py_compile` passed for `scripts/t010_resize_embeddings.py`.
- `resize` passed all 22 required checks; `validate` passed all 17 checks.
- Reload max absolute logit difference: **0.0**; weights matched exactly.
- Embedding shape before/after: `[70006, 768]` → `[70298, 768]`.
- New-row mean `-0.017119916`, std `0.014567678`, mean-row norm
  `0.622957766`; all finite and identical to the mean vector.
- Checkpoint `model.safetensors` SHA-256:
  `b896f50143c746e2c6bab3e35f26989ec9a09c1a958f26ecddc1f5d877d011c1`.
- Resize report SHA-256:
  `50d941e811df0b631c0b43f2cad4028f7b8dbaf761c122d40eb8cc2bcfdc006f`.

### Files created/modified

- `configs/t010_embedding_resize.toml`
- `scripts/t010_resize_embeddings.py`
- `models/afriberta_extended_resized/` (local, gitignored checkpoint)
- `docs/research/09_embedding_resize.md`
- `requirements.txt`, `requirements.lock`, `.gitignore`
- `README.md`, `PROGRESS.md`, `TASK.md`, `docs/final_report.md`

### Known limitations

- New embedding rows are deterministic mean-initialized values, not learned
  representations; new output bias entries are zero.
- No MLM adaptation, classification heads, evaluation, test-split access, or
  Gradio application was implemented in this task.
- The TASK 009 tokenizer extension was selected before the split; the mild
  transductive caveat remains for later evaluation.
- No GPU or visual rendering check was performed; validation used CPU smoke
  tests and structural/file checks.

### Next recommended task

- **TASK 011 — MLM adaptation (optional)** using the saved resized
  checkpoint, train + external text for training, validation for checkpoint
  selection, and never the frozen test split; log losses for comparison. Or
  proceed directly to ABSA head setup after review.

---

## TASK 011 — Full-Pool One-Epoch AfriBERTa MLM Adaptation (Step 7)

**Status:** Completed — committed `44c2924`
**Date:** 2026-12-23

### What was done

- Implemented `configs/t011_mlm_adaptation.toml` and
  `scripts/t011_mlm_adapt.py` (`run` and `validate` commands) for a CPU MLM
  adaptation experiment starting from `models/afriberta_extended_resized/`
  (vocab 70,298).
- Built the training pool from all **2,161 Play `train`** reviews plus a
  deterministic seed-42 external sample of **4,000 texts** (2,000 `am`,
  2,000 `om`) from the clean external corpus; selection excluded 26 exact
  Play-text overlaps and passed all train/validation/test leakage guards.
- Used exactly the **463 Play `validation`** reviews for baseline, periodic
  evaluation, and checkpoint selection; frozen test rows loaded for training
  or validation = **0**.
- Built and saved fixed validation masks for seeds **42, 43, 44** (combined
  SHA-256 `e999a5d60c8a6d3cf4f3c5be2f4fe259d46467fbb7095f95005b5b9dbf9c1927`);
  verified identical masks before and after adaptation.
- Trained with Hugging Face `Trainer` and
  `DataCollatorForLanguageModeling` (`mlm_probability=0.15`): **771 optimizer
  steps** covering the full **6,161-text pool once** (1.0 epoch, 100%; batch
  4, gradient accumulation 2, 8 examples/step with a partial final batch),
  max length 128, peak LR `5e-5`, 77 warmup steps, seed 42, CPU `float32`;
  validation/save cadence every **257 steps** (3 checkpoints retained);
  training runtime **2,978.18 s (49 min 38 s)**.
- Ran and archived a 50-step, 400-example development pilot first under
  `models/afriberta_mlm_adapted_pilot50/` and `runs/t011_mlm_pilot50/`
  (local, gitignored); the full-epoch run supersedes it.
- Added TensorBoard logging and inspected events: 771 `train/loss` and 3
  `eval/loss` scalar events (steps 257, 514, 771) under
  `runs/t011_mlm/tensorboard/`.
- Added `tensorboard==2.22.0` and `accelerate==1.16.0` to
  `requirements.txt`/`requirements.lock` and ignored `runs/` in `.gitignore`.
- Recorded Transformers 5.27.1 compatibility handling, including the
  `num_items_in_batch`/gradient-accumulation workaround in
  `FixedMaskTrainer.training_step` so logged training loss and gradient
  accumulation scale correctly.

### Results

- Baseline validation mean loss **5.321945**, mean perplexity **204.781895**.
- Post-adaptation validation mean loss **4.496408**, mean perplexity
  **89.694360**; delta loss **-0.825538** (**-15.512%**).
- Improved on all three fixed-mask seeds:
  - seed 42: `5.407022 → 4.558700` (perplexity `222.97 → 95.46`)
  - seed 43: `5.200497 → 4.403842` (perplexity `181.36 → 81.76`)
  - seed 44: `5.358317 → 4.526681` (perplexity `212.37 → 92.45`)
- Validation eval history: baseline `5.321945`; step 257 `4.741997`;
  step 514 `4.572184`; step 771 `4.496408`.
- Best validation checkpoint at **step 771**; selected model saved at
  `models/afriberta_mlm_adapted/` (local, gitignored; checkpoint files total
  508,762,434 bytes; `model.safetensors` SHA-256
  `91bb995f17b6ff79c35a883ce6ff8eba678b9445069185fc274b2127858ff771`;
  report SHA-256
  `710b1d00f2c234774c2ad5551b7ba1a12c7ce3b1e7b4c76a99280a7771a146df`).
- Reload smoke test passed: finite logits shape `[3, 11, 70,298]`;
  `max_abs_diff = 0.0`; no protected inputs changed.

### Files created/modified

- `configs/t011_mlm_adaptation.toml`
- `scripts/t011_mlm_adapt.py`
- `docs/research/10_mlm_adaptation.md`
- `models/afriberta_mlm_adapted/` (local, gitignored)
- `runs/t011_mlm/` (local, gitignored)
- `requirements.txt`, `requirements.lock`, `.gitignore`
- `TASK.md`, `README.md`, `PROGRESS.md`, `docs/final_report.md`

### Validation and test results

- `python3 -m py_compile scripts/t011_mlm_adapt.py` passed.
- `.venv/bin/python scripts/t011_mlm_adapt.py validate --config configs/t011_mlm_adaptation.toml`
  passed **81/81 checks** with no failures, including full-pool coverage checks.
- Smoke test, TensorBoard event inspection, mask digest reuse, checkpoint file
  hash checks, and protected-input unchanged checks passed.
- Frozen test split was not used for training, validation, or selection.

### Known limitations

- Training is one full epoch over the 6,161-text pool (not multi-epoch or
  hyperparameter tuning); the final optimizer step contains a partial batch.
- Validation is limited to 463 Play reviews and three masking seeds.
- External auxiliary text is social/benchmark data, not domain ABSA reviews;
  domain mismatch is possible.
- Validation loss improvement is MLM-only and does not establish ABSA
  aspect/sentiment performance.
- Sequences are truncated to 128 tokens (27 training and 4 validation texts).
- Masked-token counts per batch are small, so step-level loss is noisy.
- TASK 009 tokenizer transductive caveat remains.
- No ABSA heads, test evaluation, confusion matrix, or Gradio work was done in
  TASK 011 (completed later in TASK 012 and TASK 015).

### Next recommended task

- **TASK 012 (proposed):** custom ABSA aspect and per-aspect sentiment heads on
  top of the adapted checkpoint, trained on Play `train` and selected on Play
  `validation`, with the frozen `test` split reserved for final evaluation and
  native-speaker review of draft labels before evaluation.

---

## TASK 012 — Custom ABSA Aspect and Per-Aspect Sentiment Heads (Step 8)

**Status:** Completed — committed `507a44d`
**Date:** 2026-12-25
**Stage:** Phase 1 → Stage 4–5 (custom ABSA modeling and validation evaluation)
**Depends on:** TASK 011 adapted checkpoint; TASK 010A frozen split; TASK 008 draft labels

### What was done

- Created `configs/t012_absa_heads.toml` and
  `scripts/t012_absa_heads.py` (`run`/`validate`) with deterministic seeding,
  data/leakage guards, and custom `AbsaModel`:
  - local TASK 011 `XLMRobertaModel` encoder (vocab **70,298**, hidden 768,
    10 layers);
  - attention-mask mean pooling + dropout 0.1;
  - custom aspect head `Linear(768 → 10)` sigmoid with train-only capped
    `pos_weight` (cap 20);
  - custom sentiment head `Linear(768 → 30)` reshaped `[10, 3]` with cross-entropy
    masked to gold-present aspects and train-only capped class weights (cap 3);
  - total parameters **125,295,400** (encoder 125,264,640 + heads 30,760).
- Used only the Play `train` split (2,161 reviews; 1,202 aspect rows) for
  training and Play `validation` (463 reviews; 260 aspect rows) for selection,
  threshold tuning, and reporting. Frozen `test` rows loaded/used = **0**;
  train/validation ID and exact-text overlaps = 0.
- Full fine-tuned on CPU for a bounded run: max 5 epochs, batch 4, grad
  accumulation 2, max length 128, eval batch 16, encoder LR `2e-5`, head LR
  `1e-3`, weight decay 0.01, warmup 0.1, seed 42, early-stopping patience 2.
  Selected by validation mean(aspect macro F1, gold-conditioned sentiment macro
  F1) at threshold 0.5.
- Saved the selected local checkpoint, label map, thresholds, tokenizer, and
  machine-readable report; added smoke/reload checks and TensorBoard logging.
- Did not modify protected data/model/tokenizer inputs and added no new
  dependencies.

### Results

- Actual run: **4 epochs** completed, early stopped after patience 2; best
  **epoch 2 / global step 542**; training **2,462.38 s (41 min 2 s)** / total
  **2,494.86 s (41 min 35 s)**.
- Epoch validation trajectory (aspect macro F1 / gold-sentiment macro F1 /
  selection): epoch 1 `0.2029 / 0.6448 / 0.4238`; epoch 2
  `0.3331 / 0.7395 / 0.5363` (selected); epoch 3
  `0.3112 / 0.7453 / 0.5283`; epoch 4 `0.3307 / 0.7400 / 0.5353`.
- Best-epoch validation metrics (**draft labels only**):
  - Default threshold 0.5: aspect micro P/R/F1 `0.3085 / 0.6846 / 0.4253`,
    macro F1 `0.3331`; gold-aspect-conditioned sentiment accuracy/micro F1
    `0.8346`, macro F1 `0.7395`; end-to-end pair micro F1 `0.3680`, macro F1
    `0.2020`; exact pair-set match `0.4924`.
  - Tuned thresholds (optimistic; tuned on the same validation set): aspect
    micro F1 `0.4812`, macro F1 `0.4014`; end-to-end pair micro F1 `0.4266`,
    macro F1 `0.2292`; exact pair-set match `0.5875`.
- Gold-aspect sentiment confusion matrix (rows gold, columns predicted;
  positive/negative/neutral): `[[84, 13, 1], [9, 123, 7], [2, 11, 10]]`.
  Per-class F1: positive 0.8705, negative 0.8601, neutral 0.4878.
- Baselines: all-no-aspect F1 = 0; majority sentiment (negative, oracle gold
  aspects) pair micro F1 0.5346 / macro F1 0.2275. Aspect detection is the main
  end-to-end bottleneck despite stronger gold-conditioned sentiment.
- Per-language validation (default threshold): `am` aspect macro F1 0.3447 /
  gold-sentiment macro 0.7610 / end-to-end macro 0.2265; `mixed` 0.4505 /
  0.6797 / 0.2462; `om` 0.3537 / 0.5648 / 0.2850. Oromo/mixed support is small
  (30 and 49 aspect rows).
- Chosen checkpoint: `models/t012_absa_heads/`:
  `model.safetensors` SHA-256
  `a3448dcd60700a47a76cb7808b521a02fa7603f003e08edef06ee2cc49ee058e`;
  `absa_report.json` SHA-256
  `702288398db3c0a2bd1bff0559e06f8cd42025e1ecabf6662a6dcdedff6fbc56`.

### Files created/modified

- `configs/t012_absa_heads.toml`
- `scripts/t012_absa_heads.py`
- `models/t012_absa_heads/` (local, gitignored checkpoint/artifacts)
- `runs/t012_absa/` (local, gitignored logs/TensorBoard/predictions/errors)
- `docs/research/11_absa_heads.md`
- `TASK.md`, `PROGRESS.md`, `README.md`, `docs/final_report.md`

### Validation and test results

- `py_compile` passed for `scripts/t012_absa_heads.py`.
- `validate --config configs/t012_absa_heads.toml` passed **174/174 checks**
  (exit 0), including data/leakage guards, metrics/confusion consistency,
  thresholds, TensorBoard tags, artifact hashes, smoke/reload checks, and
  unchanged protected inputs.
- Smoke/reload: finite aspect `[3, 10]` and sentiment `[3, 10, 3]` outputs,
  `max_abs_diff = 0.0`.
- Frozen test split untouched; no test rows loaded/used.

### Known limitations

- All labels are draft (`assistant_draft` / `pending_review`), not
  native-speaker gold; validation-only single split/seed.
- Tuned thresholds are optimistic because they used the same validation set.
- Sparse/zero-support cells: validation `product_quality` has 1 row,
  `delivery_experience` 3 rows; several aspect–sentiment cells have zero
  support; neutral F1 is weak (0.4878).
- Aspect head default threshold has low precision; tuning trades recall for
  precision and lowers end-to-end recall.
- Full fine-tuning only (no frozen-encoder baseline); 12 train and 4 validation
  reviews truncated at 128 tokens; CPU-only runtime.
- Final test evaluation, native-speaker label review, and Gradio/Streamlit
  deployment remain outside TASK 012.

### Next recommended task

- After user review and approval: native-speaker review/cleanup of draft labels
  and a separate frozen-test evaluation task, then the interactive Gradio demo.
  Do not start these without approval.

---

## TASK 013 — Solo Stratified Test Label Audit (60 Reviews)

**Status:** Completed — committed `0d65922`
**Date:** 2026-12-26
**Stage:** Phase 1 → lightweight annotation quality assurance before final evaluation
**Depends on:** TASK 008 draft labels (`absa_v1`); TASK 010A split (`split_v1`); TASK 012 validation prototype

### What was done

- Replaced the infeasible 926-review native-speaker/`gold_v1` plan with a
  single-student audit (`student_01`) of a deterministic 60-review test sample.
- Built stdlib tooling in `scripts/t013_test_audit.py`
  (`prepare`/`validate-response`/`build`/`check`) and an offline HTML worksheet
  showing draft labels/text only (no predictions, metrics, thresholds, or split
  membership).
- Sample (seed `20261225`, SHA-256 `87160c064a68766aefb20be087e1e0149d23821deb5f89c1104a2fc3788cf1e5`):
  42 mandatory hard cases (23 low-confidence + 20 rare-aspect, overlap 1) plus
  18 core no-aspect reviews (10 `am`, 5 `om`, 3 `mixed`); totals 45 `am` /
  8 `om` / 7 `mixed`, 42 with aspects / 18 no-aspect, 56 draft aspect rows.
- Validated the student's exported response and moved it unchanged to
  `data/annotation/audit/responses/test_audit_student_01.json`; built a separate
  `student_*` subset while preserving original `assistant_draft` /
  `pending_review` labels byte-identically.
- Reported the audit honestly as one student reviewer, no second review or
  adjudication, not native-speaker gold, and not a prevalence estimate for the
  463 test reviews.

### Results

- Decisions: **29 approved / 25 corrected / 6 unsure**; **54 verified for
  metrics** (`unsure` excluded).
- By language: `am` 45 sample (23/17/5; 40 verified; aspect rows 45 → 57;
  17 changed rows); `om` 8 (2/6/0; 8 verified; 4 → 9; 6 changed); `mixed` 7
  (4/2/1; 6 verified; 7 → 9; 2 changed).
- By group: overlap 1 (0/1/0); low-confidence only 22 (12/8/2); rare-aspect
  only 19 (16/3/0); core no-aspect 18 (1/13/4).
- Aspect presence: draft 42 with / 18 without → final 55 with / 5 without
  (verified 53 with / 1 without). Aspect rows: 56 draft → 75 final (73
  verified). Final sentiment rows: 31 negative / 9 neutral / 35 positive.
- Change categories (row-level, may co-occur): `no_change` 35,
  `aspect_added` 19, `aspect_remapped` 2, `confidence_changed` 7,
  `evidence_changed` 2, `sentiment_changed` 2; 1 reviewer note.
  New aspect identities: `product_quality` 13, `ui` 3,
  `payment_experience` 2, `other` 2, `reliability` 1; removed:
  `app_performance` 1, `other` 1.
- **Qualitative caveat:** `product_quality` rose 2 → 15, with 9 additions on
  core no-aspect rows; several additions attach it to generic app/service
  reviews despite the guideline definition (quality/authenticity/condition of
  a purchased product). Decisions were preserved as recorded and not altered;
  this flags taxonomy/guideline ambiguity for later review.
- Response SHA-256 `40f2e51418614276716096d199b653b8d14eb7939bcc6bdc939a00c112161036`;
  exported `2026-12-26T09:44:36.424Z`; reviewed-subset SHA-256
  `b134b06e5166e0ef252b5c35979e88ac8b3f808c313faf0875f5381f01981c2b`.

### Files created/modified

- `configs/t013_test_audit.toml`
- `scripts/t013_test_audit.py`, `scripts/t013_test_audit_template.html`
- `docs/annotation/test_audit_protocol.md`
- `docs/research/12_test_audit.md`
- `data/annotation/audit/` sample/sample manifest/worksheet/response/reviewed
  subset/changelog/stats/manifest
- `TASK.md`, `README.md`, `PROGRESS.md`, `docs/final_report.md`

### Validation and test results

- `py_compile` passed; generated worksheet JS passed `node --check`.
- Synthetic response test exercised valid approved/corrected/unsure rows and
  rejected missing rows, invalid evidence, and corrected-equals-draft.
- Real response passed `validate-response` (60/60) and `build`; `check` reports
  `status: "student_review_built"`, `sample_size: 60`,
  `protected_inputs: "ok"`, no errors.
- Deterministic sample/worksheet/subset/changelog/stats regeneration matches
  existing files.

### Known limitations

- Single student reviewer (`student_01`, self-reported languages); no second
  review, adjudication, agreement measure, or native-speaker gold claim.
- Hard-case-enriched sample; not a prevalence estimate. Six `unsure` rows are
  excluded from verified metrics.
- `product_quality` addition pattern suggests guideline/taxonomy ambiguity and
  should be reviewed before treating those labels as authoritative.
- 403 test reviews remain un-audited `assistant_draft` / `pending_review`
  labels; full-test evaluation must disclose this.

### Next recommended task

- Propose **TASK 014 — Evaluation of TASK 012 Prototype on Student-Audited Test
  Subset & Error Analysis**, plus full 463-test draft-label metrics with the
  draft-label caveat, followed by the Gradio demo task. Requires separate user
  approval; do not start without it.

---

## TASK 015 — Frozen-Test Evaluation, Error Analysis, and Gradio Demo

**Status:** Completed — committed `57eb5aa`
**Date:** 2026-12-26
**Stage:** Phase 1 → Step 9 final evaluation and Step 10 local demo
**Depends on:** TASK 010A split (`split_v1`); TASK 012 checkpoint/report; TASK 013 student audit

### What was done

- Note: TASK 014 (AI second-pass label review/retraining) was abandoned because
  the token budget was exhausted during calibration; no TASK 014 labels or
  checkpoint exist. TASK 015 evaluated only the existing TASK 012 checkpoint
  with unchanged labels, thresholds, split, and preprocessing.
- Implemented `scripts/t015_final_eval.py` and
  `configs/t015_final_eval_demo.toml` with commands `validate`, `run
  --overwrite`, and `check`. The tool validates protected input/checkpoint
  hashes, runs deterministic CPU inference on the frozen 463-row test split,
  evaluates full draft labels and the 54 verified student-audited rows
  separately, applies fixed default (`0.5`) and validation-tuned thresholds,
  computes per-aspect/per-language metrics, confusion matrices, baselines, and
  bounded error examples, and writes a manifest.
- Implemented `scripts/t015_gradio_app.py` with `serve` and `smoke` commands. It
  loads the local TASK 012 checkpoint and supports raw/normalized text, selected
  complex-word and full-input token pieces/IDs, default and tuned predictions,
  aspect/sentiment probabilities, truncation and error notices, and empty-input
  handling. Installed `gradio==6.34.0` in `.venv` and recorded it in
  `requirements.txt`/`requirements.lock`; dependency resolution forced
  `tomlkit` 0.15.3 → 0.14.0 (Gradio requires `<0.15.0`).
- Added `docs/research/13_final_evaluation.md` and
  `docs/research/14_gradio_demo.md` and updated `README.md`,
  `docs/final_report.md`, and `TASK.md`.
- Follow-up (2026-12-27, user-requested presentation refinement): replaced the
  repeated draft/audit/ground-truth/evidence disclaimers in the visible Gradio
  interface with one concise research-prototype notice pointing to the project
  report; removed the redundant per-result notice and evidence-span caveat from
  rendered results; kept all factual evaluation/label limitations in the
  reports and markdown documentation. `docs/presentation/` was not modified.
  Reran validation/evaluation and smoke checks; metrics are unchanged.
- Follow-up (2026-12-27, demo title): renamed the Gradio title from
  `Ethiopian ABSA — TASK 015 Demo` to
  `Ethiopian ABSA — Aspect-Based Sentiment Analysis Demo`; regenerated
  evaluation/smoke artifacts and updated hashes. Metrics and prediction output
  digest are unchanged.

### Results

- Full 463-review draft-labeled view (261 aspect rows; 330 `am`, 78 `om`, 55
  `mixed`):
  - Default 0.5: aspect micro/macro F1 `0.4064/0.2898`, gold-conditioned
    sentiment accuracy/macro F1 `0.8276/0.7432`, end-to-end pair micro/macro F1
    `0.3405/0.2035`.
  - Validation-tuned: aspect micro/macro F1 `0.4165/0.2726`, pair micro/macro
    F1 `0.3603/0.1772`; gold-conditioned sentiment unchanged.
  - Default aspect micro P/R `0.2887/0.6858`; tuned `0.3663/0.4828`. Mean
    predicted aspects/review fell from `1.3391` to `0.7430`. Exact
    aspect-presence match was 230/463 default and 259/463 tuned.
- Student-audited 54 verified rows (73 aspect rows; `am` 40, `om` 8, `mixed` 6;
  6 `unsure` rows excluded):
  - Default 0.5: aspect micro/macro F1 `0.3111/0.2740`, gold-conditioned
    sentiment accuracy/macro F1 `0.7260/0.6547`, pair micro/macro F1
    `0.2333/0.1870`.
  - Validation-tuned: aspect micro/macro F1 `0.2963/0.2268`, pair micro/macro
    F1 `0.2667/0.1802`; gold-conditioned sentiment unchanged.
- Gold-aspect sentiment confusion matrices (`positive, negative, neutral`):
  - Full draft: `[[78,16,1],[6,126,10],[2,10,12]]`; F1 positive `0.8619`,
    negative `0.8571`, neutral `0.5106`.
  - Audited: `[[25,5,4],[4,24,3],[1,3,4]]`; F1 positive `0.7813`, negative
    `0.7619`, neutral `0.4211`.
- Error records (not unique reviews):
  - Full default: 82 aspect FN / 441 aspect FP / 29 sentiment errors (552
    total); tuned: 135/218/17 (370 total).
  - Audited default: 45/79/7 (131 total); tuned: 53/42/2 (97 total).
  - Error artifacts cap displayed examples at 8 per category; full counts are
    retained.
- Oracle-aspect majority-sentiment (negative) baseline pair micro/macro F1 is
  `0.5441/0.2820` (full draft) and `0.4247/0.2816` (audited); all-no-aspect
  baseline is 0. The model is below the oracle-aspect sentiment baseline on pair
  micro F1 because aspect detection errors dominate.
- Rare/ambiguous aspects: `product_quality` has 2 draft / 15 audited support and
  is never predicted (F1 0); `delivery_experience` has 3 support in both views
  and is not learned. Per-description hypotheses and errors include threshold
  suppression of `payment_experience`/`reliability`, polarity inversion on
  mixed praise/complaint reviews, and aspect spillover in code-switched text.
- Smoke test passed all checks with Gradio 6.34.0 (`gradio_client` local API
  roundtrip, fixed Amharic/Oromo/mixed examples, raw/normalized output,
  tokenizer tokens/IDs, truncation, empty input, exception handling, and
  deterministic repeated output). Long-input check: 2,559 chars / 722
  untruncated tokens → 128 model tokens, truncated. Fixed-example observations
  including the model not matching the project illustration are recorded in
  `docs/research/14_gradio_demo.md`.

### Files created/modified

- `configs/t015_final_eval_demo.toml`
- `scripts/t015_final_eval.py`, `scripts/t015_gradio_app.py`
- `requirements.txt`, `requirements.lock`
- `docs/research/13_final_evaluation.md`, `docs/research/14_gradio_demo.md`
- `TASK.md`, `PROGRESS.md`, `README.md`, `docs/final_report.md`
- Local/gitignored outputs: `runs/t015_final_eval/` (full/audited
  predictions/errors/metrics, `final_evaluation_report.json`, `manifest.json`,
  `gradio_smoke.json`)

### Validation and test results

- `scripts/t015_final_eval.py validate`, `run --overwrite`, and `check` all
  passed; `check` verified 9 outputs with no failures and protected inputs
  unchanged. Detailed-metric/report/error consistency checks were added and
  passed.
- Two full runs produced byte-identical outputs for all eight deterministic
  artifacts (predictions, error JSONL, detailed metrics JSON). Report/manifest
  differ only by timestamps/runtime.
- `py_compile` passed for `scripts/t015_final_eval.py` and
  `scripts/t015_gradio_app.py`.
- `gradio_smoke.json` status `passed`, all checks true; Gradio 6.34.0,
  deterministic digest
  `4c58b895497876f2806d95fd575ed67b1d26f579fcbf84fd4c2c3b90f4f9f550`.
- Key hashes: config
  `fa7e77e41cab4834884e848a93cf65b7e5b3da763e76428ce2e2f5230d66b94f`;
  evaluation report
  `0bc2f07346f67dc384dbd8e0399762740717adec368619fe84c3449ac958ee63`;
  manifest `95e594c98e85b8e16cbf0dbf980a2cd8cac10badc6b4dae78ccdb203a3a6afdb`;
  smoke
  `2cf1403d77f0851bf4b934e59c85919bc489d292d1e028b78bd9ff07807e000c`.

### Known limitations

- Full-test metrics are against AI-drafted labels; 403 test labels remain
  un-audited. The 54 verified rows are one-student, hard-case-enriched, and not
  native-speaker gold; 6 unsure rows are excluded.
- `product_quality` label ambiguity remains (TASK 013 added many generic-review
  labels), and sparse aspect support makes several per-aspect metrics unstable.
- Tuned thresholds inherit validation-selection optimism and were not tuned on
  test; tuned results lower macro aspect F1 on both test views.
- Model predicts aspects/sentiments only, with no evidence spans; neutral
  sentiment is weak; CPU/128-token truncation applies; no retraining occurred.
- Demo is local-only; no online deployment/screenshots; Gradio added a web
  dependency stack and forced the recorded `tomlkit` downgrade.

### Next recommended task

- Require explicit user approval before any next task or commit. Recommended
  next step: native-speaker/taxonomy label review and gold-set construction
  (starting with `product_quality`/rare aspects), then model/calibration
  improvements selected strictly on validation before any new held-out claim.

---

## Follow-up — Final Documentation and Presentation Refresh (2026-12-27)

**Status:** Completed — pending user review and commit

### What changed

- Updated `README.md`, `TASK.md`, `AGENTS.md`, and `docs/final_report.md` to
  reflect completed/committed tasks and the final end-to-end prototype.
- Replaced stale review/commit status headers in stage reports with committed
  hashes (`docs/research/01_data_sources.md`, `08_split.md`,
  `10_mlm_adaptation.md`, `11_absa_heads.md`, `12_test_audit.md`).
- Rewrote `docs/presentation/ABSA_Presentation.md` into 16 slide-by-slide
  speaker-note sections covering the completed pipeline, results, demo, error
  analysis, and next steps.
- Regenerated `docs/presentation/ABSA_Project_Overview.docx` as a
  polished standalone project overview with updated metrics and completed status.
- TASK 015 core commit remains `57eb5aa`; this documentation refresh is
  uncommitted pending user review.

### Validation

- Verified updated DOCX opens with Python `python-docx` and preserves valid ZIP
  structure and OOXML child ordering.
- Checked presentation metrics and status statements against
  `runs/t015_final_eval/final_evaluation_report.json` and tracked reports.
- Confirmed presentation materials no longer contain stale review, commit, or
  planning status labels.

---

## Follow-up — Model Cards for Checkpoints (2026-12-27)

**Status:** Completed — pending user review and commit

### What changed

- Added `models/README.md` collection model card (Hugging Face metadata,
  lineage, final label schema/order, headline validation/test metrics,
  caveats, intended/out-of-scope use, download layout, licensing).
- Added per-checkpoint model cards:
  - `models/afriberta_extended_resized/README.md`
  - `models/afriberta_mlm_adapted/README.md`
  - `models/afriberta_mlm_adapted_pilot50/README.md`
  - `models/t012_absa_heads/README.md`
- Each checkpoint card documents role/lineage, training/evaluation summary,
  exact file sizes/SHA-256 checksums, loading snippets, limitations, and
  reproduction references. The archived pilot card explicitly marks the
  checkpoint as superseded and notes its report's stale output-directory
  metadata.
- Updated `.gitignore` to keep checkpoint weights, configs, tokenizers, and
  reports ignored while tracking `models/README.md` and each model folder's
  `README.md`.
- Updated `README.md` and `docs/final_report.md` documentation/layout
  references for model cards.

### Validation

- Verified 22 file-size/SHA-256 rows in the four checkpoint cards against actual
  files (`5 + 5 + 5 + 7`) and checked all card YAML front matter with PyYAML.
- Verified all relative links resolve and no trailing whitespace exists in the
  five card files; `git diff --check` passed.
- Verified `.gitignore` behavior: five `models/**/README.md` files are
  unignored/trackable, while weight/config/tokenizer/report files remain
  ignored.
- Executed the T012 loading/inference snippet with `.venv/bin/python`:
  strict state-dict load succeeded, finite outputs had shapes `(1, 10)` and
  `(1, 10, 3)` for aspect and sentiment logits, and default-threshold decoding
  produced a valid prediction on the sample review.
- No checkpoint weights, reports, or data were modified. No commit, push, or
  Hugging Face upload was performed.

---

## Follow-up — Hugging Face Publication and Model-Card Cleanup (2026-12-28)

**Status:** Completed — published to Hugging Face and synced to both GitHub repositories

### What changed

- Published the 27-file `models/` collection (~1.89 GiB) to the public Hugging
  Face model repository `ibradise/ethiopian-absa-models`, preserving all four
  checkpoint folders.
- Updated the root model card's download examples from the `<hf-user>`
  placeholder to `ibradise`, and removed group-number attribution and
  final-course wording from the model cards.
- Synced identical model-card wording across both GitHub repositories and
  refreshed the Hugging Face cards in commit `c2ba6b3`.

### Validation

- Verified all 27 local `models/` files exist remotely with matching sizes;
  Hugging Face's `.gitattributes` is the only extra remote file.
- Checked the remote root and subfolder model cards for the removed group
  references and confirmed none remain.
- Verified both GitHub repositories have identical model-card files and clean
  working trees after pushing.




