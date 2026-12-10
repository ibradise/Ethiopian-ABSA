# TASK.md — Current Task

> **Rule:** This file contains ONLY the current task. Do not work on anything else, and do not start the next task without user approval.

---

## TASK 006 — Play Store Domain Expansion (more Ethiopian apps)

**Status:** Completed — awaiting review (implemented 2026-12-09)
**Stage:** Phase 1 → Stage 1 (Data Collection, domain expansion)
**Priority:** High
**Depends on:** TASK 003 (raw schema + collector), TASK 004 (Stage 2 pipeline)
**Renumbers:** Stage 3 tokenizer moves to TASK 007.

### Objective

Enlarge the **in-domain** Amharic/Afaan Oromoo review pool by scraping more
Ethiopian banking, payment/fintech, and e-commerce/delivery apps from Google
Play. The current domain data is small: 5 apps → 33,272 raw → 21,185 processed →
**1,993 in-target** (am 1,485 / om 286 / mixed 222).

Then re-run Stage 2 **once over all raw together** (old + new) so dedupe, LID,
and stats stay consistent. No per-app cleaning.

External datasets remain auxiliary (tokenizer/MLM only); this task adds only
**domain-specific Play data**.

### Pre-approved decisions (2026-12-09)

1. **Scope:** ~30 apps across three groups (banks, payments/fintech,
   e-commerce/delivery). Low-yield apps are collected last/optional.
2. **Same pipeline:** reuse `scripts/collect_play_reviews.py`, `raw_v1` schema,
   `Sort.NEWEST`, storefront variants `et:am` + `et:en`, throttle as-is.
3. **No new dependencies.**
4. **Raw is appended to `data/raw/play/`** as new per-app files; existing raw
   files are never modified. `manifest.json` and `SHA256SUMS` are updated.
5. **Raw expansion is committed** (same policy as TASK 003). Revisit tracking if
   total raw exceeds ~150 MB.
6. **Clean together, not per app:** one Stage 2 run over the combined raw
   directory regenerates `reviews.jsonl`, `dropped.jsonl`, `stats.json`, and the
   LID audit.
7. **No ABSA annotation in this task.** Annotation stays a separate task on the
   expanded Play pool.
8. **Exclude non-Play sources** (Telegram, YouTube, Facebook, App Store) — out of
   scope until this expansion is evaluated.
9. **CBE Superapp** (`com.cbe.superapp`) returned 0 reviews via the API; skip
   unless a manual check finds a different package/reviews.

### Probe results (read-only, 120 newest reviews/app, heuristic LID)

In-target share (am + om + mixed) is **~3–15%, usually 6–8%**; Oromo is rare.

| App (probe name) | Package ID | Group | n | in-target % | Note |
|---|---|---|---:|---:|---|
| boa_apollo | `com.boa.apollo` | bank | 120 | 7.5 | |
| boa_mobile | `com.boa.boaMobileBanking` | bank | 120 | 8.3 | |
| oromia | `com.oromiabank.mobilebanking` | bank | 120 | 6.7 | 6 om |
| coopapp | `com.coopbankoromiasc.OLB` | bank | 120 | 5.0 | Oromo bank |
| dashen | `com.dashen.dashensuperapp` | bank | 120 | 9.2 | |
| dashen_light | `com.cr2.amolelight` | bank | 120 | 5.0 | |
| awashbirr | `com.sc.awashpay` | bank | 120 | 6.7 | |
| awash_online | `pegasus.project.awash.mobile.android.bundle.mobilebank` | bank | 120 | 6.7 | |
| hibret | `com.hibir.app` | bank | 120 | 3.3 | |
| nibtera | `com.nib.NibMobileBanking` | bank | 120 | 3.3 | |
| siinqee | `com.act.siinqee` | bank | 120 | 4.2 | 5 om |
| wegagen | `com.qena.efoyta` | bank | 120 | 7.5 | |
| amhara | `com.amharabank.lewedaje` | bank | 81 | 2.5 | |
| tsedey | `com.craftsilicon.tsedeybnk` | bank | 40 | 12.5 | small n |
| anbesa | `com.anbesabank.anbesa_plus` | bank | 33 | 9.1 | small n |
| abay | `com.ofss.abay` | bank | 35 | 2.9 | small n |
| berhan | `com.berhan.berhanfinancing` | bank | 3 | 0.0 | optional |
| zamzam | `com.halal.gebeya.halal` | bank | 33 | 3.0 | small n |
| hijra | `com.hijb.halalpay` | bank | 88 | 10.2 | 5 om |
| enat | `com.qena.malefiya` | bank | 32 | 3.1 | small n |
| telebirr_partner | `cn.tydic.ethiopartner` | payment | 120 | 10.0 | |
| telebirr_remit | `com.ethiotelecom.telebirr.remit` | payment | 120 | 7.5 | |
| mpesa | `et.safaricom.mpesa.lifestyle` | payment | 120 | 6.7 | 3 om |
| ebirr | `com.safarifone.ebirr` | payment | 120 | 4.2 | |
| ethiodirect | `com.combanketh.ethiodirect` | payment | 120 | 6.7 | |
| cbe_superapp | `com.cbe.superapp` | payment | 0 | — | skip (API returns 0) |
| jiji | `et.jiji.app` | e-commerce | 120 | 4.2 | |
| gari | `com.tietechnologies.egariethiopshopping` | e-commerce | 74 | 14.9 | |
| ashewa | `com.ashewa.mobile` | e-commerce | 120 | 4.2 | |
| allstore | `com.dagmawi7.allstore` | e-commerce | 16 | 12.5 | small n |
| zemen_gebeya | `com.zemenmarket.shop` | e-commerce | 18 | 5.6 | small n |
| qetita | `com.qetita.www.twa` | e-commerce | 7 | 28.6 | tiny n |
| deliver_addis | `com.deliveraddis.deliveraddis` | delivery | 120 | 2.5 | optional |
| foyat | `com.foyat.apps` | e-commerce | 25 | 0.0 | optional |

Expected yield: roughly **+2–6k in-target rows** (mostly Amharic) depending on
actual review totals per app. "As much as available" = set a high per-variant cap
and paginate to exhaustion; the Play API caps per app.

### Inputs / Outputs

- **Input:** existing `data/raw/play/` (5 apps) + new app review pages.
- **Raw (committed this time):** new `data/raw/play/<app>_et_{am,en}.jsonl`,
  updated `manifest.json` + `SHA256SUMS`.
- **Processed (regenerated):** `data/processed/reviews.jsonl`,
  `dropped.jsonl`, `stats.json`, LID audit files.
- **Docs (committed):** `docs/research/play_expansion_report.md`, updated
  `README.md`, `PROGRESS.md`, `TASK.md`.

### Scope (in)

1. Extend `APPS` in `scripts/collect_play_reviews.py` with the ~30 apps above
   (keep existing 5).
2. Optionally probe actual review totals for tier-1 apps before the full run and
   record them in the report.
3. Collect with a high per-variant cap (`--max-per-variant`, e.g. 20000), two
   storefront variants, existing retry/throttle behavior.
4. Update `manifest.json` and `SHA256SUMS`; verify all raw checksums.
5. Re-run `scripts/build_processed.py` over the combined raw → new
   `processing_run_id` and counts.
6. Re-run the LID audit (300-row sample) so new apps are represented; update
   `language_audit_*` files and metrics.
7. Write `docs/research/play_expansion_report.md` with per-app raw counts,
   in-target share, dedupe/drop reasons, and limitations.
8. Update `TASK.md`, `PROGRESS.md`, `README.md`.

### Deliverables

- Updated `scripts/collect_play_reviews.py` (app list).
- New/updated `data/raw/play/*.jsonl`, `manifest.json`, `SHA256SUMS`.
- Regenerated `data/processed/*` (reviews, dropped, stats, LID audit).
- `docs/research/play_expansion_report.md`.
- Updated `TASK.md`, `PROGRESS.md`, `README.md`.

### Reproducibility & verification

- Raw schema stays `raw_v1`; collector is idempotent (dedupe by `review_id`).
- Existing raw files must keep their current SHA-256 values.
- Stage 2 verifies all raw checksums before processing.
- Report exact totals: raw, kept, dropped by reason, language counts, and the
  am/om delta vs. TASK 004 (`kept 21,185`; `am 1,485 / om 286 / mixed 222`).
- LID audit accuracy is reported with the new sample; no silent relabeling.

### Acceptance criteria

- [x] At least 30 apps attempted (41); per-app counts and status in `manifest.json`.
- [x] Existing raw files unchanged (checksums identical).
- [x] New raw files checksummed and verified.
- [x] One combined Stage 2 run; new `processing_run_id`; counts and drops logged.
- [x] Am/om in-target counts and Oromo delta reported (honest, even if small).
- [ ] LID audit regenerated on a sample that includes new apps.
  *Deviation:* frozen 300-row audit rescored (acc 0.916) + separate 40-row
  new-app spot-check (65% agent-labeled agreement); a fully re-labeled
  300-row sample needs native-speaker labels.
- [x] `play_expansion_report.md` documents yields and limitations.
- [x] `TASK.md`, `PROGRESS.md`, `README.md` updated.
- [x] No annotation, tokenizer, or model work in this task.

### Results (2026-12-09)

- Apps 5 → 41; raw 33,272 → **58,659** (+25,387); 82 raw files verified.
  All manifest entries `complete`; M-PESA needed a second pass (cap 5,000 →
  20,000) because of non-monotonic pagination.
- Combined Stage 2: kept **35,734**; dropped 22,925 (`duplicate_text` 20,693,
  `empty_after_clean` 1,722, `no_letters` 510). Languages: am 2,202,
  om 520, mixed 365, en 28,161, unknown 4,486.
- In-target **1,993 → 3,087** (+54.9%): am +717, om +234, mixed +143.
  Old apps kept 21,185 → 20,372 because dedupe now runs globally.
- `processing_run_id = d19bbfb5-8efa-5fdd-83eb-0fd1372668a8`; config SHA-256
  `7436046b…924011`. `SHA256SUMS` now covers `*.jsonl` only (manifest excluded
  to keep build IDs deterministic).
- LID: frozen audit 296 rows, acc 0.916 (was 0.907); new-app spot-check
  26/40 agreement. Oromo-vs-English and Somali-vs-Oromo remain weak spots.
- Full details: `docs/research/play_expansion_report.md`.


### Out of scope

- Non-Play sources (Telegram, YouTube, App Store, Facebook).
- ABSA annotation and annotation guidelines.
- Stage 3 tokenizer (TASK 007).
- Model training / MLM adaptation / ABSA heads.
- Altering external datasets or the external corpus.

### Limitations to document (do not hide)

- In-target share is low (~3–15%); most new rows will be English.
- Oromo remains scarce; the heuristic LID may undercount Latin-script Oromo.
- Some apps have very few reviews; some returned 0 via the API.
- Play pagination ceilings vary per app; "as much as available" is bounded.
- Cross-app and within-app duplicate text is removed in Stage 2, reducing counts.
- More raw data is **not** more labels; ABSA annotation is still required later.
- Public reviews may contain personal information; no usernames are stored.
