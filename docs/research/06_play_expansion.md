# Play Store Domain Expansion — Report (TASK 006)

**Date:** 2026-12-09
**Scope:** Phase 1 → Stage 1 (Data Collection). Expand in-domain Play data;
no annotation, tokenizer, or model work.
**Collector:** `scripts/t003_collect_play.py` (unchanged logic; `APPS` extended)
**Stage 2 run:** `processing_run_id = d19bbfb5-8efa-5fdd-83eb-0fd1372668a8`
**Stage 2 config SHA-256:** `7436046b…924011` (`configs/t004_cleaning.toml`, `norm_v1`)

## 1. Method

- Reused the TASK 003 collector: `raw_v1` schema, `Sort.NEWEST`,
  storefront variants `et:am` + `et:en`, 199 records/page, 0.8 s throttle,
  dedupe by `review_id`.
- Extended `APPS` from 5 to 41 apps (36 new bank/payment/e-commerce/delivery
  apps). Package IDs are the ones in `TASK.md`.
- Collected in batches with `--max-per-variant 5000`. All apps paginated to
  exhaustion (`status=complete`); M-PESA hit the 5,000 cap, so it was re-run
  with `--max-per-variant 20000` (added 1,034 more; then `complete`).
- Appended new per-app files to `data/raw/play/`; no existing raw file was
  touched.

```bash
.venv/bin/python scripts/t003_collect_play.py \
  --apps <batch> --max-per-variant 5000 --variants et:am,et:en
.venv/bin/python scripts/t003_collect_play.py \
  --apps mpesa --max-per-variant 20000 --variants et:am,et:en
sha256sum data/raw/play/*.jsonl > data/raw/play/SHA256SUMS
.venv/bin/python scripts/t004_build_processed.py
.venv/bin/python scripts/t004_audit_language.py --rescore
```

## 2. Collection results

| Metric | Before (TASK 003) | After | Delta |
|---|---:|---:|---:|
| Apps | 5 | 41 | +36 |
| Raw reviews | 33,272 | 58,659 | +25,387 |
| Raw `.jsonl` files | 10 | 82 | +72 |

- 82 manifest entries, all `status=complete` (no pending/cap status remains).
- 41 apps × 2 variants; 12 variant files are empty (0 reviews) rather than
  missing, preserving explicit "attempted" evidence.

**Language-variant finding (important):**

- `lang="am"` returns a small, *separate* Amharic review stream (near-zero
  overlap with `en`). It is the main source of Ethiopic-script rows.
- `lang="om"` and `lang="so"` return the same stream as `en` (100% overlap).
  Play exposes no Oromo review locale; Oromo appears inside the `en` stream as
  Latin script. Do not treat `et:om` as a distinct source.

**M-PESA pagination anomaly:** the first 26 pages returned duplicate/seen
records (`+0 new`), then pages 27–32 returned new rows. The API's continuation
behavior is not strictly monotonic; "as much as available" is bounded and
occasionally requires a second pass. A later re-run added 1,034 rows before
exhaustion.

## 3. Raw integrity

- All pre-existing raw files kept their checksums (the `SHA256SUMS` diff shows
  no changed hash line for old files).
- `SHA256SUMS` was regenerated over `*.jsonl` (82 entries). `manifest.json` is
  no longer included in the checksum file: it is rewritten on every run, which
  would make the Stage 2 `processing_run_id` non-deterministic. This is a
  deliberate change from TASK 004.
- Stage 2 verified every checksum before processing.

## 4. Stage 2 results (combined old + new raw)

| Metric | TASK 004 | TASK 006 | Delta |
|---|---:|---:|---:|
| Raw | 33,272 | 58,659 | +25,387 |
| Kept | 21,185* | 35,734 | +14,549 |
| Dropped | — | 22,925 | — |
| `am` | 1,485 | 2,202 | +717 (+48.3%) |
| `om` | 286 | 520 | +234 (+81.8%) |
| `mixed` | 222 | 365 | +143 (+64.4%) |
| **In-target (am+om+mixed)** | **1,993** | **3,087** | **+1,094 (+54.9%)** |
| `en` | 16,387 | 28,161 | +11,774 |
| `unknown` | 2,805 | 4,486 | +1,681 |

\*TASK 004's `kept` equalled its raw after the earlier dedupe stage.
These are language labels from the heuristic detector, not human gold labels.

Drops: `duplicate_text` 20,693, `empty_after_clean` 1,722, `no_letters` 510.

**Dedupe now acts globally:** old 5 apps kept 20,372 rows (vs 21,185 before),
i.e. 813 old rows are now dropped as duplicates of other reviews once the new
apps are present. New apps contribute 15,362 kept rows, of which 1,136 are
in-target (7.4%). Overall in-target share of kept rows is 8.6% (was 9.4%).

## 5. Per-app yield

| App | Raw | Kept | am | om | mixed | en | unknown | in-target % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| telebirr | 18,206 | 10,593 | 900 | 171 | 132 | 7,953 | 1,437 | 11.4 |
| cbe | 11,345 | 7,220 | 431 | 87 | 62 | 5,762 | 878 | 8.0 |
| mpesa | 6,247 | 3,287 | 199 | 64 | 29 | 2,553 | 442 | 8.9 |
| jiji | 3,719 | 2,299 | 70 | 11 | 14 | 2,031 | 173 | 4.1 |
| awashbirr | 3,648 | 1,997 | 70 | 41 | 12 | 1,564 | 310 | 6.2 |
| cbebirr_plus | 2,500 | 1,479 | 95 | 23 | 21 | 1,119 | 221 | 9.4 |
| ebirr | 2,232 | 1,350 | 27 | 40 | 14 | 1,026 | 243 | 6.0 |
| boa_apollo | 2,280 | 1,597 | 99 | 6 | 17 | 1,317 | 158 | 7.6 |
| boa_mobile | 1,826 | 1,211 | 91 | 10 | 14 | 963 | 133 | 9.5 |
| dashen_superapp | 1,257 | 900 | 53 | 5 | 8 | 770 | 64 | 7.3 |
| beu_delivery | 898 | 796 | 20 | 0 | 4 | 745 | 27 | 3.0 |
| telebirr_partner | 800 | 444 | 42 | 3 | 9 | 277 | 113 | 12.2 |
| dashen_mobile | 520 | 320 | 16 | 5 | 8 | 253 | 38 | 9.1 |
| cbe_ethiodirect | 344 | 239 | 15 | 6 | 1 | 168 | 49 | 9.2 |
| zmall | 323 | 284 | 2 | 0 | 3 | 270 | 9 | 1.8 |
| coopapp | 261 | 183 | 3 | 9 | 1 | 149 | 21 | 7.1 |
| nibtera | 247 | 162 | 5 | 0 | 2 | 144 | 11 | 4.3 |
| hibret | 203 | 138 | 6 | 0 | 0 | 123 | 9 | 4.3 |
| wegagen | 197 | 89 | 8 | 0 | 0 | 76 | 5 | 9.0 |
| oromia_bank | 175 | 114 | 2 | 11 | 1 | 90 | 10 | 12.3 |
| telebirr_remit | 177 | 97 | 4 | 3 | 0 | 73 | 17 | 7.2 |
| siinqee | 170 | 101 | 0 | 7 | 2 | 83 | 9 | 8.9 |
| deliver_addis | 163 | 156 | 1 | 0 | 3 | 148 | 4 | 2.6 |
| ashewa | 135 | 111 | 6 | 0 | 1 | 85 | 19 | 6.3 |
| awash_online | 133 | 105 | 5 | 2 | 0 | 73 | 25 | 6.7 |
| milkii | 113 | 67 | 5 | 4 | 0 | 48 | 10 | 13.4 |
| hijra | 88 | 64 | 3 | 5 | 1 | 51 | 4 | 14.1 |
| amhara_bank | 81 | 58 | 2 | 0 | 0 | 50 | 6 | 3.4 |
| gari | 78 | 55 | 9 | 1 | 3 | 34 | 8 | 23.6 |
| coop_alhuda | 48 | 31 | 0 | 6 | 1 | 17 | 7 | 22.6 |
| tsedey | 40 | 24 | 4 | 0 | 0 | 17 | 3 | 16.7 |
| abay | 35 | 32 | 1 | 0 | 0 | 24 | 7 | 3.1 |
| anbesa | 34 | 29 | 3 | 0 | 0 | 20 | 6 | 10.3 |
| zamzam | 33 | 24 | 0 | 0 | 0 | 23 | 1 | 0.0 |
| enat | 32 | 20 | 1 | 0 | 0 | 17 | 2 | 5.0 |
| foyat | 26 | 17 | 1 | 0 | 0 | 15 | 1 | 5.9 |
| allstore | 16 | 16 | 2 | 0 | 0 | 11 | 3 | 12.5 |
| zemen_gebeya | 18 | 14 | 0 | 0 | 1 | 12 | 1 | 7.1 |
| qetita | 7 | 7 | 1 | 0 | 1 | 5 | 0 | 28.6 |
| berhan | 3 | 3 | 0 | 0 | 0 | 1 | 2 | 0.0 |
| coop_x | 1 | 1 | 0 | 0 | 0 | 1 | 0 | 0.0 |

## 6. LID audit

- The 300-row audit set was **kept frozen** (rules were not changed), then
  rescored: 296 rows still present after the larger dedupe; accuracy **0.916**
  (was 0.907). Per-class F1: am 0.973, om 0.967, en 0.916, mixed 0.914,
  unknown 0.710. Main confusion: English short/generic text → `unknown` (12).
- A **separate 40-row spot-check drawn only from new apps** was labeled by the
  agent (English/Amharic/Oromo script heuristics; not native-speaker verified):
  **26/40 = 65% agreement**. Errors concentrate in:
  - Latin-script Oromo predicted as `mixed` (e.g. "app kun bayye bayye
    gariidha!"), and English predicted as `mixed`;
  - Somali (`somalida isticmaasha…`) predicted as `om`; Somali is not in the
    taxonomy and should be `unknown`;
  - transliterated Amharic in Latin script (e.g. "betam yastelal…") predicted
    as `am` where the gold is ambiguous;
  - short/filler Ethiopic ("ይይይይይ") and short English ("wow!", "omg")
    predicted `am`/`unknown`.
- **Not done:** a new fully re-labeled 300-row sample including new apps. That
  needs native-speaker labeling; the frozen-set rescore plus the 40-row
  spot-check are reported instead, and the acceptance box is left unchecked.

## 7. Findings and limitations

1. **Yield is real but modest:** +1,094 in-target rows (+54.9%), Oromo +234.
   In-target share stays low (~8%); most raw is English.
2. **Oromo is structurally scarce:** no Oromo Play locale; `et:om` duplicates
   `en`. Latin-script Oromo is mixed into English reviews and is easy to
   misclassify. Somali reviews may contaminate `om`.
3. **Global dedupe can reduce old counts:** old apps lost 813 kept rows to
   cross-app duplicates. This is expected, not data loss in raw.
4. **"Good/nice app" spam dominates drops:** 20,693 duplicate rows; annotation
   will need aspect-bearing reviews, so the usable ABSA pool is smaller than
   the in-target count.
5. **API ceilings/pagination are unstable:** M-PESA needed two passes; several
   apps have <50 reviews; one app (`coop_x`) has 1.
6. **CBE Superapp** (`com.cbe.superapp`) still returns 0 reviews; still skipped.
7. **More raw ≠ more labels:** ABSA annotation is still required; no aspect or
   sentiment labels were created here.
8. **Privacy:** only public review text/metadata; no usernames stored.

## 8. Reproducibility notes

- Collection is additive and idempotent per `review_id`; re-running an app adds
  only unseen reviews.
- Empty variant files are intentional (attempted, zero results).
- To rebuild: `sha256sum data/raw/play/*.jsonl > data/raw/play/SHA256SUMS` then
  `.venv/bin/python scripts/t004_build_processed.py`.
- `data/processed/play/reviews.jsonl` is regenerated; `dropped.jsonl` and
  `stats.json` record every drop reason.
- **Post-rename rebuild (TASK 007):** after outputs moved to
  `data/processed/play/`, Stage 2 reran with config hash
  `64fe06aa…3360` and run ID `cbe0b58d-67c8-5d00-be0a-3bd819b627fa`.
  Counts/languages were identical (raw 58,659; kept 35,734; in-target 3,087);
  LID audit stayed at 0.916.

## 9. Recommendation

Keep this raw expansion (raw stays immutable once committed). The next
task should be **annotation** of the expanded Play pool (aspect + per-aspect
sentiment), not more scraping. The tokenizer (TASK 008; TASK 007 was the naming
cleanup) can then train on the
larger Play + external corpus. If Oromo remains a project requirement, plan a
targeted non-Play Oromo source or an Oromo-speaker review pass, because Play
alone will not supply enough.
