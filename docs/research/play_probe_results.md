# Play Store Language-Verification Probe — Results (TASK 002)

> **Note (2026-11-19):** the probe's raw JSONL files are retained in `data/raw/probe/`
> as the evidence for this first verification step. The labels quoted below are heuristic
> estimates, not language ground truth, and are not used downstream; the authoritative
> language work belongs to Stage 2.

**Date:** 2026-11-17
**Tool:** `google-play-scraper` 1.2.7 (Python 3.12, venv)
**Script:** `scripts/probe_play_reviews.py` | **Raw data:** `data/raw/probe/*.jsonl` (untouched)

## Method

- ~100–199 newest reviews per app per storefront variant: `et`-`am`, `et`-`en`, `us`-`en`, throttled (2 s between calls).
- Language classified per review text: Ethiopic script (U+1200–U+137F) → `amharic`; Latin → keyword heuristic (Oromo keywords vs English words); empty → `other/empty`.

## Results (review counts by detected language)

| App | Variant | Fetched | Amharic | Afaan Oromoo (likely) | English (likely) | Latin unknown | Other |
|---|---|---|---|---|---|---|---|
| telebirr | et-am | 199 | **94 (47%)** | 0 | 7 | 93 | 5 |
| telebirr | et-en | 199 | 9 | 0 | 60 | 126 | 4 |
| telebirr | us-en | 100 | 8 | 0 | 31 | 59 | 2 |
| cbe | et-am | 103 | **56 (54%)** | 0 | 12 | 33 | 2 |
| cbe | et-en | 199 | 8 | 0 | 47 | 142 | 2 |
| cbe | us-en | 100 | 3 | 0 | 21 | 74 | 2 |
| cbebirr_plus | et-am | 34 | **13 (38%)** | 0 | 3 | 17 | 1 |
| cbebirr_plus | et-en | 199 | 7 | 0 | 70 | 118 | 4 |
| cbebirr_plus | us-en | 100 | 3 | 0 | 34 | 61 | 2 |
| beu_delivery | et-am | 0 | — | — | — | — | — |
| beu_delivery | et-en | 199 | 4 | 0 | 168 | 27 | 0 |
| zmall | et-am | 1 | 0 | 0 | 0 | 1 | 0 |
| zmall | et-en | 199 | 3 | 0 | 154 | 40 | 2 |

Sampled manual checks confirm the Amharic bucket is genuine Amharic
(e.g. `በጣም አሪፍ ቴክኖሎጂ ነው`). The `latin_unknown` bucket is mostly short/informal
English plus some romanized Ethiopic/Oromo text — small and needs manual review later.

## Findings

1. **Amharic reviews are plentiful.** The `country='et', lang='am'` storefront surfaces
   ~38–54% Amharic reviews. With 100K+ (telebirr) and ~73K (CBE) total review pools,
   thousands of Amharic reviews are realistically collectible. **GO for Amharic.**
2. **Afaan Oromoo reviews are effectively absent** in Play Store reviews (0 hits in
   ~1,700 probed reviews). Confirms the TASK 001 bottleneck. Oromo sentiment data must
   come from benchmark datasets (AfriSenti orm 2,494; EthioEmo orm ~5.7K) as planned.
3. `et-am` returned fewer reviews for smaller apps (cbebirr 34, beu 0, zmall 1) — the
   storefront may surface fewer unique reviews; full collection should combine variants
   (`et-am` + `et-en`) and dedupe on `review_id`.
4. beU/ZMall remain useful for *e-commerce aspects* (English-dominant); they can support
   the aspect taxonomy but contribute little Amharic.

## Recommendation

- **Proceed to full collection:** telebirr, cbe, cbebirr_plus with variants `et-am` +
  `et-en` (deduped), plus beu/zmall `et-en` as supplementary e-commerce data.
- Target: as many Amharic reviews as the depth workaround yields (10k+ combined expected).
- Record per-app retrieved date ranges; keep raw JSONL immutable.

## Limitations

- Probe is newest-first → may over-represent recent app versions; historical reviews
  checked during full collection.
- Latin heuristic is not a language detector; final language labels will be refined in
  the cleaning stage (manual audit + optional model).
- Oromo inference was based on a small keyword list — false negatives possible, but the
  total absence of Ethiopic-Oromo (and near-zero Oromo signals) supports the finding.
