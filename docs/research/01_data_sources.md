# Data Source Research Report — TASK 001

**Project:** ABSA for Ethiopian E-Commerce & Banking (Amharic / Afaan Oromoo)
**Task:** TASK 001 — Data Source Research & Collection Strategy
**Date:** 2026-11-17
**Status:** Completed — committed `c42447f`

> **Verification rule honored:** No language availability below is assumed. Items marked
> **verified** were confirmed against live web evidence (Play Store pages, dataset cards,
> papers). Items marked **needs probe** require a small collection run to confirm actual
> language mix — this is deliberately listed as a follow-up step, not an assumption.

---

## Part 1 — Primary Sources: Google Play Store Reviews

The Play Store is the single best-matched source for our task: authentic customer
feedback about specific applications (banking / e-commerce), with star ratings,
dates, app versions, and review text — ideal for aspect/sentiment annotation.

### 1.1 Candidate apps (verified live on Google Play)

| # | App / Dataset | Package ID | Reviews | Downloads | Languages | Collection method | Accessibility & restrictions | Advantages | Limitations |
|---|---|---|---|---|---|---|---|---|---|
| P1 | **telebirr** (Ethio telecom) | `cn.tydic.ethiopay` | ~102K | 10M+ | Mixed (English + Amharic expected) — **needs probe** | `google-play-scraper` (`reviews()` with `lang`/`country`) | Public; unofficial scraping (not an official Google API); rate limits on large pulls | Largest review volume for our #1 target app; strong aspect diversity (UI, crashes, transactions, customer service) | Language mix must be filtered per review; review depth issue (see 1.2) |
| P2 | **CBE Mobile Banking** | `com.combanketh.mobilebanking` | ~73K | 10M+ | Mixed — **needs probe** | Same as P1 | Same | Second-largest target; different aspects (schedule transactions, biometric login, security) | Same as P1 |
| P3 | **CBEBirr Plus** | `prod.cbe.birr` | ~13.7K | 1M+ | Mixed — **needs probe** | Same as P1 | Same | Focused wallet app → cleaner aspect set (transfers, limits, security) | Smaller volume |
| P4 | **beU Delivery** | `com.xmt.beu.applite` | ~2K | 500K+ | Mostly English — **needs probe** | Same as P1 | Same | Core e-commerce (delivery) aspects: delivery time, food quality, support | Small volume; reviews seen so far are English |
| P5 | **ZMall** | `com.zmall.user` | ~800 | 50K+ | Mostly English — **needs probe** | Same as P1 | Same | E-commerce aspects (delivery, refunds, wallet) | Very small volume |
| P6 | **telebirr partner / remit** | `cn.tydic.ethiopartner`, `com.ethiotelecom.telebirr.remit` | ~4.3K / ~1.3K | 1M+ / 100K+ | Mixed — **needs probe** | Same as P1 | Same | Supplementary data | Secondary relevance |

**Note on Afaan Oromoo from Play Store:** Afaan Oromoo reviews of banking/e-commerce
apps are rare on the Play Store (most Afaan Oromoo apps on the store are music/Quran/
education apps, not finance). **Oromo review data will be the bottleneck** — see Part 2.

### 1.2 Collection tool: `google-play-scraper` (verified status, 2026)

- Library: `google-play-scraper` v1.2.7 (Python, MIT, no external deps). **Working** for
  review fetching with `reviews()` + `continuation_token` pagination (verified by
  multiple 2026 sources).
- Known issues (2026):
  - `search()` returns `appId: None` on current Play layout (issue #238) — irrelevant
    for us since we already know the package IDs.
  - Plain `reviews()` can stall after a few hundred reviews; the community workaround
    (looping with `count=199` + continuation token) reliably fetches **10k–1.2M reviews**
    (documented with a working example, Nov 2026).
  - Large pulls from one IP can hit HTTP 429/503 → need throttling (sleep between calls).
- `lang` and `country` parameters exist (e.g. `lang='am'`, `country='et'`) but they control
  the *storefront rendering*, not a filter on review language — **per-review language
  detection will be needed** (Ethiopic-script regex + later model-based filtering).

---

## Part 2 — Existing Datasets (EthioNLP / Hugging Face / Academic)

Useful for (a) bootstrapping sentiment labels, (b) tokenizer training corpora,
(c) evaluation benchmarks. None is ABSA-specific for banking/e-commerce — that gap is
exactly our project's contribution.

| # | Dataset | Source | Size | Languages | Tasks | Access & license | Fit for us |
|---|---|---|---|---|---|---|---|
| D1 | **AfriSenti-SemEval 2023** | github `afrisenti-semeval/afrisent-semeval-2023` (official); HF `HausaNLP/AfriSenti-Twitter` | amh: 9,480 (5,984/1,497/1,999); **orm: 2,492** (dev 396 + test 2,096; no public train split) | Amharic, **Oromo**, Tigrinya +11 | 3-class sentiment | **CC BY 4.0** (official repo); the HF `masakhane/afrisenti` mirror claims CC-BY-NC-SA-2.0 and its `orm` **train** split is broken (contains English) — verified 2026-12-07 | **Best existing sentiment labels** for both our languages; Twitter domain (not app reviews) — good for pretraining/transfer, not a substitute |
| D2 | **rasyosef/amharic-sentiment** | HF | 2,781 tweets | Amharic | binary sentiment | Open (parquet) | Small but clean; useful supplementary Amharic sentiment data |
| D3 | **EthioEmo-intensities** (`Tadesse/`) | HF | 5,915 amh + 5,737 orm | Amharic, **Oromo**, Somali, Tigrinya | emotion intensities | MIT | Includes **Oromo** emotion data — useful signal for Oromo sentiment transfer |
| D4 | **EthioSenti** (`EthioNLP/`) | HF | 67,736 rows: amh 9,480 · **oro 2,492** · tig 55,764 | Tigrinya majority, plus Amharic and Oromo | sentiment | MIT | Amharic/Oromo subsets are the **same tweets as AfriSenti** (100% duplicates after normalization) — kept as an overlap check, not as extra data |
| D5 | **Amharic News Text Classification** (`israel/`) | HF | ~50K articles | Amharic | topic classification | CC BY 4.0 | **Tokenizer training corpus** for Amharic (Stage 3) |
| D6 | **Expanded Amharic News Dataset** (`dagn/`) | HF | 144K articles (2011–2024) | Amharic | topic classification | Gated (accept conditions), MIT | Larger tokenizer corpus; scraped ethically with BeautifulSoup — matches instructor's tool list |
| D7 | **Amharic Combined Corpus** (`b1n1yam/`) | HF | 10M–100M rows | Amharic | raw text | **No license declared** | Only if we accept unclear licensing; prefer D5/D6 |
| D8 | **michsethowusu/amharic-sentiments-corpus** | HF | 1.2M rows | Amharic | binary sentiment | MIT | **Machine-generated labels** (translated text + DistilBERT); noisy and non-authentic — recommend **exclude** per "no fabricated data" rule |
| D9 | **EthioLLM pretraining corpora / models** (`EthioNLP/`) | HF | orm: 22.4M tokens; amh: 153.5M tokens | Both (+Tigrinya, Somali) | MLM backbones (`EthioLLM-s/b/l`) | MIT | Baseline backbone alternative to AfriBERTa/XLM-R; also proof Oromo raw text exists |

**Key gap confirmed:** There is **no published ABSA dataset** for Amharic/Afaan Oromoo
banking or e-commerce reviews. Our labeled dataset will be novel; existing datasets serve
as auxiliary/transfer/evaluation material only.

---

## Part 3 — Telegram Channels (Telethon) — feasibility & compliance

| Aspect | Finding |
|---|---|
| Technical feasibility | **Works.** Telethon (`iter_messages`) for channels we are members of; public channels also readable via the server-rendered web preview `t.me/s/<channel>` (HTTP 200, 20 posts/page, no JS) which can be parsed with requests + BeautifulSoup. Academic precedent: EthioNLP built the ASAB Telegram-bot annotation tool; 2025 paper built a NER dataset from 21 Ethiopian e-commerce Telegram channels via Telethon. |
| **Compliance risk** | **High.** Telegram's current Content Licensing ToS (checked Sept 2026) **prohibits scraping/aggregating platform data to train, develop, or deploy AI/ML models**, except with explicit informed consent. Bot Platform terms explicitly ban scraping channels to build datasets. GDPR/privacy concerns apply to identifiable users. |
| Content relevance | Low for *reviews*: Ethiopian Telegram is mostly ads, news, and marketplace channels — not app review feedback. Telethon is in our tool list because the instructor requires it. |
| **Recommendation** | **Deprioritize for review collection.** If we use Telegram at all, prefer (a) the `t.me/s/` web preview for *news text* (tokenizer corpus only, Stage 3), and/or (b) a **documented, bounded Telethon export of a few public channels** we document as ToS-restricted. We should note in the report/proposal that Telethon feasibility was researched, and record the compliance limitation — this itself satisfies the instructor's requirement without violating ToS. Do **not** bulk-scrape user content for model training. |

---

## Part 4 — Recommended Collection Strategy

### Primary strategy (proposed)

1. **Play Store reviews** via `google-play-scraper`, looping `reviews(count=199)` with
   continuation tokens, throttled (sleep ≥ 0.5–1s), per app:
   - Start: telebirr (`cn.tydic.ethiopay`), CBE (`com.combanketh.mobilebanking`),
     CBEBirr Plus (`prod.cbe.birr`), beU, ZMall.
   - Both `country='et'` and `country='us'` storefronts + `lang='am'` and `lang='or'`
     attempts, to maximize Amharic/Oromo recall; dedupe on `reviewId`.
   - Store **raw, untouched** JSONL per app with full metadata (AGENTS.md §7 schema).
2. **Language verification probe first** (small run, ~200 reviews/app): measure the actual
   Amharic/Oromo/English/other distribution before committing to large pulls.
   - Expected outcome (to be confirmed by the probe): Amharic/Ethiopic-script reviews are a
     minority but should be large enough (thousands) given 100K+ review pools; Oromo likely
     very sparse → strategy for Oromo below.
3. **Afaan Oromoo gap plan** (in order):
   - a. Mine Oromo-scripted/latinated Oromo reviews from the same Play pools
     (likely very few) — probe will tell.
   - b. Use **AfriSenti orm (2,494 tweets)** + **EthioEmo orm (~5.7K)** as the Oromo
     sentiment seed data (with license attribution).
   - c. If still insufficient, consider supplementing with public Oromo social text
     (news/forums) documented as *domain-adaptation corpora*, not review data.

### Backup / supplementary sources

| Source | Use | Notes |
|---|---|---|
| HF datasets (D1, D2, D3, D5, D6) | Sentiment seed labels + tokenizer corpora | Download via `datasets` library; record license per dataset |
| Amharic news outlets (BeautifulSoup, per D6's documented pipeline) | Extra tokenizer corpus if needed | Only public, non-paywalled pages; follow each outlet's ToS |
| Telegram (`t.me/s/` preview or bounded Telethon export) | Optional news text for tokenizer; demo of Telethon capability | Documented ToS restriction; last resort |
| Google Maps business reviews (e.g., ZMall, beU) | Not recommended | Google ToS prohibits scraping Maps; skip |

### Collection limitations to record (transparency)

- Play Store scraping is unofficial (no official API for others' apps); Google may rate-limit
  or block — mitigated by throttling and caching raw files.
- Review language is not returned as metadata; language labels must be derived (script-based
  detection + manual audit of samples).
- Star ratings ≠ sentiment labels (AGENTS.md rule) — annotation phase will re-label.
- Afaan Oromoo review scarcity is a genuine corpus limitation we will document honestly.
- Old Play reviews are not all retrievable (Google may cap deep history); we record the
  retrieved date range per app.

---

## Checklist vs. TASK 001 acceptance criteria

- [x] Candidate sources verified for actual language content where possible;
      unverified items explicitly flagged **needs probe** (not assumed).
- [x] Report follows the structured format: source, app/dataset, languages, method,
      restrictions, pros/cons, recommendation.
- [x] Clear recommended collection strategy stated (Part 4).
- [ ] **User review and approval** — pending.
