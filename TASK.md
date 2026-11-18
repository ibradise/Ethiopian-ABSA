# TASK.md — Current Task

> **Rule:** This file contains ONLY the current task. Do not work on anything else, and do not start the next task without user approval.

---

## TASK 002 — Play Store Language-Verification Probe

**Status:** Deliverable produced — awaiting user review
**Stage:** Phase 1 → Stage 1 (Data Collection)
**Priority:** High

### Objective

Run a small, throttled probe of Google Play reviews for our target apps to measure the
**actual language distribution** (Amharic / Afaan Oromoo / English / other) before
committing to a full collection run. This is the verification step flagged in the
TASK 001 report ("needs probe") — it must not be assumed.

### Context / Constraints

- TASK 001 report (`docs/research/data_sources_report.md`) was reviewed and approved by the user.
- Still **Stage 1** — no normalization, tokenization, or model work.
- Throttle requests (sleep between calls) to respect Google Play's rate limits.
- Raw probe data must be stored untouched; nothing overwrites existing data.

### Scope (what to do)

1. Create a Python virtual environment (`.venv`) and install only:
   `google-play-scraper`, `pandas` (dependency discipline per AGENTS.md §10).
2. Probe apps (package IDs from TASK 001 report):
   - `cn.tydic.ethiopay` (telebirr)
   - `com.combanketh.mobilebanking` (CBE)
   - `prod.cbe.birr` (CBEBirr Plus)
   - `com.xmt.beu.applite` (beU Delivery)
   - `com.zmall.user` (ZMall)
3. Fetch ~200 reviews per app per storefront variant (throttled), e.g.:
   `country='et', lang='am'` and `country='us', lang='en'`, sort NEWEST.
4. Classify each review's language by script:
   - Ethiopic range (U+1200–U+137F) → Amharic
   - Latin script → check Oromo-specific keyword signal vs English
   - No/empty text → count as "rating only"
5. Store raw probe output in `data/raw/probe/` (JSONL, untouched) and produce
   a summary table.

### Deliverables

- `data/raw/probe/<app>_<storefront>.jsonl` — raw probe reviews
- `scripts/probe_play_reviews.py` — reusable probe script
- `docs/research/play_probe_results.md` — language distribution table + recommendation

### Out of Scope

- Full collection (thousands of reviews) — only the probe.
- Annotation, normalization, tokenization.

### Acceptance Criteria

- [x] Probe runs successfully without errors for all listed apps.
- [x] Actual language distribution measured and reported per app.
- [x] Clear go / no-go recommendation for full collection (and from which storefronts).
- [ ] TASK.md and PROGRESS.md updated.
