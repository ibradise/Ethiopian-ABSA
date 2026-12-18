# Stage 3 — AfriBERTa Tokenizer Audit & Extension (TASK 009)

**Date:** 2026-12-19  
**Status:** Completed — approved 2026-12-19  
**Route:** Official AfriBERTa tokenizer with vocabulary extension (instructor Stage 3 option). No from-scratch BPE/WordPiece tokenizer and no MLM/model training in this task.

## Summary

- Pinned `castorini/afriberta_large` at revision
  `231d92411ab8a99add67eda412ee948c74a4b179` (MIT, `XLMRobertaTokenizer`,
  vocab size 70,006). Only tokenizer files were loaded; no model weights were
  downloaded and `torch` was not installed.
- Built the Stage 3 audit corpus from `normalized_text`: 3,087 in-target Play
  rows plus 81,974 external `am`/`om` rows = **85,061 rows → 85,035 unique
  texts** after exact-text deduplication (26 duplicates removed).
- Baseline: **2,415,222 tokens**, 1.7596 tokens/word, 0.3240 tokens/char,
  **41.78%** multi-piece word occurrences, **8,398 UNK tokens (0.3477%)**.
- Selected **150 domain lexemes** (107 `am`, 13 `mixed`, 30 `om`) from 973
  eligible Play candidates. Added each lexeme with a leading-space variant and
  a plain variant: **300 requested token entries → 292 new vocab IDs + 8
  reused existing base-token IDs**. Extended size: **70,298** (base 70,006).
- Token reduction: **5,617 tokens (-0.2326%) overall**; **Play target: 2,435
  tokens (-5.1423%)**; Play `am` -5.4169%, Play `mixed` -3.9052%, Play `om`
  -5.5704%. External corpus: -0.1344%.
- Validation passed: old token IDs unchanged, new IDs contiguous and appended,
  every selected lexeme is one token at start/mid-sentence, content round-trip
  has no regression versus the baseline, and token reduction is positive.
- Baseline tokenizer is itself not character-exact on all text (500-row sample:
  445/500 content-ok). Extended decoder preserves content on the same 445/500
  rows; strict whitespace-exact decode changes from 445 to 438/500 (7
  whitespace-only regressions, documented below).

## 1. Base Tokenizer Contract

| Field | Value |
|---|---|
| Model/repo | `castorini/afriberta_large` |
| Revision | `231d92411ab8a99add67eda412ee948c74a4b179` |
| License | MIT |
| Tokenizer class | `XLMRobertaTokenizer` (slow wrapper over `tokenizers` backend) |
| Base vocab / `len(tokenizer)` | 70,006 |
| UNK token | `<unk>`; tokenizer encodes OOV characters with ID **3**, while configured `unk_token_id` is **4** (both IDs decode as `<unk>`) |
| Special tokens | `<s>` 0, `<pad>` 1, `</s>` 2, `<unk>` 3/4, `<mask>` 70005 |

The duplicate `<unk>` IDs are a base-checkpoint quirk. TASK 009 preserves the
base vocabulary and ID mapping; it does not modify this behavior. TASK 010
should record both IDs and verify embedding/model handling of ID 3 versus ID 4.

## 2. Corpus Counts and Deduplication

Input files:
- Play: `data/processed/play/reviews.jsonl`, languages `am`, `om`, `mixed`.
- External: `data/processed/external/corpus.jsonl`, languages `am`, `om`.

Deduplication rule: exact `normalized_text` match; Play rows are read first, so
a duplicate keeps the Play occurrence. No raw or processed input file was
modified.

| Source:language | Raw rows | Unique rows | Removed duplicates |
|---|---:|---:|---:|
| `play:am` | 2,202 | 2,202 | 0 |
| `play:mixed` | 365 | 365 | 0 |
| `play:om` | 520 | 520 | 0 |
| `external:am` | 62,576 | 62,554 | 22 |
| `external:om` | 19,398 | 19,394 | 4 |
| **Total** | **85,061** | **85,035** | **26** |

## 3. Baseline Tokenizer Audit

Metrics computed on the 85,035 unique texts using the unmodified tokenizer.
`multi-piece word rate` is the share of word occurrences (excluding configured
noise words) that tokenize into more than one piece. UNK counts include both
`<unk>` IDs 3 and 4.

| Slice | Rows | Words | Tokens | Tokens/word | Tokens/char | Multi-piece word rate | UNK tokens | UNK rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall | 85,035 | 1,372,610 | 2,415,222 | 1.7596 | 0.3240 | 41.78% | 8,398 | 0.3477% |
| Play | 3,087 | 25,747 | 47,352 | 1.8391 | 0.3311 | 38.97% | 583 | 1.2312% |
| External | 81,948 | 1,346,863 | 2,367,870 | 1.7581 | 0.3238 | 41.84% | 7,815 | 0.3300% |
| `am` (all) | 64,756 | 1,116,658 | 1,954,529 | 1.7503 | 0.3553 | 41.17% | 7,026 | 0.3595% |
| `mixed` (all) | 365 | 4,911 | 9,321 | 1.8980 | 0.3071 | 32.80% | 77 | 0.8261% |
| `om` (all) | 19,914 | 251,041 | 451,372 | 1.7980 | 0.2346 | 44.69% | 1,295 | 0.2869% |

Observations:
- Oromo is the most fragmented language by word rate (44.69%), while Play
  overall has lower fragmentation than external text but a higher UNK rate
  (1.23% vs 0.33%).
- The highest-frequency fragmented terms over the whole corpus are dominated
  by external social-media vocabulary, e.g. `nafxanyaa` (4 pieces, 539),
  `pheenxee` (4 pieces, 419), `broodkaastingi` (6 pieces, 241), `oromoon`
  (2 pieces, 1,049), `yaa` (2 pieces, 903), and Amharic forms such as `ቅማላም`
  (3 pieces, 374), `ተላላኪ` (3 pieces, 294), `ዘመዴ` (3 pieces, 284).
- Raw-frequency ranking over the combined corpus is therefore not a good
  domain selector: it pulls political/social Twitter terms and placeholders
  (`url`, `username`) rather than Play product-review vocabulary. Extension
  selection was restricted to Play-domain occurrences; external counts are
  still reported for each candidate.
- Top fragmented Play-domain examples include `birr` (2 pieces), `ተመችቶኛል`
  (4), `telebirr` (3), `baay'ee` (3), `betam` (2), `አፕዴት` (4),
  `አፕሊኬሽን` (3), `ቴሌብር` (2), `ወድጄዋለሁ` (3), `በርቱ` (2), `cbe` (2).

Full baseline data: `tokenizer/base_tokenizer_stats.json`; per-word splits:
`tokenizer/word_fragmentation.tsv` (72,776 fragmented word types with base
token count ≥2 and total count ≥2).

## 4. Candidate Selection

Rules in `configs/t009_tokenizer.toml`:
- Source scope for selection: **Play target corpus** (`am`, `mixed`, `om`).
  External `am`/`om` counts are reported but cannot qualify a candidate by
  themselves. This avoids recruiting external political/social and placeholder
  noise into the tokenizer extension.
- Eligibility:
  - `play_count >= 2`
  - `total_count >= 2`
  - `len(word) >= 3`
  - base tokenizer splits the word into `>= 2` pieces
  - not an excluded placeholder/noise word (`url`, `username`, `http`,
    `https`, `www`) or English function word/contraction
- Deterministic score: `play_count * (base_token_count - 1)`; ties broken by
  higher Play count, higher external count, then lexical order.
- 973 eligible candidates; top **150 lexemes** selected. Language mix of
  selected candidates: **107 `am`, 13 `mixed`, 30 `om`**.

Selected top 15:

| Rank | Lexeme | Lang | Play count | Ext count | Base pieces | Base split | Score |
|---:|---|---|---:|---:|---:|---|---:|
| 1 | `birr` | am | 172 | 1 | 2 | `▁bir\|r` | 172 |
| 2 | `ተመችቶኛል` | am | 50 | 28 | 4 | `▁ተመ\|ች\|ቶ\|ኛል` | 150 |
| 3 | `telebirr` | om | 49 | 4 | 3 | `▁tele\|bir\|r` | 98 |
| 4 | `baay'ee` | om | 44 | 109 | 3 | `▁baay\|'\|ee` | 88 |
| 5 | `betam` | am | 72 | 0 | 2 | `▁beta\|m` | 72 |
| 6 | `አፕዴት` | am | 22 | 0 | 4 | `▁አ\|ፕ\|ዴ\|ት` | 66 |
| 7 | `አፕሊኬሽን` | am | 28 | 0 | 3 | `▁\|አፕሊኬሽ\|ን` | 56 |
| 8 | `ለአጠቃቀም` | am | 46 | 0 | 2 | `▁ለ\|አጠቃቀም` | 46 |
| 9 | `ቴሌብር` | am | 46 | 0 | 2 | `▁ቴሌ\|ብር` | 46 |
| 10 | `ወድጄዋለሁ` | am | 22 | 7 | 3 | `▁ወድ\|ጄ\|ዋለሁ` | 44 |
| 11 | `በርቱ` | am | 42 | 111 | 2 | `▁በ\|ርቱ` | 42 |
| 12 | `cbe` | am | 41 | 2 | 2 | `▁c\|be` | 41 |
| 13 | `አፕልኬሽን` | am | 17 | 0 | 3 | `▁\|አፕል\|ኬሽን` | 34 |
| 14 | `bareedadha` | om | 15 | 4 | 3 | `▁baree\|da\|dha` | 30 |
| 15 | `አፕሊኬሽኑ` | am | 14 | 0 | 3 | `▁\|አፕሊኬሽ\|ኑ` | 28 |

Full ranked table: `tokenizer/extension_candidates.tsv` (973 rows, `selected`
column marks the top 150).

## 5. Tokenizer Extension

For each selected lexeme, two tokenizer entries are added via `add_tokens`:

1. **Leading-space variant** `▁<lexeme>` with `normalized=True`,
   `single_word=False`.
2. **Plain variant** `<lexeme>` with `normalized=True`, `single_word=True`.

The pair is needed because the base `XLMRobertaTokenizer` does not consistently
preserve spaces around added tokens when decoding. The leading-space entry
matches after whitespace; the plain entry matches at the beginning of text.
This restores exact spacing for ordinary added-token occurrences while keeping
the base tokenizer's existing vocabulary IDs unchanged.

Result:
- Selected lexemes: **150** (within the configured 100–300 range).
- Requested token entries: **300** (150 leading-space + 150 plain).
- New vocab IDs: **292** (IDs `70,006`–`70,297`).
- Reused existing base-token IDs: **8** — these plain tokens already existed in
  the base vocabulary and `add_tokens` made them matchable without creating a
  new ID: `password` (50,944), `ቀጥሉ` (27,699), `baye` (5,283),
  `አገልግሎቱ` (30,287), `des` (11,037), `ethiopia` (36,822),
  `አዋሽ` (44,883), `ገራሚ` (59,315).
- Final tokenizer length: **70,298** = 70,006 + 292.
- Saved files:
  - `tokenizer/afriberta_extended/tokenizer.json`
  - `tokenizer/afriberta_extended/tokenizer_config.json`
  - `tokenizer/extension_metadata.json` (base revision, selected lexemes,
    every added entry/ID/variant, reuse flags, validation metrics)
- TASK 010 must resize AfriBERTa embeddings to **70,298**. The 8 reused plain
  entries already have old embedding rows; only the 292 new IDs need new rows.

## 6. Validation

Validation was run with `scripts/t009_extend_tokenizer.py validate` after
saving and reloading the extended tokenizer from disk. All required checks
passed:

| Check | Result |
|---|---|
| Base length matches metadata | PASS |
| Extended length matches metadata | PASS |
| Extended length = base + new IDs | PASS (70,006 + 292 = 70,298) |
| All old token IDs unchanged | PASS (all base vocab entries checked) |
| New IDs contiguous from base length | PASS |
| All 300 requested entries resolved | PASS |
| New/reused token counts correct | PASS (292 new, 8 reused) |
| Selected lexeme count in 100–300 | PASS (150) |
| Token-entry limit respected | PASS (300 ≤ 300) |
| Every lexeme is one token at start | PASS |
| Every leading-space variant used mid-sentence | PASS |
| Decode content has no regression vs base | PASS (445/500 both) |
| Decode content at least baseline | PASS |
| Token reduction positive | PASS |

### Decode round-trip details

Sample: 500 unique texts, seed 42.

| Decoder | Content-ok (whitespace-insensitive) | Exact string match |
|---|---:|---:|
| Base tokenizer | 445/500 (89.0%) | 445/500 (89.0%) |
| Extended tokenizer | 445/500 (89.0%) | 438/500 (87.6%) |

- The baseline itself is not exact on all text: rare Unicode characters such
  as `…` normalize to `...`, and rare OOV characters become `<unk>`. There were
  **0 content regressions** from the extension.
- Strict exact decoding introduces **7 whitespace-only insertions / 500** from
  splitting a few longer forms, e.g. `deserve` → `des erve`, `ta'ee` →
  `ta'e e`, `baayyee` → `baayye e`, and punctuation spacing after a selected
  token (`አፕፕ.` → `አፕፕ .`). Content is unchanged in these cases. This is
  reported as a known limitation rather than hidden; downstream training uses
  token IDs, and content-level round-trip is preserved.
- This is expected for subword extension: a newly added whole-word token can
  match a prefix/stem of a longer inflected form (especially Oromo apostrophe
  forms and English compounds). The 150-lexeme cap and Play-only selection keep
  the effect small.

### Complex split examples

| Text | Base pieces | Extended pieces | Count |
|---|---:|---:|---:|
| `መተግበሪያ` | `▁መተግበሪያ` | unchanged | 1 → 1 |
| `የሚያስተካክሉት` | `▁የሚያስ\|ተካ\|ክሉ\|ት` | unchanged | 4 → 4 |
| `ወድጄዋለሁ` | `▁ወድ\|ጄ\|ዋለሁ` | `ወድጄዋለሁ` | 3 → 1 |
| `ተመችቶኛል` | `▁ተመ\|ች\|ቶ\|ኛል` | `ተመችቶኛል` | 4 → 1 |
| `ቴሌብር` | `▁ቴሌ\|ብር` | `ቴሌብር` | 2 → 1 |
| `በርቱ` | `▁በ\|ርቱ` | `በርቱ` | 2 → 1 |
| `አፕሊኬሽን` | `▁\|አፕሊኬሽ\|ን` | `አፕሊኬሽን` | 3 → 1 |
| `telebirr` | `▁tele\|bir\|r` | `telebirr` | 3 → 1 |
| `birr` | `▁bir\|r` | `birr` | 2 → 1 |
| `cbe` | `▁c\|be` | `cbe` | 2 → 1 |
| `baay'ee` | `▁baay\|'\|ee` | `baay'ee` | 3 → 1 |
| `bareedadha` | `▁baree\|da\|dha` | `bareedadha` | 3 → 1 |
| `walqunnamtii` | `▁wal\|qunnamtii` | unchanged | 2 → 2 |
| `fayyadamaa` | `▁fayyadamaa` | unchanged | 1 → 1 |
| `ቴሌብር አፑ ጥሩ ነው` | 6 pieces | 5 pieces (`<unk>` for `አ`) | 6 → 5 |

## 7. Before/After Token Counts

Measured on all 85,035 unique texts with the reloaded extended tokenizer:

| Slice | Rows | Before | After | Reduction | Reduction % |
|---|---:|---:|---:|---:|---:|
| Overall | 85,035 | 2,415,222 | 2,409,605 | 5,617 | 0.2326% |
| Play | 3,087 | 47,352 | 44,917 | 2,435 | 5.1423% |
| External | 81,948 | 2,367,870 | 2,364,688 | 3,182 | 0.1344% |
| `am` (all) | 64,756 | 1,954,529 | 1,951,550 | 2,979 | 0.1524% |
| `mixed` (all) | 365 | 9,321 | 8,957 | 364 | 3.9052% |
| `om` (all) | 19,914 | 451,372 | 449,098 | 2,274 | 0.5038% |
| Play `am` | 2,202 | 30,922 | 29,247 | 1,675 | 5.4169% |
| Play `mixed` | 365 | 9,321 | 8,957 | 364 | 3.9052% |
| Play `om` | 520 | 7,109 | 6,713 | 396 | 5.5704% |
| External `am` | 62,554 | 1,923,607 | 1,922,303 | 1,304 | 0.0678% |
| External `om` | 19,394 | 444,263 | 442,385 | 1,878 | 0.4227% |

Interpretation:
- The extension is meaningfully useful for the **Play domain** (about 5.1%
  fewer tokens; 5.4% on Play Amharic and 5.6% on Play Oromo).
- Overall corpus reduction is small because 96.2% of rows are external social
  / political / general tweets; the extension is intentionally domain-scoped
  rather than optimizing for external general vocabulary.
- External Oromo still improves by 0.42%; external Amharic by 0.07%. These are
  modest gains, not a claim of downstream model quality.

## 8. Limitations and Open Decisions

- **Exact decode is not guaranteed.** Content round-trip matches baseline;
  adding whole-word tokens can split longer forms/insert output spaces in 7/500
  sampled rows. This does not change content and is a known tokenizer-extension
  trade-off. Do not use `decode()` as a lossless text reconstruction pipeline.
- **Base `<unk>` quirk:** OOV characters encode as ID 3 while
  `tokenizer.unk_token_id` reports 4; both decode as `<unk>`. Preserve the base
  mapping and verify TASK 010 model config behavior.
- **8 reused plain tokens:** 8 of 300 entries were already base vocab tokens;
  they do not need new embedding rows. The remaining **292** new IDs do.
- **Agglutinative morphology remains:** 72,776 fragmented word types remain
  after extension; 150 lexemes cannot cover all Amharic/Oromo word forms. The
  extension is intentionally small and auditable.
- **Selection scope:** Play-only selection improves domain relevance but does
  not optimize external Twitter text and avoids external political/noise terms.
  If TASK 010/011 shows poor external coverage, a later independent revision
  can revisit selection with explicit domain quotas.
- **Pipeline stage boundary:** No `resize_token_embeddings`, MLM adaptation,
  classification heads, training, or Gradio was implemented. No annotation
  files were changed. The annotation labels are still `assistant_draft` /
  `pending_review` per record (approval is recorded in project docs), and
  external rows remain unlabeled for ABSA.
- **Review:** Approved by user on 2026-12-19 and committed with TASK 009.

## 9. Reproduction

From the project root with `.venv` activated/available:

```bash
.venv/bin/python scripts/t009_extend_tokenizer.py audit
.venv/bin/python scripts/t009_extend_tokenizer.py select
.venv/bin/python scripts/t009_extend_tokenizer.py extend
.venv/bin/python scripts/t009_extend_tokenizer.py validate
```

Config: `configs/t009_tokenizer.toml`. Deterministic seed for decode sampling:
42. The audit/selection/extend/validate sequence was executed end-to-end and
validation returned `passed: True`.

### Artifacts

- `configs/t009_tokenizer.toml`
- `scripts/t009_extend_tokenizer.py`
- `tokenizer/base_tokenizer_stats.json`
- `tokenizer/word_fragmentation.tsv`
- `tokenizer/extension_candidates.tsv`
- `tokenizer/extension_metadata.json`
- `tokenizer/afriberta_extended/tokenizer.json`
- `tokenizer/afriberta_extended/tokenizer_config.json`
- `docs/research/07_tokenizer.md` (this report)
- Updated `README.md`, `TASK.md`, `PROGRESS.md`, `requirements.txt`,
  `requirements.lock`

## 10. Recommended Next Task

After user review/approval and commit of TASK 009:

**TASK 010 — AfriBERTa embedding resize + bounded MLM adaptation**
- Load extended tokenizer (length 70,298) and AfriBERTa model.
- Resize embeddings to `len(tokenizer)`, initialize the 292 new rows sensibly
  (mean of existing embeddings or documented technique), keep old IDs aligned.
- Verify no-torch environment constraint before installing model dependencies;
  this is a new approval-gated environment change.
- Run a small CPU-friendly MLM adaptation on Play target + external corpus per
  instructor Stage 4, logging loss curves with TensorBoard/W&B; do not start
  ABSA head training until adaptation is reviewed.
