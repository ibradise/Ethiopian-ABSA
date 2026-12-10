# External Amharic/Afaan Oromoo Data — Acquisition Report

**Task:** TASK 005 (Phase 1, external data acquisition)
**Date:** 2026-12-07
**Script:** `scripts/t005_fetch_external.py` · **Config:** `configs/t005_external.toml`

## 1. Objective

Add curated Amharic and Afaan Oromoo benchmark data from EthioNLP and Hugging
Face to strengthen Stage 3 tokenizer training and Stage 4 MLM adaptation. This
data is **auxiliary**: it has no ABSA labels and is never merged into the domain
review dataset (`data/raw/play/`, `data/processed/play/reviews.jsonl`).

## 2. Source corrections found during implementation

Two problems in the earlier research were found and fixed:

1. **`masakhane/afrisenti` is broken for Oromo.** Its `orm` *train* split
   contains **English** tweets (11,763 rows, byte-identical statistics to the
   `eng` split). The `orm` dev/test splits are correct Oromo. The mirror also
   advertises CC-BY-NC-SA-2.0 while the official release is **CC BY 4.0**.
   → We switched to the official GitHub release, pinned to commit
   `5aec3cfcf87b59f885e98641f72e52182776429d`, and use only the valid splits.
2. **AfriSenti Oromo has no public train split.** Official total is **2,492**
   rows (dev 396 + test 2,096). The earlier "14,255 Oromo" figure was the
   English bug above. The TASK 001 report's 2,494 was correct.
3. **EthioSenti is not Tigrinya-only.** It has Amharic and Oromo subsets, but
   they are the *same tweets as AfriSenti*: all 11,963 usable rows duplicate
   AfriSenti after normalization. It contributes **0 net rows** and is kept only
   as an overlap check.

## 3. Sources (pinned)

| Dataset | Source | Revision | License | Task |
|---|---|---|---|---|
| AfriSenti | `afrisenti-semeval/afrisent-semeval-2023` (GitHub) | `5aec3cfc…29d` | CC BY 4.0 | 3-class sentiment |
| EthioSenti | `EthioNLP/EthioSenti` (HF) | `cd1caed9…a4d3` | MIT | 3-class sentiment |
| EthioEmo | `Tadesse/EthioEmo` (HF) | `6f348140…f205` | MIT | 6-label emotion |
| EthioHate | `EthioNLP/EthioHate` (HF) | `4d8e4daa…3da` | MIT | text only (labels ignored) |

Only Amharic (`am`) and Oromo (`om`) rows are retained; Tigrinya (`tig`) and
Somali (`som`) are discarded. EthioHate's inconsistent labels (`0/1/hate/non_hate`)
are not used; only `text` + `language` are kept.

## 4. Method

1. Download raw files at a pinned revision (no LFS/submodule indirection).
2. Verify columns and exact row counts; record SHA-256 for every file.
3. Map source language codes (`amh`→`am`, `orm`/`oro`→`om`) and drop others.
4. Normalize with the shared Stage 2 rules (`scripts/textnorm.py`): Fidel
   homophones, Ethiopic punctuation, Qubee case/repeats, URLs/mentions.
5. Drop noise (`empty_after_clean`, `no_letters`) and exact duplicate
   `normalized_text` within and across datasets (precedence:
   AfriSenti → EthioSenti → EthioEmo → EthioHate).
6. Write corpus, dropped log, stats, manifests, and checksums.

Raw payloads and the derived corpus are gitignored (size + redistribution
terms). Manifests, checksums, config, and script are tracked.

## 5. Results

| Dataset | Raw rows | In-target (am/om) | After noise | Kept after dedupe | Contribution |
|---|---:|---:|---:|---:|---:|
| AfriSenti | 11,972 | 11,972 | 11,963 | 11,611 | 11,611 |
| EthioSenti | 67,736 | 11,972 | 11,963 | 0 | 0 |
| EthioEmo | 11,652 | 11,652 | 11,652 | 11,609 | 11,609 |
| EthioHate | 65,077 | 65,077 | 65,050 | 58,754 | 58,754 |
| **Total** | **156,437** | **100,673** | **100,628** | **81,974** | **81,974** |

Final corpus: **81,974 rows — Amharic 62,576 · Oromo 19,398.**
By task: text 58,754 · sentiment 11,611 · emotion 11,609.
By split: train 52,615 · validation 9,137 · test 20,222.

### Dedupe / overlap

| Kept in | Removed from | Rows |
|---|---|---:|
| EthioHate | EthioHate (internal) | 5,688 |
| AfriSenti | EthioSenti | 11,963 |
| EthioEmo | EthioHate | 570 |
| AfriSenti | AfriSenti (internal) | 352 |
| EthioEmo | EthioEmo (internal) | 25 |
| AfriSenti | EthioHate | 38 |
| AfriSenti | EthioEmo | 18 |

Noise removals: 45 (`empty_after_clean`); duplicate removals: 18,654.

### Language sanity check

Stage 2's heuristic LID agrees with the declared language for the vast majority
of rows; residual disagreement is mostly `unknown` (short text) or `mixed`
(code-switching), e.g. AfriSenti Oromo: 2,035 `om`, 24 `mixed`, 61 `unknown`,
22 `en`. The heuristic is a baseline, not ground truth.

## 6. Examples (raw → normalized)

| Dataset | Raw | Normalized |
|---|---|---|
| AfriSenti (am) | `መቼ ነው የሚደገመው?` | `መቼ ነው የሚደገመው?` |
| AfriSenti (om) | `@user Boring, always fake tongueDhugaa dubbatanii, bakka namatti dhihe buluu wayya, jedha Oromoon.` | `boring, always fake tonguedhugaa dubbatanii, bakka namatti dhihe buluu wayya, jedha oromoon.` |
| EthioEmo (om) | `Omn ijaf gurrra ummmata cunqurfamtota baga gassseee waggga 8 nuuuf waaariii` | `omn ijaf gurra ummata cunqurfamtota baga gassee wagga 8 nuuf waarii` |
| EthioEmo (am) | `…ጉድጓዱ የተማሰ…።` | `…ጉድጋዱ የተማሰ….` |
| EthioHate (am) | `የካድሬ ነገር ከአለቃው የበለጠ እየረበሸን ካድሬ ማለት በቀቀን ማለት ነው` | unchanged (already normal) |
| EthioHate (om) | `waaqni araaramu` | `waaqni araaramu` |

## 7. Licensing and attribution

- **AfriSenti:** CC BY 4.0. Cite Muhammad et al. (2023), *AfriSenti: A Twitter
  Sentiment Analysis Benchmark for African Languages* (EMNLP 2023) and the
  SemEval-2023 Task 12 paper.
- **EthioSenti / EthioHate:** MIT (EthioNLP).
- **EthioEmo:** MIT. Cite Belay et al. (2025), *Evaluating the Capabilities of
  Large Language Models for Multi-label Emotion Understanding*.
- Redistribution: raw payloads and the derived corpus are not committed;
  regenerate with the command below. Attribution must accompany any published
  derived artifact.

## 8. Limitations

- **Domain mismatch:** tweets/social text, not banking/e-commerce reviews; no
  ABSA aspect labels.
- **No Oromo train split in AfriSenti;** Oromo remains the smaller class
  (19,398 vs 62,576 Amharic).
- **Cross-dataset leakage:** all sources are Twitter-derived; dedupe removes
  exact duplicates but not paraphrases. Keep `source_split` for grouped
  evaluation and never treat external test rows as an in-domain test set.
- **Offensive content:** EthioHate is a hate-speech corpus; it is used only as
  unsupervised text. Vocabulary learned from it may include slurs.
- **Language labels are source-declared**, not re-annotated; the heuristic LID
  check is indicative only.
- **Personal information:** raw tweets may contain usernames/handles; raw files
  stay local and untracked, and URLs/@mentions are stripped in `normalized_text`.

## 9. Reproduce

```bash
.venv/bin/python scripts/t005_fetch_external.py            # download + build
.venv/bin/python scripts/t005_fetch_external.py --verify    # checksums + counts
.venv/bin/python scripts/t005_fetch_external.py --refresh   # force re-download
```

Deterministic `external_fetch_run_id` for this run:
`8412692b-57e9-5b91-817b-8e79497421f4`.
Config SHA-256: `e6570ba12c66b5fcfd9d0b1c4e30c7c7649a0393e99a22f2159665efcb7f1df3`.

## 10. Files

- `scripts/t005_fetch_external.py`, `scripts/textnorm.py` (shared with Stage 2)
- `configs/t005_external.toml`
- `data/external/manifests/{afrisenti,ethiosenti,ethioemo,ethiohate}.json`
- `data/external/SHA256SUMS`, `data/external/README.md`
- `data/processed/external/corpus.jsonl` (gitignored)
- `data/processed/external/dropped.jsonl` (gitignored)
- `data/processed/external/stats.json` (gitignored)
