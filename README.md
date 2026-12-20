# Ethiopian ABSA — Aspect-Based Sentiment Analysis for Ethiopian E-Commerce & Banking

Group 08 NLP course project (2026). ABSA for **Amharic** and **Afaan Oromoo**
customer reviews of Ethiopian banking apps (Telebirr, CBE) and e-commerce platforms.

## Group 8 Members

| No. | Student Name | Student ID |
|---:|---|---|
| 1 | Ibrahim Muhaba | UGR/30700/15 |
| 2 | Hamza Kedir | UGR/30618/15 |
| 3 | Abdu Ahmed Mohammed | UGR/30024/15 |
| 4 | Yididiya Admasu | UGR/31407/15 |

## Documentation

- **[Full project report: `docs/final_report.md`](docs/final_report.md)** —
  end-to-end documentation: sources, processing, algorithms, tools, decisions,
  pretrained-vs-scratch choices, results, limitations, and planned stages.
- Stage reports: [`docs/research/`](docs/research/)
- Annotation guidelines and audit: [`docs/annotation/`](docs/annotation/)
- Task history and decisions: [`PROGRESS.md`](PROGRESS.md)

## Status

Current repository scope: data collection, cleaning/language ID, external
benchmarks, draft ABSA annotation, AfriBERTa tokenizer extension, and a
deterministic frozen ABSA train/validation/test split manifest.
Pretrained-model adaptation, classification heads, evaluation, and deployment
are **planned but not yet implemented**.

| Task | Description | Status |
|---|---|---|
| TASK 001 | Data source research & collection strategy | Completed |
| TASK 002 | Play Store language-verification probe | Completed |
| TASK 003 | Full raw Play Store collection (33,272 reviews) | Completed |
| TASK 004 | Normalization, cleaning & language ID | Completed |
| TASK 005 | External Amharic/Oromo benchmarks (EthioNLP/HF) | Completed |
| TASK 006 | Play Store domain expansion (41 apps total) | Completed |
| TASK 007 | Naming/order cleanup (scripts, configs, outputs, docs) | Completed |
| TASK 008 | ABSA draft annotation of 3,087 in-target Play reviews | Completed — approved |
| TASK 009 | AfriBERTa tokenizer audit + vocabulary extension | Completed — approved |
| TASK 010A | Deterministic ABSA train/validation/test split (3,087 reviews) | Implemented — awaiting review |
| Next stages | AfriBERTa resize/MLM, custom heads, evaluation, Gradio | Planned — not implemented |

## Project Structure

```
.
├── AGENTS.md              # project context and rules
├── TASK.md                # current task
├── PROGRESS.md            # completed tasks, decisions, limitations
├── README.md
├── requirements.txt       # direct dependencies
├── requirements.lock      # full pinned environment (pip freeze)
├── configs/
│   ├── t004_cleaning.toml # Stage 2 parameters, markers, seed
│   ├── t005_external.toml # pinned external datasets, revisions, filters
│   ├── t009_tokenizer.toml # AfriBERTa tokenizer audit/extension settings
│   └── t010a_split.toml   # ABSA split ratios/seed/version and checks
├── data/
│   ├── raw/               # immutable collected data (never edited)
│   │   ├── play/          # 58,659 reviews (41 apps) + manifest + SHA256SUMS
│   │   └── probe/         # TASK 002 probe evidence
│   ├── external/          # external benchmarks: manifests + SHA256SUMS tracked,
│   │                      # raw payloads gitignored
│   ├── processed/
│   │   ├── play/          # cleaned Play reviews + LID audit (tracked)
│   │   └── external/      # auxiliary am/om corpus (gitignored)
│   ├── annotation/        # TASK 008 pool + assistant_draft ABSA labels
│   └── splits/            # TASK 010A manifest + stats (test split frozen)
├── docs/
│   ├── final_report.md    # end-to-end project documentation and report
│   ├── research/          # reports numbered in task order (01_…08_)
│   └── annotation/        # guidelines + annotation report
├── tokenizer/             # TASK 009 audit, candidates, extended tokenizer
└── scripts/               # scripts numbered in task order (t002_…t010a_)
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

If `python3-venv` is missing (Debian/Ubuntu/WSL):

```bash
sudo apt install python3.12-venv
```

Fallback when pip is unavailable inside the venv:

```bash
python3 -m venv --without-pip .venv
curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
.venv/bin/python /tmp/get-pip.py
.venv/bin/pip install -r requirements.txt
```

## Running

### Stage 1 — collection (writes `data/raw/play/`)

```bash
.venv/bin/python scripts/t003_collect_play.py --max-per-variant 200000
```

Resumable and deduplicated; never modifies existing raw records. The Play API
returns a bounded pool (~18k for Telebirr), so deeper caps do not add data.

### Stage 2 — normalization, cleaning, language ID (writes `data/processed/play/`)

```bash
.venv/bin/python scripts/t004_build_processed.py
```

Verifies raw checksums, then writes `reviews.jsonl`, `dropped.jsonl`, `stats.json`.
The build is idempotent: same raw data + config → identical output.

Language identification is a documented **heuristic baseline** (rule-based), not a
state-of-the-art model; see the limitations and future-work note in
`docs/research/04_normalization.md`.

Optional language-ID audit:

```bash
.venv/bin/python scripts/t004_audit_language.py --make    # draw 300-row sample
.venv/bin/python scripts/t004_audit_language.py --score   # score after labeling
```

Raw data is never modified. Processed data can be deleted and rebuilt at any time.
Reports: `docs/research/03_collection.md`,
`docs/research/04_normalization.md`.

### Annotation — ABSA draft labels (writes `data/annotation/`)

```bash
.venv/bin/python scripts/t008_annotation_tools.py make-pool  # 3,087 in-target rows
.venv/bin/python scripts/t008_annotation_tools.py merge --batches <dir>
.venv/bin/python scripts/t008_annotation_tools.py validate   # schema + stats + TSV
```

Labels are `assistant_draft` / `pending_review`, **not ground truth**; review
before model training. Guidelines and audit: `docs/annotation/guidelines.md`,
`docs/annotation/annotation_report.md`. External benchmark rows are not
annotated for ABSA.

### Stage 1 (external) — Amharic/Oromo benchmark data (writes `data/external/`)

```bash
.venv/bin/python scripts/t005_fetch_external.py           # download + build corpus
.venv/bin/python scripts/t005_fetch_external.py --verify   # checksums and counts
```

Pinned to committed revisions (AfriSenti official GitHub; EthioSenti, EthioEmo,
EthioHate on Hugging Face). Only `am`/`om` rows are kept; raw payloads and the
derived corpus are gitignored. Output: ~82k normalized, deduplicated rows for
Stage 3/4. See `docs/research/05_external_data.md` and
`data/external/README.md`.

### Pre-modeling split — frozen ABSA train/validation/test (writes `data/splits/`)

```bash
.venv/bin/python scripts/t010a_make_split.py make
.venv/bin/python scripts/t010a_make_split.py validate
```

Splits the 3,087 annotated in-target Play reviews deterministically at
70/15/15 (2,161 train / 463 validation / 463 test; seed 42, `split_v1`),
stratified over language, aspect presence, aspects, and aspect–sentiment with
review-level and exact-text leakage guards. The test split is frozen for final
evaluation only. Details, tables, and limitations: `docs/research/08_split.md`
and `data/splits/split_stats.json`. The TASK 009 tokenizer was selected before
the split and is kept unchanged as a documented caveat.

### Stage 3 — AfriBERTa tokenizer audit & extension (writes `tokenizer/`)

```bash
.venv/bin/python scripts/t009_extend_tokenizer.py audit
.venv/bin/python scripts/t009_extend_tokenizer.py select
.venv/bin/python scripts/t009_extend_tokenizer.py extend
.venv/bin/python scripts/t009_extend_tokenizer.py validate
```

Pins the official AfriBERTa tokenizer (`castorini/afriberta_large`, revision
`231d92411ab8a99add67eda412ee948c74a4b179`, MIT) and extends it with 150
Play-domain Amharic/Oromo/code-switched lexemes. The saved extended tokenizer is
`tokenizer/afriberta_extended/` (base length 70,006 → extended 70,298; 292 new
IDs, 8 reused base IDs). Validation passed with no content-decode regression
versus baseline; overall token reduction is 0.23%, Play target reduction 5.14%.
Details, limitations, and exact numbers: `docs/research/07_tokenizer.md` and
`tokenizer/extension_metadata.json`. Model resizing/MLM is TASK 010 (not done
here).
