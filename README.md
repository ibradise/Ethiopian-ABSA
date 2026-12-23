# Ethiopian ABSA — Aspect-Based Sentiment Analysis for Ethiopian E-Commerce & Banking

Natural Language Processing project (2026). ABSA for **Amharic** and **Afaan Oromoo**
customer reviews of Ethiopian banking apps (Telebirr, CBE) and e-commerce platforms.

**Author:** Ibrahim Muhaba

## Documentation

- **[Full project report: `docs/final_report.md`](docs/final_report.md)** —
  end-to-end documentation: sources, processing, algorithms, tools, decisions,
  pretrained-vs-scratch choices, results, limitations, and planned stages.
- Stage reports: [`docs/research/`](docs/research/)
- Annotation guidelines and audit: [`docs/annotation/`](docs/annotation/)
- Task history and decisions: [`PROGRESS.md`](PROGRESS.md)

## Status

Current repository scope: data collection, cleaning/language ID, external
benchmarks, draft ABSA annotation, AfriBERTa tokenizer extension, a
deterministic frozen ABSA train/validation/test split manifest, an
embedding-resized AfriBERTa checkpoint, a full-pool one-epoch MLM-adapted
checkpoint, custom ABSA aspect/sentiment heads evaluated on draft labels using
the validation split, and a **single-student audit of 60 test reviews** (not a
native-speaker gold set). Frozen-test evaluation, remaining label cleanup, and
deployment remain **planned but not yet implemented**.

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
| TASK 010A | Deterministic ABSA train/validation/test split (3,087 reviews) | Completed — committed |
| TASK 010 | AfriBERTa embedding resize to 70,298 tokens (Step 6) | Completed — committed |
| TASK 011 | Full-pool one-epoch AfriBERTa MLM adaptation (Step 7) | Completed — awaiting review |
| TASK 012 | Custom ABSA aspect/per-aspect sentiment heads (Step 8) | Completed — awaiting review |
| TASK 013 | Single-student audit of 60 test labels (`student_01`) | Completed — awaiting review |
| Next stages | Evaluation on audited/frozen test, remaining label cleanup, Gradio | Planned — not implemented |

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
│   ├── t010_embedding_resize.toml # Resize model/tokenizer/output contract
│   ├── t010a_split.toml   # ABSA split ratios/seed/version and checks
│   ├── t011_mlm_adaptation.toml # MLM data selection, masks, training budget
│   ├── t012_absa_heads.toml # ABSA custom heads, data contract, training/reporting
│   └── t013_test_audit.toml # Test-audit sample contract, hashes, outputs
├── data/
│   ├── raw/               # immutable collected data (never edited)
│   │   ├── play/          # 58,659 reviews (41 apps) + manifest + SHA256SUMS
│   │   └── probe/         # TASK 002 probe evidence
│   ├── external/          # external benchmarks: manifests + SHA256SUMS tracked,
│   │                      # raw payloads gitignored
│   ├── processed/
│   │   ├── play/          # cleaned Play reviews + LID audit (tracked)
│   │   └── external/      # auxiliary am/om corpus (gitignored)
│   ├── annotation/        # TASK 008 pool/labels + TASK 013 test audit
│   └── splits/            # TASK 010A manifest + stats (test split frozen)
├── docs/
│   ├── final_report.md    # end-to-end project documentation and report
│   ├── research/          # reports numbered in task order (01_…12_)
│   └── annotation/        # guidelines, annotation report, test-audit protocol
├── models/                # local gitignored checkpoints (resized, MLM, ABSA heads)
├── runs/                  # local gitignored TensorBoard events and run artifacts
├── tokenizer/             # TASK 009 audit, candidates, extended tokenizer
└── scripts/               # scripts numbered in task order (t002_…t013)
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

### Test label audit — TASK 013 (writes `data/annotation/audit/`)

A single student (`student_01`) reviewed a deterministic 60-review sample of
the frozen `test` split: 42 mandatory low-confidence/rare-aspect cases plus 18
no-aspect reviews (45 `am` / 8 `om` / 7 `mixed`). This is a **single-student
audit**, not native-speaker gold; the sample is hard-case enriched, 6 rows are
`unsure`, and 403 test reviews remain un-audited draft labels.

```bash
.venv/bin/python scripts/t013_test_audit.py prepare
.venv/bin/python scripts/t013_test_audit.py validate-response
.venv/bin/python scripts/t013_test_audit.py build
.venv/bin/python scripts/t013_test_audit.py check
```

Decisions: **29 approved / 25 corrected / 6 unsure**; **54 verified** for
metrics. Draft aspect rows changed from 56 to 75. Built artifacts include the
reviewed subset, changelog, statistics, and integrity manifest. A notable
caveat is the large increase in `product_quality` (2 → 15, including 9
additions on core no-aspect rows), preserved as recorded but flagged for later
guideline/taxonomy review. Protocol and results:
`docs/annotation/test_audit_protocol.md` and
`docs/research/12_test_audit.md`.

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
`tokenizer/extension_metadata.json`.

### Step 6 — AfriBERTa embedding resize (writes `models/afriberta_extended_resized/`)

```bash
.venv/bin/python scripts/t010_resize_embeddings.py resize
.venv/bin/python scripts/t010_resize_embeddings.py validate
```

Loads `castorini/afriberta_large` (pinned revision) as
`XLMRobertaForMaskedLM`, resizes input/output embeddings from `70,006 × 768`
to `70,298 × 768`, preserves old token rows, initializes the 292 new rows with
the mean of existing rows, and saves a reloadable safetensors checkpoint.
Validation passed with finite CPU logits of shape `[3, 11, 70,298]` and
`0.0` reload max-abs difference. The checkpoint is local/gitignored (~485 MiB);
MLM adaptation and heads are not included. Details:
`docs/research/09_embedding_resize.md` and
`models/afriberta_extended_resized/resize_report.json`.

### Step 7 — full-pool one-epoch AfriBERTa MLM adaptation (writes `models/afriberta_mlm_adapted/`)

```bash
.venv/bin/python scripts/t011_mlm_adapt.py run \
  --config configs/t011_mlm_adaptation.toml
.venv/bin/python scripts/t011_mlm_adapt.py validate \
  --config configs/t011_mlm_adaptation.toml
.venv/bin/tensorboard --logdir runs/t011_mlm/tensorboard
```

Runs a CPU masked-language-modeling epoch from the resized checkpoint using all
2,161 Play `train` reviews plus a deterministic 4,000-text external sample
(2,000 `am`, 2,000 `om`); evaluates on the 463 Play `validation` reviews with
fixed masks (seeds 42/43/44); never uses the frozen test split. `run` refuses
to overwrite existing outputs unless `--overwrite` is given. The 771-step run
covered all 6,161 texts once in 2,978.18 s (49 min 38 s); validation mean loss
improved from `5.321945` (perplexity `204.78`) to `4.496408` (perplexity
`89.69`; `-15.512%`) on all three seeds. The selected step-771 checkpoint is
local/gitignored; the earlier 50-step pilot is archived locally. TensorBoard
events and run artifacts are under `runs/t011_mlm/` (local/gitignored).
Details: `docs/research/10_mlm_adaptation.md` and
`models/afriberta_mlm_adapted/mlm_report.json`.

### Step 8 — custom ABSA aspect/sentiment heads (writes `models/t012_absa_heads/`)

```bash
.venv/bin/python scripts/t012_absa_heads.py run \
  --config configs/t012_absa_heads.toml
.venv/bin/python scripts/t012_absa_heads.py validate \
  --config configs/t012_absa_heads.toml
.venv/bin/tensorboard --logdir runs/t012_absa/tensorboard
```

Trains custom PyTorch attention-mask-mean-pooled aspect (10 sigmoid) and
per-aspect sentiment (`10 × 3`) heads on the TASK 011 adapted checkpoint,
using only the 2,161 Play `train` reviews for training and the 463 Play
`validation` reviews for selection/reporting; the frozen test split is never
loaded. Full fine-tuning ran 4 epochs before early stopping (best epoch 2,
2,462.38 s training; 2,494.86 s total). Best validation results with draft
labels at default threshold 0.5: aspect macro F1 `0.3331` / micro F1 `0.4253`;
gold-aspect-conditioned sentiment macro F1 `0.7395` / accuracy `0.8346`;
end-to-end pair macro F1 `0.2020`. Tuned thresholds raise aspect macro F1 to
`0.4014` and pair macro F1 to `0.2292`, but are optimistic because they were
tuned on the same validation split. `validate` passed all 174 checks; checkpoint
and TensorBoard artifacts are local/gitignored under `models/t012_absa_heads/`
and `runs/t012_absa/`. Details: `docs/research/11_absa_heads.md`. TASK 013 adds
a single-student audit of 60 test labels above; final evaluation on the audited
subset/frozen test, remaining label cleanup, and Gradio deployment remain
planned.
