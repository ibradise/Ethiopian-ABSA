# Ethiopian ABSA — Aspect-Based Sentiment Analysis for Ethiopian E-Commerce & Banking

Natural Language Processing project (2026). ABSA for **Amharic** and **Afaan Oromoo**
customer reviews of Ethiopian banking apps (Telebirr, CBE) and e-commerce platforms.

## Status

Phase 1 — Data Preparation. Stages 1–3 (Data Collection, Normalization & Cleaning,
Tokenization) are the current submission scope.

| Task | Description | Status |
|---|---|---|
| TASK 001 | Data source research & collection strategy | Completed |
| TASK 002 | Play Store language-verification probe | Completed |

## Project Structure

```
.
├── AGENTS.md              # project context and rules
├── TASK.md                # current task
├── PROGRESS.md            # completed tasks, decisions, limitations
├── requirements.txt
├── data/
│   └── raw/               # immutable collected data (probe output so far)
├── docs/
│   └── research/          # research reports
└── scripts/               # collection and processing scripts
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

```bash
.venv/bin/python scripts/probe_play_reviews.py
```

Probe output is written to `data/raw/probe/` as JSONL plus summary files.
Raw data is never modified or overwritten.
