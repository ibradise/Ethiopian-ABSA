# External benchmark data (Amharic / Afaan Oromoo)

Downloaded by `scripts/t005_fetch_external.py` from pinned revisions. See
`docs/research/05_external_data.md` for the full report.

## Contents

| Dataset | Source | Revision | License | Task |
|---|---|---|---|---|
| AfriSenti | `afrisenti-semeval/afrisent-semeval-2023` | `5aec3cfcf87b59f885e98641f72e52182776429d` | CC BY 4.0 | sentiment |
| EthioSenti | `EthioNLP/EthioSenti` | `cd1caed9b4d0c0089145bfdb18ca4919f4a9a4d3` | MIT | sentiment |
| EthioEmo | `Tadesse/EthioEmo` | `6f3481401e01cdf421d12f9105146aea806ef205` | MIT | emotion |
| EthioHate | `EthioNLP/EthioHate` | `4d8e4daaf67b9ec2efb251fc99794fd3f97cc3da` | MIT | text only |

Only Amharic (`am`) and Oromo (`om`) rows are used.

## Layout

- `manifests/<slug>.json` — tracked: revision, license, per-file counts and SHA-256.
- `SHA256SUMS` — tracked: checksums of the raw downloads.
- `raw/<slug>/<config>/<split>.<ext>` — **gitignored** raw payloads.
- `data/processed/external/corpus.jsonl` — **gitignored** normalized, deduplicated corpus.
- `data/processed/external/dropped.jsonl`, `data/processed/external/stats.json` — **gitignored**.

## Rebuild

```bash
.venv/bin/python scripts/t005_fetch_external.py
.venv/bin/python scripts/t005_fetch_external.py --verify
```

## Attribution

- AfriSenti: Muhammad et al. (2023), EMNLP 2023; SemEval-2023 Task 12.
- EthioEmo: Belay et al. (2025).
- EthioSenti / EthioHate: EthioNLP (MIT).

Raw data and the derived corpus are not redistributed in this repository.
