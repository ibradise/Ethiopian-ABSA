# Stage 4 — AfriBERTa MLM Adaptation (TASK 011, Step 7)

**Date:** 2026-12-23
**Status:** Completed — awaiting user review
**Depends on:** TASK 010 resized checkpoint; TASK 010A frozen split
**Route:** Full-pool one-epoch masked-language-modeling (MLM) adaptation on Play
`train` reviews plus deterministic auxiliary Amharic/Oromo text, evaluated and
selected only on Play `validation`. No ABSA heads, test-set evaluation, or
deployment.

## Summary

- Started from the TASK 010 `XLMRobertaForMaskedLM` checkpoint at
  `models/afriberta_extended_resized/` with vocab size **70,298**.
- Built the MLM training pool from **2,161 Play `train`** reviews plus a
  deterministic seed-42 external sample of **4,000 texts** (2,000 `am`,
  2,000 `om`), for **6,161** training texts.
- Used exactly the **463 Play `validation`** reviews for evaluation and
  checkpoint selection. **Zero** frozen `test` rows were loaded for training
  or validation.
- Saved identical fixed validation masks for seeds **42, 43, 44** and used the
  same masks before and after training.
- Ran **771 optimizer steps** for one full epoch over all **6,161 texts**
  (effective batch size 8; the final batch is partial) on CPU in
  **2,978.18 seconds** (49 min 38 s).
- Validation mean loss improved from **5.321945** to **4.496408**
  (**-0.825538**, **-15.512%**; perplexity **204.78 → 89.69**).
  All three masking seeds improved.
- Best validation checkpoint was at **step 771**. The selected model was saved
  at `models/afriberta_mlm_adapted/` and reloaded for a finite CPU smoke test
  with logits shape **`[3, 11, 70,298]`** and reload max-abs difference
  **`0.0`**.
- `validate` passed **81/81 checks**; no protected input files changed during
  the run.
- The earlier 50-step, 400-example development pilot is superseded by this
  full-epoch run and archived locally at
  `models/afriberta_mlm_adapted_pilot50/` and `runs/t011_mlm_pilot50/`
  (both gitignored).

## Scope Boundaries

TASK 011 is an MLM-only experiment. It does **not** train ABSA heads, compute
ABSA metrics, access the frozen test split, or build Gradio. The external sample
is used only as unlabeled adaptation text and is never treated as ABSA-labeled
data.

Protected inputs were not modified: `data/raw/`, `data/processed/`,
`data/annotation/`, `data/splits/`, `tokenizer/`, and
`models/afriberta_extended_resized/`.

## Environment

| Component | Version / value |
|---|---|
| Python | 3.12.3 |
| PyTorch | `torch==2.16.0+cpu` |
| Transformers | `transformers==5.27.1` |
| Tokenizers | `tokenizers==0.23.3` |
| Accelerate | `accelerate==1.16.0` |
| TensorBoard | `tensorboard==2.22.0` |
| Safetensors | `safetensors==0.8.0` |
| Device / dtype | CPU / `float32` |
| Threads | 6 intra-op; 12 inter-op |

`accelerate==1.16.0` and `tensorboard==2.22.0` were added as direct
dependencies in `requirements.txt` and pinned in `requirements.lock`.
`runs/` was added to `.gitignore`.

## Model and Data Contract

- Source model: `castorini/afriberta_large`, revision
  `231d92411ab8a99add67eda412ee948c74a4b179` (MIT), loaded locally from
  `models/afriberta_extended_resized/`.
- Model class: `XLMRobertaForMaskedLM`; **125,927,066 parameters**;
  `torch.float32`.
- Tokenizer length / vocab size: **70,298**; config vocab size: **70,298**.
- Source `model.safetensors` SHA-256:
  `b896f50143c746e2c6bab3e35f26989ec9a09c1a958f26ecddc1f5d877d011c1`.
- Source `tokenizer.json` SHA-256:
  `3bca2ae75fb1b3aec88119b25332ba0287f76c7363e7cf00277040748ca8f7e5`.
- Source resized checkpoint was verified unchanged after the run.

## Data Selection and Leakage Guards

### Play Store split inputs

| Split | Rows | Use |
|---|---:|---|
| `train` | 2,161 | MLM training text |
| `validation` | 463 | Baseline, periodic evaluation, checkpoint selection |
| `test` | 463 | **Not loaded for training or validation** |

### External auxiliary sample

| Step | `am` | `om` | Total |
|---|---:|---:|---:|
| Clean external corpus | 62,576 | 19,398 | 81,974 |
| Rows exactly overlapping Play text (excluded) | 26 total | 26 total | 26 |
| Eligible after guards | 62,554 | 19,394 | 81,948 |
| Selected (seed 42, deterministic hash ranking) | 2,000 | 2,000 | 4,000 |

The 26 excluded external rows comprised 19 Play-train overlaps, 4
Play-validation overlaps, and 3 Play-test overlaps. Selection ranked eligible
candidates by SHA-256 of `seed:language:record_id:text_sha256`, with independent
quotas per language.

Selected external rows came from:
- EthioNLP/EthioHate (`text`): 2,676
- Tadesse/EthioEmo (`emotion`): 798
- afrisenti-semeval/afrisent-semeval-2023 (`sentiment`): 526

Selected external hashes:
- IDs SHA-256: `f41905ba7fb455195efd945065c30436983750114225ebce9ca7a3d170ab52c4`
- Text hashes SHA-256: `ae75bcd4e81d4c8c9b08963cb205b911fc7c61ab12c7ad95e6e3a03ae88332e5`
- Sample SHA-256: `45d4b6ee749374e8fffc2ba932649f91581be397036a531f809ef9e6dd2883cf`

### Leakage checks

All recorded guards passed:
- Split IDs and exact normalized-text hashes are pairwise disjoint.
- `test_rows_in_train_dataset = 0`; `test_rows_in_validation_dataset = 0`.
- Test text hashes in train examples = 0; in validation examples = 0.
- Selected external overlap with Play train / validation / test = 0.
- `test_rows_used_for_training_or_validation = 0`; test hashes were used for
  leakage checking only.
- Selected external texts have 4,000 unique text hashes.

Play split hashes:
- Train IDs SHA-256: `0d9147095af590eb5c8383f5cad5336655570ab59a4cef67b7d41ed4b3696f17`
- Validation IDs SHA-256: `d228b7a0e82bf4bb70c454c9688d0039c9b1ffa8e0662fb6656d2ced1486bd76`
- Test IDs SHA-256: `f1df63b31130d941066a8449f741a66a483d1044b1286d1f48837a2798c5378b`

## Tokenization and Fixed Validation Masks

Tokenization used the matching extended tokenizer, truncation/padding disabled
during preprocessing, and `max_length=128` with special tokens added.

| Split | Examples | Mean tokens | Max untruncated | Truncated examples |
|---|---:|---:|---:|---:|
| Training pool | 6,161 | 24.23 | 565 | 27 |
| Validation | 463 | 15.30 | 144 | 4 |

Validation examples were ordered deterministically by token length then
review ID and batched at size 8. `DataCollatorForLanguageModeling` generated
masks with `mlm_probability=0.15` and seeds 42, 43, and 44. The exact mask
tensors were saved once and reused for baseline, periodic evaluation, and
post-adaptation evaluation.

| Mask seed | Masked tokens | Masked fraction of non-pad tokens | Batches | Empty-mask batches | SHA-256 |
|---:|---:|---:|---:|---:|---|
| 42 | 921 | 12.999% | 58 | 1 | `07b3d406f02770f873e3ac331f57432dfdbe9c33203c03522afd295337220865` |
| 43 | 959 | 13.536% | 58 | 1 | `81878655034972d3a6e029e737fa6093a9b9836bab41e995cb2cf1beb6bfa724` |
| 44 | 906 | 12.788% | 58 | 0 | `6a2697636073e47de425993735aa43d0c0737c16bd6551e819c1bb214ac12fcc` |

Combined mask digest:
`e999a5d60c8a6d3cf4f3c5be2f4fe259d46467fbb7095f95005b5b9dbf9c1927`
(`fixed_validation_masks.pt` SHA-256
`5947bfb0ae0282796bed7d5d490ca58138d13c3ebce609567a0c39fbbe5ff2b8`).

One empty-mask batch occurred for seeds 42 and 43; those batches contain no
labels and are skipped in loss aggregation. The validation metrics still use
the same 463 review sequences and all non-empty masked tokens.

## Training Configuration and Actual Run

| Setting | Value |
|---|---:|
| Max steps | 771 |
| Actual optimizer steps | 771 |
| Expected steps per epoch at batch 8 | 771 |
| Per-device train batch size | 4 |
| Gradient accumulation steps | 2 |
| Effective batch size | 8 examples/step |
| Examples processed | 6,161 of 6,161 (100%; 1.0 epoch) |
| Non-padding tokens seen | 149,252 |
| Max sequence length | 128 |
| Peak learning rate | `5e-5`, linear schedule |
| Warmup | 77 steps (`warmup_ratio=0.1`) |
| Optimizer | AdamW (`adamw_torch`) |
| Weight decay | 0.0 |
| Max gradient norm | 1.0 |
| Seeds | 42 (training/data); train mask seed 42 |
| Evaluation / save cadence | every 257 steps (3 evaluations) |
| Training runtime | 2,978.18 s (49 min 38 s) |
| Training loss (mean over 771 logged steps) | 4.509864 |

The full 6,161-text pool was traversed once: `ceil(6,161 / 8) = 771` optimizer
steps, where 770 full optimizer steps process 8 examples each and the final
step contains the one remaining example as a partial accumulation batch. The run reports `examples_processed = 6,161`,
`pool_fraction_processed = 1.0`, and `epochs_completed = 1.0`; checkpoint
selection used mean fixed-mask validation loss over seeds 42, 43, 44 only.

TensorBoard logged 771 `train/loss` values and 3 `eval/loss` values.
Step-level training loss fluctuates because short batches contain few masked
tokens; validation loss decreases monotonically:

| Step | Validation loss | Validation perplexity |
|---:|---:|---:|
| Baseline | 5.321945 | 204.781895 |
| 257 | 4.741997 | 114.663010 |
| 514 | 4.572184 | 96.755148 |
| 771 | 4.496408 | 89.694360 |

Mean training loss over all 771 logged steps was 4.5099; the last-10-step mean
was 4.6914, and logged step losses ranged from 1.6839 to 10.3195. Evaluation
events occurred at steps 257, 514, and 771; step 771 was selected as the best
validation checkpoint.

### Transformers compatibility notes

The installed `transformers==5.27.1` stack required several compatibility
handlings, all recorded in the script:
- `TrainingArguments` has no `logging_dir`; `TENSORBOARD_LOGGING_DIR` is set for
  TensorBoard output.
- `TrainingArguments` has no `warmup_ratio`; the script converts the configured
  ratio to `warmup_steps = round(max_steps * warmup_ratio) = 77`.
- `Trainer` requires `accelerate>=1.1.0` for CPU training; `accelerate==1.16.0`
  is installed and pinned.
- `Trainer` requires an `eval_dataset` when `eval_strategy="steps"`; a
  validation `ListDataset` is supplied, while evaluation itself uses the
  precomputed fixed masks through `FixedMaskTrainer.evaluate`.
- Custom evaluation calls `Trainer.log` so evaluation metrics are written to
  TensorBoard; duplicate evaluation at the same step is suppressed.
- With gradient accumulation in this Transformers version,
  `XLMRobertaForMaskedLM` accepts `**kwargs` but ignores `num_items_in_batch`;
  `Trainer` then skips division by gradient-accumulation steps, which doubled
  gradient scale and logged training loss. `FixedMaskTrainer.training_step`
  forces `num_items_in_batch=None`, restoring standard gradient-accumulation
  averaging and correct logged training loss. The run reported here uses that
  fix.
- Loading the tied XLM-R LM head can emit a warning about missing
  `lm_head.decoder.weight` / `lm_head.decoder.bias`; smoke reload matched the
  in-memory model exactly.

## Baseline vs. Post-Adaptation Validation Results

Identical validation inputs and identical fixed masks were verified by digest
for baseline and post-adaptation evaluation.

| Mask seed | Baseline loss | Adapted loss | Delta loss | Baseline PPL | Adapted PPL |
|---:|---:|---:|---:|---:|---:|
| 42 | 5.407022 | 4.558700 | -0.848322 | 222.97 | 95.46 |
| 43 | 5.200497 | 4.403842 | -0.796655 | 181.36 | 81.76 |
| 44 | 5.358317 | 4.526681 | -0.831636 | 212.37 | 92.45 |
| **Mean** | **5.321945** | **4.496408** | **-0.825538** | **204.78** | **89.69** |

- Relative mean loss change: **-15.512%**.
- Mean perplexity change: **204.78 → 89.69** (-115.09).
- All three fixed-mask seeds improved.
- This is a language-modeling result only, **not** evidence of ABSA aspect or
  sentiment accuracy.

## Saved Checkpoint

Selected output: `models/afriberta_mlm_adapted/` (local, gitignored; selected
from `runs/t011_mlm/checkpoints/checkpoint-771`).

| File | Bytes | SHA-256 |
|---|---:|---|
| `config.json` | 782 | `437f9e2703d4fec5f1cd507aa5c116a2de531392ef7c59faec0d31e3a4e67afe` |
| `model.safetensors` | 503,728,584 | `91bb995f17b6ff79c35a883ce6ff8eba678b9445069185fc274b2127858ff771` |
| `tokenizer.json` | 5,032,426 | `d6e52d176e1ad679f8b4f8190371e51140ec2b308d46ed29f7345b3f33c2db1f` |
| `tokenizer_config.json` | 642 | `1eb5b28bc46af2a79bb4b7e6a70905a58079cc104c15f739f10d68029fdacfd5` |
| **Checkpoint files total** | **508,762,434** | |

The checkpoint directory including `mlm_report.json` totals **508,856,841**
bytes. Smoke test: three texts (two Amharic, one Afan Oromoo) produced finite
logits with shape `[3, 11, 70,298]`; reloaded weights/logits matched the
in-memory model with `max_abs_diff = 0.0`; config vocab, tokenizer vocab, and
output vocab dimension are all **70,298**.

## TensorBoard and Run Artifacts

TensorBoard directory: `runs/t011_mlm/tensorboard/` (local, gitignored).
Event file: `events.out.tfevents.1798050170.DESKTOP-G8M125H.971192.0`
(315,479 bytes; SHA-256
`e08e619c79a28126657b9e7829f7de7dd1ddd66be6d823d17802bc8cef9394c1`).

Logged scalar tags include `train/loss`, `train/train_loss`,
`train/learning_rate`, `train/grad_norm`, `train/epoch`,
`train/num_input_tokens_seen`, and `eval/loss`, `eval/perplexity`.
Training scalars cover 771 steps; evaluation events occur at steps 257, 514,
and 771.

Key local artifacts:
- `models/afriberta_mlm_adapted/mlm_report.json` — SHA-256
  `710b1d00f2c234774c2ad5551b7ba1a12c7ce3b1e7b4c76a99280a7771a146df`
- `runs/t011_mlm/baseline_metrics.json` — SHA-256
  `71c0cc77bdb1496056ae4a689f9239d957fe19f4d7caa5a3beafa12d9da6515a`
- `runs/t011_mlm/post_adaptation_metrics.json` — SHA-256
  `13e75e70447687100573922deb66f55b641c4b94172be68415cbd973904d1541`
- `runs/t011_mlm/fixed_validation_masks.pt` — SHA-256
  `5947bfb0ae0282796bed7d5d490ca58138d13c3ebce609567a0c39fbbe5ff2b8`
- `runs/t011_mlm/fixed_validation_masks_manifest.json` — SHA-256
  `82a26de8f98f48f4e8e84d0987d3b8870d4de231ef88b745abe710e850cd2b0b`
- `runs/t011_mlm/trainer_log_history.json` — SHA-256
  `efc2f654fef12b2964c911794f998db9e6d6b17bc3468d7782244df711d44a46`
- `runs/t011_mlm/external_sample.jsonl`, `data_manifest.json`,
  `eval_details.json`, and checkpoints `checkpoint-257`, `checkpoint-514`,
  and `checkpoint-771` are local under `runs/t011_mlm/`.
- The 50-step pilot is archived locally under `runs/t011_mlm_pilot50/` and
  `models/afriberta_mlm_adapted_pilot50/`.

Reproduction commands:

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/t011_mlm_adapt.py run \
  --config configs/t011_mlm_adaptation.toml
.venv/bin/python scripts/t011_mlm_adapt.py validate \
  --config configs/t011_mlm_adaptation.toml
.venv/bin/tensorboard --logdir runs/t011_mlm/tensorboard
```

`run` refuses to overwrite existing `models/afriberta_mlm_adapted/` or
`runs/t011_mlm/` unless `--overwrite` is passed.

## Validation

- `py_compile` passed for `scripts/t011_mlm_adapt.py`.
- `validate` passed all **81/81 checks** with no failures, including data
  counts, external-sample hashes, mask digest reuse, baseline/post metrics,
  full-pool coverage (6,161 examples, 1.0 epoch), TensorBoard event presence,
  checkpoint file hashes, smoke-test shape, and unchanged protected inputs.
- `inputs_unchanged_during_run = true`.
- `test_rows_used_for_training_or_validation = 0`.

## Limitations and Risks

- This is a single-pass CPU MLM experiment over the full 6,161-text pool (one
  epoch); it is not a hyperparameter search or multi-epoch tuning run.
- Validation is only 463 Play reviews with three deterministic mask seeds;
  results could shift with more seeds or a different validation set.
- The external sample is auxiliary social/benchmark text from EthioHate,
  EthioEmo, and AfriSenti, not domain ABSA reviews; it may introduce domain
  mismatch.
- Sequences are truncated at 128 tokens (27 training texts and 4 validation
  texts exceed that limit).
- Masked-token counts per training batch are small, so step-level training
  loss is noisy; the validation curve is the primary comparison.
- One empty-mask validation batch exists for seeds 42 and 43 and contributes no
  loss; the fixed masks remain identical across baseline and adaptation.
- The TASK 009 tokenizer extension was selected before the split; that mild
  transductive caveat remains for later test-set interpretation.
- MLM validation improvement does not establish ABSA classification quality.
  Labels remain draft and the test split remains frozen.
- The selected checkpoint and run artifacts are local and gitignored; only the
  script, config, report, and pinned metadata are intended for version control.

## Next Recommended Task

Propose **custom ABSA aspect/sentiment heads** on top of the adapted checkpoint,
trained on the 2,161 Play `train` reviews and selected on the 463 Play
`validation` reviews. Review the draft annotations with native speakers where
possible, and keep the 463 `test` reviews untouched until final evaluation.
