# 14 — Local Gradio ABSA Demonstration (TASK 015, Step 10)

## 1. Objective and scope

Provide a local interactive demo of the existing TASK 012 custom ABSA model:

- show raw input and the project's normalized text side by side;
- inspect subword tokenizer pieces and IDs for complex Amharic/Oromo words;
- show default-threshold and validation-tuned predicted aspects with sentiment;
- show all aspect probabilities and per-aspect sentiment probabilities;
- show a concise research-prototype notice pointing to the project report for
  evaluation methodology and label scope.

The app performs local CPU inference only. It does not call a remote API, does
not fetch data, does not retrain, and does not modify any model or dataset.
TASK 014 remains cancelled and has no artifacts used here.

## 2. Implementation

- Script: `scripts/t015_gradio_app.py`, commands:
  - `serve`: launch the Gradio UI.
  - `smoke`: run selected UI/pipeline tests and write a local JSON report.
- Config: `configs/t015_final_eval_demo.toml` (SHA-256
  `fa7e77e41cab4834884e848a93cf65b7e5b3da763e76428ce2e2f5230d66b94f`),
  2,842 bytes. It pins the TASK 012 checkpoint, tokenizer, label map,
  thresholds, expected counts, and example inputs.
- Model: TASK 012 `AbsaModel` checkpoint
  `models/t012_absa_heads/model.safetensors` (SHA-256
  `a3448dcd60700a47a76cb7808b521a02fa7603f003e08edef06ee2cc49ee058e`);
  vocab 70,298, 10 aspects, 3 sentiments, max length 128.
- Reuses TASK 004 normalization and the model/tokenizer paths defined in
  `scripts/t015_final_eval.py`; the demo does not alter evaluation outputs.
- UI content:
  - Input textbox with three configured examples (Amharic, Afaan Oromoo,
    mixed English).
  - Raw text and normalized text panels.
  - Tokenizer panel showing the full model-input token sequence (pieces and
    IDs) plus selected long/complex-word split views.
  - Default (all 0.5) aspect/sentiment predictions.
  - Validation-tuned aspect/sentiment predictions and the exact per-aspect
    thresholds.
  - All 10 aspect probabilities, plus per-aspect positive/negative/neutral
    probabilities for predicted (or all) aspects.
  - Visible footer: a concise research-prototype notice stating that
    predictions come from the saved TASK 012 model and pointing to the project
    report for evaluation methodology. Detailed label-audit and scope facts
    remain in `docs/research/13_final_evaluation.md` and
    `docs/final_report.md`.
- Robustness:
  - Empty/whitespace-only input shows a user-facing prompt instead of running
    inference.
  - Missing/all-unknown input is handled without crashing.
  - Inference/tokenizer exceptions are caught and displayed as an error panel.
  - Long input is truncated to 128 model tokens and the UI states the
    untruncated and truncated token counts/flag.
  - No external network access is required for inference or serving.

## 3. Local launch and validation commands

```bash
# Launch the local UI (default http://127.0.0.1:7860)
.venv/bin/python scripts/t015_gradio_app.py serve \
  --config configs/t015_final_eval_demo.toml

# Optional bind/port override
.venv/bin/python scripts/t015_gradio_app.py serve \
  --config configs/t015_final_eval_demo.toml --host 127.0.0.1 --port 7860

# Run smoke checks and write reports/gradio_smoke.json
.venv/bin/python scripts/t015_gradio_app.py smoke \
  --config configs/t015_final_eval_demo.toml \
  --output runs/t015_final_eval/gradio_smoke.json

# Syntax check
.venv/bin/python -m py_compile \
  scripts/t015_final_eval.py scripts/t015_gradio_app.py
```

The server binds to loopback only by default, does not enable Gradio sharing,
and is stopped to release the port after testing. The final evaluation's
`run --overwrite` clears its output directory, so rerun `smoke` after any
evaluation rerun to restore `gradio_smoke.json`.

## 4. Gradio dependency update

- Installed `gradio==6.34.0` in `.venv`; added `gradio==6.34.0` to
  `requirements.txt` and regenerated `requirements.lock` from the installed
  environment.
- Gradio pulled in new packages, including `gradio_client==2.7.2`,
  `fastapi==0.168.5`, `starlette==1.11.2`, `uvicorn==0.58.0`, `httpx==0.29.0`,
  `httpcore==1.0.9`, `brotli==1.2.1`, `certifi==2026.11.20`, `groovy==0.1.2`,
  `hf-gradio==0.4.1`, `meteorjson==3.13.0`, `opentelemetry-api==1.46.2`,
  `pydub==0.25.1`, `python-multipart==0.0.37`, `pytz==2026.6`,
  `safehttpx==0.1.9`, and `semantic-version==2.10.0`.
- Dependency resolution forced a downgrade of existing `tomlkit`
  `0.15.3 → 0.14.0` (Gradio's `<0.15.0` constraint). No unrelated dependency
  upgrades were observed; the final environment is recorded in
  `requirements.lock`.

## 5. Smoke-test results

Latest artifact: `runs/t015_final_eval/gradio_smoke.json` (2,793 bytes,
SHA-256 `2cf1403d77f0851bf4b934e59c85919bc489d292d1e028b78bd9ff07807e000c`),
status `passed`, Gradio `6.34.0`, checked at
`2026-12-27T19:23:50.787674+00:00`, elapsed 9.21 s.

Passed checks:

- raw and normalized text output;
- tokenizer token pieces and IDs;
- default and tuned predictions;
- empty and whitespace-only input handling;
- long-input truncation behavior;
- prediction error handling;
- deterministic direct outputs across repeated calls;
- equivalent output from an actual local Gradio API roundtrip (temporary local
  server launched and closed by the smoke command).

Fixed-example observations:

| Input | Normalized | Default 0.5 predictions | Tuned predictions |
|---|---|---|---|
| `ቴሌብር አፑ ጥሩ ነው ግን ግብይት በጣም ይዘገያል` | unchanged | `payment_experience: positive` | none |
| `App baayyee gaariidha, garuu dabalata kaffaltii baayee qaala` | `app baayyee gaariidha, garuu dabalata kaffaltii baayee qaala` | `payment_experience: negative` | none |
| `The login is slow and the app crashes when I open it` | `the login is slow and the app crashes when i open it` | `ui: negative`, `reliability: negative`, `app_performance: negative` | `reliability: negative`, `app_performance: negative` |

- The first example is the project-context illustration (`ቴሌብር አፑ ጥሩ ነው ግን
  ግብይት በጣም ይዘገያል`); the prototype predicts only
  `payment_experience: positive` at 0.5 and nothing at the validation-tuned
  thresholds. It does not reproduce the illustrative UI-positive /
  transaction-speed-negative interpretation. This is a model limitation, not a
  preprocessing failure, and the app shows the raw probabilities rather than
  hiding it.
- Oromo and mixed examples also show tuned thresholds suppressing aspects
  (`payment_experience` threshold 0.95; other per-aspect thresholds), matching
  the precision/recall trade-off in the final evaluation.
- Long-input check: 2,559 input characters, 722 untruncated tokens, 128 model
  input tokens, `truncated: true`; the app remained responsive and displayed
  the truncation notice.
- Deterministic Gradio output digest:
  `4c58b895497876f2806d95fd575ed67b1d26f579fcbf84fd4c2c3b90f4f9f550`.
- `py_compile` passed for both TASK 015 scripts.

## 6. Limitations

1. **Research prototype.** The demo displays prototype predictions with a
   concise output notice and points readers to the project report for
   evaluation methodology. The detailed TASK 013 label-audit facts remain
   documented in `docs/research/13_final_evaluation.md` and
   `docs/final_report.md`: single student reviewer, 54 verified rows, 6 unsure
   excluded, hard-case-enriched sample, no native-speaker gold, and 403
   full-test rows un-audited drafts.
2. **Outputs and evidence.** The model predicts aspect presence and per-aspect
   polarity only; evidence-span extraction is outside the current scope. The
   interface displays aspect/sentiment predictions, probabilities, and
   thresholds only.
3. **One input at a time; CPU only.** Text is processed locally on CPU with
   max length 128; long reviews beyond the limit are truncated. The app is a
   local prototype, not a production service.
4. **Dependency footprint.** Gradio adds a sizable web-stack dependency tree
   and required the `tomlkit` downgrade recorded above. The demo was not
   deployed online and no screenshots are committed; UI behavior was verified
   through the local Gradio API roundtrip, tokenization, prediction, and error
   smoke checks.
5. **Observed weaknesses.** The model never predicts `product_quality`, rarely
   handles `delivery_experience`, gives weak neutral sentiment, and is
   sensitive to threshold tuning. The fixed-example table exposes these
   behaviors rather than hiding them.
6. **Interpretation.** The interactive demonstration satisfies the deployment
   prototype requirement, but does not resolve the label-quality, taxonomy,
   native-review, or generalizability limitations documented in
   `docs/research/13_final_evaluation.md` and the project report.
