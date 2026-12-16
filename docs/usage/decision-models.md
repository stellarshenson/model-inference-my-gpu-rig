# Decision models - choosing and operating them

Typed decisions (`noul`, `choice`, `score`) on this workstation; setup details are in the recipes.

## Choose

| Need | Model | Headline | Recipe |
|---|---|---|---|
| Fast general decisions, 24 GB fit | Jev-Style 2B v4, bf16 | acc 0.7489, p50 16.5 ms, 2,197 MiB peak delta | [recipe](../recipes/models/jev-style-2b-decision-v4.md) |
| General decisions, accuracy first | basal-3.0-max-FP8 | acc 0.8268, p50 34.6 ms, 23,039 MiB after load | [rows](../experiments/decision-models-experiments.md#model-choice-2026-12-10) |
| Binary claim support, best transfer | jevstyle-sharp fine-tune | acc 0.8561, ECE 0.0443, no unseen-source drop | [recipe](../recipes/models/jev-style-2b-hallucination-finetune.md) |
| Binary claim support, best calibration | decider-sharp fine-tune | acc 0.8540, ECE 0.0036, 12.27 pt unseen drop | [recipe](../recipes/models/jev-style-2b-hallucination-finetune.md) |

- Default: Jev-Style 2B v4; basal gains 7.8 accuracy points but costs 2.8 times the p50 on the same 72 GB card.
- Specialists: binary claim support only, at a cost of 12 to 22 general accuracy points.
- basal 24 GB fit: projected, not measured; served on the 72 GB card only.

## Serve

Set `PROJECT=/home/lab/workspace/learning/projects/gpu-benchmark`. One model per card, selected by nvidia-smi index; `.venv-serve` is created by `make serve_environment` and `.venv-train` by `make train_environment`.
Ports are measurement-time assignments, not reserved services; the AWS SAML bridge holds 8765 when it runs.

```bash
# primary, RTX PRO 5000 72 GB, index 2, health http://127.0.0.1:8765/healthz, ready 70 s
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 \
  $PROJECT/.venv-serve/bin/jev-style serve --release 2b-v4 --backend torch \
  --model-dir models/Jev-Style-2B-Decision-v4 --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8765
# 24 GB card: index 0, port 8775, ready 32.1 s
# jevstyle-sharp specialist, health http://127.0.0.1:8867/healthz, ready 21 s
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 \
  $PROJECT/.venv-serve/bin/jev-style serve --release 2b-v4 --backend torch \
  --model-dir $PROJECT/models/jevstyle-sharp \
  --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8867
# decider-sharp specialist, health http://127.0.0.1:8000/health, ready 96 s
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  DECIDER_MODEL=$PROJECT/models/decider-sharp \
  $PROJECT/.venv-serve/bin/uvicorn decider.serve:app --host 127.0.0.1 --port 8000
# basal-3.0-max-FP8, RTX PRO 5000 72 GB, index 2, health http://127.0.0.1:8781/health, ready 145 s, 23,039 MiB after load
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  $PROJECT/.venv-train/bin/basal-serve --model $PROJECT/models/basal-3.0-max-FP8 \
  --mode fp8 --llama-graph on --host 127.0.0.1 --port 8781
```

## Query

```bash
curl -s http://127.0.0.1:8765/v1/systemone -H 'Content-Type: application/json' --data-binary @request.json
```

| Type | Request criteria | Answer | Confidence |
|---|---|---|---|
| `noul` | optional `true`/`false` descriptions | `noul` = P(true) | none |
| `choice` | object of 1 to 255 options | `choice` name, `probabilities` | `(k * p_max - 1) / (k - 1)`, clipped to [0, 1] |
| `score` | ordered array of 2 to 10 levels | `score`, `legend`, `probabilities` | ordinal |

Full request and response examples: [primary recipe, API contract](../recipes/models/jev-style-2b-decision-v4.md#api-contract).

## Thresholds

Starting bands: `noul` above 0.7 reads yes and below 0.3 reads no; a `choice` top probability below 0.67 means the selected option is wrong at least one time in three; high-stakes transfer uses p > 0.93; a `score` confidence below 0.5 goes to a person. For a risk budget, the threshold is the lowest calibration-split confidence whose kept set meets the exact one-sided 95% Clopper-Pearson upper bound at the target; coverage and error are measured on the test split at that threshold.

| Specialist | Target | Threshold | Test coverage | Test error |
|---|---:|---:|---:|---:|
| jevstyle-sharp | 1% | 0.9972 | 0.1687 | 0.0059 |
| jevstyle-sharp | 5% | 0.9449 | 0.6054 | 0.0416 |
| jevstyle-sharp | 10% | 0.7273 | 0.8521 | 0.0978 |
| decider-sharp | 1% | 0.9883 | 0.1429 | 0.0058 |
| decider-sharp | 5% | 0.8808 | 0.5829 | 0.0403 |
| decider-sharp | 10% | 0.6654 | 0.8506 | 0.0975 |

## Recalibrate

1. Hold out labelled rows disjoint from the test set and every training row; the pool's `cal.jsonl` is grouped so no source straddles a split.
2. Fit one temperature per question type for `choice` and `score`; use Platt scaling for `noul`.
3. Apply `p^(1/T)` and renormalise; recompute top-label ECE (10 equal-width bins) on the untouched test rows.
4. Keep the refit only if ECE drops; also measure Brier and NLL, because a calibration change must not hide an accuracy change.

The refit in this campaign ran in `tmp/workflows/decision-models/hallu-eval/hallu_score.py`, which is campaign-specific with a hardcoded model list and paths, so the steps are the reusable part.

Fitted temperatures: the primary ships choice 0.7698, noul 0.8247 and score 0.5836, fitted by the publisher on 3,325 held-out rows; jevstyle-sharp goes from ECE 0.0443 to 0.0060 at T 1.5169; decider-sharp from 0.0036 to 0.0052 at T 1.0506, so a refit can leave ECE slightly worse. decider-sharp serves temperature 1.0 because it has no `decider_config.json`.

## Do not

- Do not copy temperatures between builds: decider-2b's shipped noul default 0.05 gives ECE 0.341 against 0.095 at its fitted 3.185.
- Do not use decider probabilities without renormalising: they are rounded to 4 decimals and can sum to 0.9999 or 1.0002.
- Do not replace the primary with a specialist for general decisions; the fine-tune costs 12 to 22 accuracy points.
- Do not serve two models on one card in production; every measured row is one server at a time.
