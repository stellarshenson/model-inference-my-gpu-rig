# Decision models - choosing and operating them

The rig has three measured options for typed decisions: the primary Jev-Style 2B v4, the accuracy-first basal-3.0-max-FP8, and the fine-tuned hallucination specialists. The project kept no usage document before this file; the setup details live in the recipes under `docs/recipes/models/`, and this file carries the choice, the serving commands, the query shape, the thresholds and the recalibration procedure.

## Choose

| Need | Model | Measured on this rig | Cost | Recipe |
|---|---|---|---:|---|
| General typed decisions (`choice`, `noul`, `score`), fastest serving, 24 GB fit | Jev-Style 2B v4, jev-style 0.6.3, bf16 | JevBench 231: accuracy 0.7489, ECE 0.0799, Brier 0.2989, NLL 0.4989, p50 12.45 ms, 38.27 decisions/s at batch 64 | 8,069 MiB; 16.5 ms p50 on the 24 GB display card | [jev-style-2b-decision-v4.md](../recipes/models/jev-style-2b-decision-v4.md) |
| General typed decisions, accuracy first | basal-3.0-max-FP8, basal-engine 3.0.3, `--llama-graph on --orders 1` | JevBench 231: accuracy 0.8268, ECE 0.0521, Brier 0.2287, NLL 0.4063, p50 34.6 ms, 10.34 decisions/s at batch 64 | 23,039 MiB of 23.87 GiB usable, 1.4 GiB free; p50 2.8 times the primary; throughput 3.7 times lower; no fitted-calibration or source-held-out fine-tune evidence | basal rows in [the experiment doc](../experiments/decision-models-experiments.md#model-choice-2026-12-10) |
| Binary claim support (hallucination detection), best transfer to unseen sources | jevstyle-sharp, Jev-Style fine-tune, port 8867 | held-out test accuracy 0.8561, ECE 0.0443, +15.30 points over base, no unseen-source drop; JevBench 0.5281 | specialist only: general decision accuracy -22.08 points | [jev-style-2b-hallucination-finetune.md](../recipes/models/jev-style-2b-hallucination-finetune.md) |
| Binary claim support, best calibration | decider-sharp, decider-2b fine-tune, port 8000 | held-out test accuracy 0.8540, ECE 0.0036, +13.02 points over base; JevBench 0.6277; unseen-source drop 12.27 points | specialist only; use only when traffic resembles the training sources | [jev-style-2b-hallucination-finetune.md](../recipes/models/jev-style-2b-hallucination-finetune.md) |

- Start with the primary. Move to basal-3.0-max-FP8 when the extra 7.8 accuracy points on general decisions are worth 2.8 times the latency and 1.4 GiB of headroom. basal-3.0-mini sits below max on both accuracy (0.8009) and ECE (0.0740).
- Use a specialist only for binary claim support, never for general `choice` or `score` routing: both specialists lose 15 to 22 JevBench accuracy points, and decider-smooth collapses to 0.3550.
- Do not compare JevBench numbers across model releases or serving stacks; the measured rows above are one run each on the same 231 public items.

## Serve

One model per server and one card per server. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` with the nvidia-smi index before the process starts, and wait for the health endpoint before sending requests.

Primary, RTX PRO 5000 72 GB (nvidia-smi index 2):

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/decision/venv/bin/jev-style serve \
  --release 2b-v4 --backend torch \
  --model-dir /home/lab/models/Jev-Style-2B-Decision-v4 \
  --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8765
```

Health: `http://127.0.0.1:8765/healthz`, ready after 70 s on the 72 GB card (32.1 s on the 24 GB card with port 8775).

jevstyle-sharp specialist:

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/decision/venv/bin/jev-style serve \
  --release 2b-v4 --backend torch \
  --model-dir /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/hallu-eval/releases/jevstyle-sharp \
  --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8867
```

Health: `http://127.0.0.1:8867/healthz`, ready after 21 s.

decider-sharp specialist:

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  DECIDER_MODEL=/home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/runs/decider-sharp/model \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/decision/venv/bin/uvicorn \
  decider.serve:app --host 127.0.0.1 --port 8000
```

Health: `http://127.0.0.1:8000/health`, ready after 96 s.

## Query

Both families answer `POST /v1/systemone` with one state and any number of typed questions; the state is read once per call.

```bash
curl -s http://127.0.0.1:8765/v1/systemone \
  -H 'Content-Type: application/json' \
  --data-binary @request.json
```

| Type | Request criteria | Response answer |
|---|---|---|
| `noul` | optional `true`/`false` descriptions | `{"type": "noul", "noul": p}`; `p` is P(true) |
| `choice` | object of 1 to 255 options, description or null | `{"type": "choice", "choice": name, "confidence": c, "probabilities": {...}}` |
| `score` | ordered array of 2 to 10 levels | `{"type": "score", "score": s, "confidence": c, "legend": {...}, "probabilities": {...}}` |

The full request and response examples for all three types are in the primary recipe, section "API contract". Map `noul` to your two labels as `{no: 1 - p, yes: p}` when a stored benchmark uses a `no`/`yes` vector, as the JevBench harness does.

## Thresholds

The documented starting bands (experiment doc, Setup): `noul` above 0.7 reads yes and below 0.3 reads no; a `choice` top probability below 0.67 means the selected option is wrong at least one time in three; high-stakes transfer uses p > 0.93; a `score` confidence below 0.5 goes to a person. `choice` confidence is `(k * p_max - 1) / (k - 1)` clipped to [0, 1].

For risk-budgeted claim support, use the specialist threshold picked on the cal split. The threshold is the lowest cal confidence whose kept set meets the exact one-sided 95% Clopper-Pearson upper bound at the target; coverage and error below are measured on test at that unchanged threshold.

| Specialist | Target | Threshold | Test coverage | Test error rate |
|---|---:|---:|---:|---:|
| jevstyle-sharp | 1% | 0.9972 | 0.1687 | 0.0059 |
| jevstyle-sharp | 5% | 0.9449 | 0.6054 | 0.0416 |
| jevstyle-sharp | 10% | 0.7273 | 0.8521 | 0.0978 |
| decider-sharp | 1% | 0.9883 | 0.1429 | 0.0058 |
| decider-sharp | 5% | 0.8808 | 0.5829 | 0.0403 |
| decider-sharp | 10% | 0.6654 | 0.8506 | 0.0975 |

- jevstyle-sharp keeps more rows at every target and has no unseen-source drop; it is the default specialist.
- decider-sharp is better calibrated in aggregate (ECE 0.0036 vs 0.0443) but loses 12.27 points on unseen sources; its thresholds transfer only when the traffic resembles the training sources.
- No base model reaches a 1% or 5% error target at any threshold, so a specialist is required for a 1% or 5% error budget.

## Recalibrate

Recalibrate when the serving distribution differs from the publisher's held-out rows, or when the shipped temperatures were fitted on a different distribution. The method used in this campaign:

1. Hold out labelled rows that are disjoint from the test set and from every training row; the hallucination pool's `cal.jsonl` is the example (12,090 rows, grouped so no source straddles a split).
2. Fit one temperature per question type for `choice` and `score`; use Platt scaling for binary `noul`.
3. Apply `p^(1/T)` and renormalise; recompute top-label ECE (10 equal-width bins) on the untouched test rows.
4. Keep the refit only if ECE falls; measure Brier and NLL too, because a calibration change must not hide an accuracy change.

The fitting code is in `tmp/workflows/decision-models/hallu-eval/hallu_score.py` (one scalar fitted on the cal split by NLL minimisation). The measured effect on the hallucination specialists: jevstyle-sharp 0.0443 raw ECE to 0.0060 fitted at T 1.5169; decider-sharp 0.0036 to 0.0052 at T 1.0506, so the refit can also leave ECE slightly worse. Never fit on the JevBench public items or on the test split. The primary's shipped temperatures are choice 0.7698, noul 0.8247 and score 0.5836, fitted by the publisher on 3,325 held-out rows; refit only with local labelled rows.

## Do not

- Do not copy temperatures between builds: decider-2b's shipped noul default of 0.05 gives ECE 0.341 against 0.095 at its fitted 3.185.
- Do not use decider probabilities without renormalising: it rounds to 4 decimals, so vectors can sum to 0.9999 or 1.0002.
- Do not replace the primary with a specialist for general decisions; the fine-tune is trained on binary claim support and costs 15 to 22 JevBench accuracy points.
- Do not serve two models on one card in production; the measured rows are one server at a time.
