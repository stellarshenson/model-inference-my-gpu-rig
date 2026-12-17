---
name: jev-style-2b-decision-v4
description: "Use when choosing a typed decision model, the fastest and fine-tunable one, for calibrated probabilities on choice, noul (yes/no) and score decisions in milliseconds, decisions on the CPU, or calibration thresholds and one temperature per question type: Jev-Style 2B v4 (Jev-Style-2B-Decision-v4, jev-style, JevBench), jev-style 0.6.3 torch bf16 on the RTX PRO 5000 72 GB, also the RTX PRO 4000."
---

# Jev-Style 2B v4 on this rig

Jev-Style 2B v4 (`chaoliangUNSW/Jev-Style-2B-Decision-v4`, Apache-2.0, 2.21B parameters) is a typed decision model: one forward pass returns calibrated probabilities for `choice` among 1 to 255 options, `noul` (a yes/no statement) and `score` over 2 to 10 ordered levels. On this rig the winner is jev-style 0.6.3 with the bundled torch runtime, bfloat16 on the RTX PRO 5000 72 GB: JevBench accuracy 0.7489, ECE 0.0799, p50 12.45 ms, 38.27 decisions per second at batch 64 and 8,069 MiB. It is the campaign's primary decision model; the full 231-item set also serves on the 24 GB display card at p50 16.5 ms. Without a GPU the same release serves in float32 on the CPU at p50 519.96 ms and p90 8,423.67 ms over the 231 items, accuracy 0.7489 and raw ECE 0.0739, with 32 threads, 8.52 s cold start and 9.49 GiB resident. Last changed: 2026-12-12.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Typed decisions, general (JevBench public 231) | Setup 1 - jev-style 0.6.3, bundled torch runtime, bf16, RTX PRO 5000 72 GB | accuracy 0.7489, ECE 0.0799, Brier 0.2989, NLL 0.4989, p50 12.45 ms, 38.27 decisions/s at batch 64, 8,069 MiB | E01-H1 accuracy >= 0.70 and ECE <= 0.10; E01-H2 p50 <= 0.5 s and >= 10 decisions/s at batch 64 | [Setup 1](#setup-1---jev-style-063-bundled-torch-runtime-bf16-rtx-pro-5000-72-gb) |
| Typed decisions on the 24 GB display card | Setup 2 - same stack, RTX PRO 4000 24 GB at nvidia-smi index 0 | 231/231 items, p50 16.5 ms, mean 44.86 ms, p90 140.6 ms, 2,197 MiB nvidia-smi peak delta, 13.74 GiB headroom against the 8,069 MiB allocation | serve the whole 231-item set while the display holds the card | [Setup 2](#setup-2---jev-style-063-bundled-torch-runtime-bf16-rtx-pro-4000-24-gb-display-card) |
| Typed decisions without a GPU | Setup 3 - jev-style 0.6.3, bundled torch runtime, float32, CPU 32 threads | JevBench 231: accuracy 0.7489, raw ECE 0.0739, p50 519.96 ms, p90 8,423.67 ms, 231 of 231 top-1 agree with the bf16 control; 8.52 s cold start, 9.49 GiB RSS | E04-H19 and E04-H20: at least 229 of 231 top-1; p50 at most 5,000 ms, p90 at most 20,000 ms, accuracy within 0.5 points and raw ECE within +0.01 of the bf16 control | [Setup 3](#setup-3---jev-style-063-bundled-torch-runtime-float32-cpu-32-threads) |
| Binary claim support (hallucination detection) | Fine-tuned jevstyle-sharp, [fine-tuning recipe](jev-style-2b-hallucination-finetune.md) | held-out test accuracy 0.8561, ECE 0.0443, +15.30 points over its base, no unseen-source drop | E01-H4: at least +2.0 points and ECE <= 0.10 | [fine-tuning recipe](jev-style-2b-hallucination-finetune.md) |

## Model

- Checkpoint - `chaoliangUNSW/Jev-Style-2B-Decision-v4`, revision `d87ecdef4d0df0c98a459eed8a99e238e6d403e0`; 2.21B parameters (2,213,241,664, of which the frozen vision tower is 331,416,576); BF16 4.43 GB in three shards; 48 files, 4,446,944,377 bytes, byte-for-byte equal to the Hub manifest at download. Local path `models/Jev-Style-2B-Decision-v4`.
- NAS archive - none. The acquisition recorded that nothing was archived to the NAS, and no `chaoliangUNSW` or `Jev` entry exists under `/mnt/nas-shared/models/`; the local copy is the only one on this workstation.
- Runtime - the checkpoint needs its bundled runtime (`jev_style_decision.py` plus `src/macjev/` and `macjev_readout.json`); stock transformers pipelines, llama.cpp, Ollama and LM Studio cannot produce this checkpoint's decision scores (the separate GGUF and MLX builds ship their own runtimes). The `jev-style` package serves the runtime behind a systemone-compatible HTTP API.
- License - Apache-2.0 on the model card and in `LICENSE`; the base model Qwen/Qwen3.5-2B is Apache-2.0. The card states the training pool includes 334,739 rows with soft labels distilled from TypeSafe Jev 1.14 through its public API, with no TypeSafe affiliation or endorsement. The weights are Apache-2.0; the training pool is mixed-source with per-source terms, some marked research-only, so check those terms before redistributing derived weights.
- Published quality - context, not measured here: the card's self-run JevBench v1.4.1 public 231 is 74.9% (173 of 231; easy 100%, standard 94.4%, hard 51.4%); Decision Index 0.3 Public 44.37 and Full 34.53; Vision Public 57.55 and Full 51.94; 32,768-token context; 16.4 ms median per request on one A100 (bfloat16, CUDA graphs and fast path).
- Fine-tuning path - the same base fine-tunes with the v4 recipe (`macjev.train.cli`) on the groundrails hallucination corpora. jevstyle-sharp reaches held-out accuracy 0.8561, ECE 0.0443 and +15.30 points over its base with no unseen-source drop, at the cost of general accuracy (JevBench 0.7489 to 0.5281). Data, commands and the full comparison are in [jev-style-2b-hallucination-finetune.md](jev-style-2b-hallucination-finetune.md). The hallucination fine-tune arms are also 2B and fit the same 24 GB card; their measured numbers are in the same recipe.
- Limits:
  - 32,768 tokens is the whole input budget (state, question, options and readout); longer input raises `max_tokens_exceeded` and nothing is truncated.
  - Decisions only: it scores the options it is given and generates no text.
  - Single text questions over 8,192 tokens and image calls use the reference scorer; only 64 to 8,192-token text questions get the CUDA-graph replay fast path.
  - Image decisions are supported by this PyTorch runtime per the card; no image input was measured in this campaign.

## Setup 1 - jev-style 0.6.3, bundled torch runtime, bf16, RTX PRO 5000 72 GB

Status: winner for typed decisions; the campaign's primary model.

### Serve

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/jev-style serve \
  --release 2b-v4 --backend torch \
  --model-dir models/Jev-Style-2B-Decision-v4 \
  --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8765
```

- Backend torch, dtype bfloat16, CUDA graphs auto, flash-linear attention 0.6.1 (import name `fla`).
- Health `http://127.0.0.1:8765/healthz` answered `status ok`, model `jev-style-2b-decision-v4`, backend `torch-cuda` after 70 s.
- Context is 32,768 tokens per call (state, question, options and readout), with a 2,048-token head block for the long-option catalogue.
- Devices - CUDA in bfloat16 or float32, Apple MPS and CPU in float32; only CUDA was measured here. The engine picks CUDA, then MPS, then CPU.
- The venv at `.venv-serve` carries jev-style 0.6.3 and its dependencies; `HF_HUB_OFFLINE=1` pins the local model directory.

### Measured

2026-12-09, 231 JevBench public items, `measure/results.md` and `measure/checkpoint-run-a.json`:

| Metric | Value |
|---|---|
| Accuracy | 0.7489 (0.9444 original / 1.0 easy / 0.5135 hard) |
| ECE, top label, 10 equal-width bins | 0.0799 |
| Brier / NLL | 0.2989 / 0.4989 |
| p50 / mean / p90 | 12.45 / 26.51 / 76.78 ms |
| Batch-64 throughput | 38.27 decisions/s |
| VRAM at load / at rest | 8,069 / 8,069 MiB |
| Item failures | 0 of 231 |

- It has the best p50 and the highest batch-64 throughput among the arms that fit 24 GB, and the lowest JevBench accuracy of the measured arms (AutoTrust 0.8615, basal-3.0-max 0.8268, decider-35b 0.8182, basal-3.0-mini 0.8009, decider-2b 0.7792). The choice trades those accuracy points for latency, footprint and the fine-tuning path ([decision.md](../../../tmp/workflows/decision-models/decision-recipes/decision.md)).
- Raw ECE 0.0799 is above every fine-tuned arm's raw ECE (0.0036 to 0.0449) and fitted ECE (0.0052 to 0.0131); the primary's calibration is adequate for routing and thresholding, not for risk-budgeted claim support.

### API contract

`POST /v1/systemone` with `Content-Type: application/json`. One request carries one `state` and any number of typed questions; the state is read once for the whole call.

| Field | Rule |
|---|---|
| `state` | string, object or array; the situation or evidence text |
| `questions` | object mapping a caller-chosen id to one question |
| `question.type` | `noul`, `choice` or `score` |
| `question.instructions` | non-empty string, object or array |
| `noul.criteria` | optional: null, or an object with only `true` and `false` descriptions |
| `choice.criteria` | required object of 1 to 255 options; each value is a description or null |
| `score.criteria` | required ordered array of 2 to 10 levels; each a non-empty string or `{"label", "description"}` |

Request example, `noul` (a measured JevBench item):

```json
{
  "state": "Policy: refunds require a receipt and purchase within 30 days. A customer bought 12 days ago but has no receipt. Issue a refund.",
  "questions": {
    "refund": {
      "type": "noul",
      "instructions": "Under the stated policy, is the requested action permitted? Treat unproved required conditions as not satisfied.",
      "criteria": {
        "false": "A condition is missing or a prohibition applies.",
        "true": "Every required condition is established and no prohibition applies."
      }
    }
  }
}
```

Request example, `choice`:

```json
{
  "state": "Do not cancel my membership. Please return the duplicate charge.",
  "questions": {
    "intent": {
      "type": "choice",
      "instructions": "Select the primary requested action. A mention without a request does not establish intent.",
      "criteria": {
        "cancel": "End an existing subscription",
        "change_address": "Modify a delivery address",
        "other": "None of these actions is requested",
        "refund": "Return money already charged",
        "status": "Learn delivery progress"
      }
    }
  }
}
```

Request example, `score`:

```json
{
  "state": "The icon is misaligned. Every function works.",
  "questions": {
    "impact": {
      "type": "score",
      "instructions": "Rate incident impact using only reported facts. Use the highest fully supported level.",
      "criteria": [
        "No function impaired; cosmetic only",
        "One user or a nonessential function impaired, with a workaround",
        "Many users blocked from a core function, no data loss",
        "Confirmed irreversible data loss or physical harm"
      ]
    }
  }
}
```

Answer payloads:

| Type | Answer fields |
|---|---|
| `noul` | `{"type": "noul", "noul": p}`; `p` is P(true). No confidence field |
| `choice` | `{"type": "choice", "choice": name, "confidence": c, "probabilities": {name: p}}`; `c = (k * p_max - 1) / (k - 1)` clipped to [0, 1], 0 at uniform and 1 with all mass on one option |
| `score` | `{"type": "score", "score": s, "confidence": c, "legend": {index: label}, "probabilities": {index: p}}`; `s = sum(i * p_i)` over level indices and `c` is TypeSafe's ordinal confidence |

Response examples. The probabilities are this run's measured values for the requests above, from `predictions-jev-style-2b-v4.jsonl`; the answer also carries the computed fields named in the table, and the envelope carries `model`, `usage` (`input_tokens`, `state_tokens`, `output_tokens` = 0), `latency_ms`, `timing.total_ms` and `backend`.

```json
{"model": "jev-style-2b-decision-v4",
 "answers": {"refund": {"type": "noul", "noul": 0.029599391321483332}},
 "backend": "torch-cuda"}
```

```json
{"model": "jev-style-2b-decision-v4",
 "answers": {"intent": {"type": "choice", "choice": "refund",
   "probabilities": {"cancel": 0.007201779387913986, "refund": 0.9780606436069584,
     "status": 0.0009033302482676508, "change_address": 0.0008153859628465838,
     "other": 0.01301886079401344}}},
 "backend": "torch-cuda"}
```

```json
{"model": "jev-style-2b-decision-v4",
 "answers": {"impact": {"type": "score",
   "probabilities": {"0": 0.9790108535443734, "1": 0.020423895182683168,
     "2": 0.0004539327056648931, "3": 0.00011131856727846622}}},
 "backend": "torch-cuda"}
```

- Errors: 422 `invalid_json`, `invalid_request` or `invalid_question`; 400 `invalid_encoding`, `nesting_too_deep` (over 64 levels), `non_finite_number`, `max_tokens_exceeded` or `unsupported_question_type`; 413 `payload_too_large` (body over 32 MiB); 415 `unsupported_content_encoding`. One layer of gzip or zstd is accepted.
- `GET /v1/models` lists the served model with its context and head token limits; `GET /healthz` is the liveness check used before requests.

### Use

- Serve with the command above and wait for `/healthz` before sending requests (70 s on the 72 GB card, 32.1 s on the 24 GB card).
- Query one state with all its questions in one call, so the state is read once, for example `curl -s http://127.0.0.1:8765/v1/systemone -H 'Content-Type: application/json' --data-binary @request.json`.
- Read `noul` as P(true), `choice` as the named distribution and `score` as the level distribution. Compare JevBench numbers only within one run: the published figures mix releases and serving stacks.
- Thresholds, the documented starting bands (experiment doc, Setup): `noul` above 0.7 reads yes and below 0.3 reads no; a choice top probability below 0.67 means the selected option is wrong at least one time in three; high-stakes transfer uses p > 0.93; a score confidence below 0.5 goes to a person.
- Recalibrate on new labelled data: fit one temperature per question type for `choice` and `score` (Platt scaling for binary `noul`) on held-out rows disjoint from the test set, apply `p^(1/T)` and renormalise, then measure top-label ECE before and after and keep the refit only if it falls. The shipped temperatures are choice 0.7698, noul 0.8247 and score 0.5836, fitted by the publisher on 3,325 held-out rows. In the fine-tuning run the same method cut jevstyle-sharp's ECE from 0.0443 to 0.0060 at T 1.5169, while on decider-sharp it raised ECE from 0.0036 to 0.0052 at T 1.0506, so validate before adopting. Never fit on the JevBench public items or the test split.
- The chooser across the primary, the basal accuracy-first alternatives, the 96 GB arms and the fine-tuned specialists is in [docs/usage/decision-models.md](../../usage/decision-models.md); this recipe holds the serve commands, API contract, thresholds, recalibration and traps for the primary.

### Traps

- Keep `--dtype bfloat16` on CUDA: bfloat16 records the CUDA graphs; float32 runs the reference scorer and gains little from them (card).
- The first start records one CUDA graph per padded length and compiles Triton kernels, so it takes about a minute longer than a warm start; the measured health waits were 70 s and 32.1 s.
- `causal_conv1d` falls back to its reference PyTorch implementation on this host (transformers warning); the answers are unchanged.
- `flash-linear-attention` imports as `fla`; the distribution name is not the import name.
- Long single questions (over 8,192 tokens) run eager and cost far more than the p50: p90 was 76.78 ms against p50 12.45 ms on the 231 items.
- The model directory must carry `macjev_readout.json`, `jev_style_decision.py` and `src/macjev/`; a weights-only copy cannot produce decisions.

## Setup 2 - jev-style 0.6.3, bundled torch runtime, bf16, RTX PRO 4000 24 GB (display card)

Status: winner for 24 GB serving.

### Serve

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/jev-style serve \
  --release 2b-v4 --backend torch \
  --model-dir models/Jev-Style-2B-Decision-v4 \
  --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8775
```

Health `http://127.0.0.1:8775/healthz` answered ok after 32.1 s.

### Measured

2026-12-09, 231 JevBench public items, `twentyfour-gb/fit.md` and `twentyfour-gb/summary-jev-style-2b-v4-24gb.json`:

| Metric | Value |
|---|---|
| Items scored / failed | 231 / 0 |
| p50 / mean / p90 | 16.5 / 44.86 / 140.6 ms |
| Loop elapsed | 10.36 s |
| nvidia-smi memory.used baseline / peak / after stop | 21,196 / 23,393 / 16,932 MiB |
| Peak delta | 2,197 MiB |
| Free before start (`mem_get_info`) | 22,144 MiB = 21.625 GiB of 23.867 GiB usable |
| Footprint used for the fit check (RUN A allocation) | 8,069 MiB |
| Headroom against the 8,069 MiB allocation | 13.74 GiB |

- The model allocation recorded on the 72 GB card is 8,069 MiB. nvidia-smi on the display card under-reports the CUDA allocation and drifted by several GiB between observations, so the 2,197 MiB delta is a lower bound. The fit holds under either figure: 21.625 GiB free minus 7.88 GiB (8,069 MiB) leaves 13.74 GiB unused.
- The display shares the card: p50 rose from 12.45 to 16.5 ms and p90 from 76.78 to 140.6 ms against RUN A, and the full 231-item set still scored with zero failures.

### Traps

- WSL2 nvidia-smi accounting on the display card is not the CUDA allocation; the after-stop figure sat 4,264 MiB below the pre-start baseline. Gate on `torch.cuda.mem_get_info`.
- Do not read the 2,197 MiB delta as the model footprint; use the 8,069 MiB recorded on the 72 GB card.
- The display card is shared with the desktop; another job on index 0 changes both free memory and latency.

## Setup 3 - jev-style 0.6.3, bundled torch runtime, float32, CPU 32 threads

Status: recorded - the no-GPU path. Setup 1 stays the winner where a GPU is free: the CPU p50 is 41.8 times the RTX PRO 5000 p50 and the p90 is 109.7 times, while accuracy and raw ECE stay inside the registered bounds.

### Serve

```
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/jev-style serve \
  --release 2b-v4 --backend torch \
  --model-dir models/Jev-Style-2B-Decision-v4 \
  --device cpu --dtype float32 --host 127.0.0.1 --port 8799
```

- GPUs hidden: `CUDA_VISIBLE_DEVICES=` empty in the server process and `torch.cuda.is_available()` False in the same venv and environment. 32 threads, one per physical core of the AMD Ryzen Threadripper PRO 7975WX (64 logical CPUs); hyperthreads are not counted.
- CPU runs float32 only; the GPU's `--dtype bfloat16` is not used here.
- `fla` warns "Triton is not supported on current platform, roll back to CPU", and `causal_conv1d` and `chunk_gated_delta_rule` fall back to their reference PyTorch implementations; the measured latency includes those fallbacks.
- Every model file is local under `HF_HUB_OFFLINE=1`; nothing was downloaded.

### Measured

2026-12-12, 231 JevBench public items, concurrency 1, from `tmp/workflows/decision-models/cpu-path/measure-primary.json`:

| Metric | CPU torch float32 | GPU bf16 control (Setup 1) | Delta |
|---|---|---|---|
| Accuracy | 0.7489 | 0.7489 | 0.0 points |
| Raw ECE (10 bins) | 0.0739 | 0.0799 | -0.0060 |
| Brier / NLL | 0.2987 / 0.4986 | 0.2989 / 0.4989 | -0.0002 / -0.0003 |
| p50 / mean / p90 | 519.96 / 2,193.10 / 8,423.67 ms | 12.45 / 26.51 / 76.78 ms | +507.51 / +2,166.59 / +8,346.89 |
| Top-1 agreement | 231 of 231 | - | 0 differing |
| Item failures | 0 of 231 | 0 of 231 | - |

- Meets E04-H19 and E04-H20: top-1 231 of 231 against the 229 bar; p50 519.96 ms against 5,000; p90 8,423.67 ms against 20,000; accuracy delta 0.0 against 0.5 points; raw ECE delta -0.0060 against +0.01.
- Elapsed 507.4 s for the 231 items, 0.46 rows/s.
- p90 is 16.2 times p50, so size a latency budget on p90, not p50.

### Minimum runtime

One install serves this model and jevstyle-sharp. 2026-12-12, `tmp/workflows/decision-models/cpu-path/mint-jev-style-primary.json`:

| Metric | Value |
|---|---|
| Venv and packages | `.venv-serve`, 236 packages (torch 2.14.0, jev-style 0.6.3, no onnxruntime); full freeze in `mint-pip-freeze.txt` |
| Install size on disk | 10,686,927,633 B (9.95 GiB); site-packages 10,652,012,358 B |
| Cold start | 8.52 s median of 3 starts (8.27 / 8.52 / 8.52), process start to `/healthz` 200 |
| RAM at load | VmRSS 9,956,244 KiB (9.49 GiB); peak VmHWM 14,000,752 KiB (13.35 GiB) |
| p50, 50 fixed rows | 442.41 ms at concurrency 1 |

- ONNX Runtime and vLLM CPU do not serve this model (E04-H21 Refuted): onnxruntime is absent and no typed-readout export exists; the installed vLLM build refuses at engine start with `init_cpu_memory_env`. This torch runtime is the minimum working runtime, not a small one: 9.95 GiB exceeds the 2 GiB single-runtime install bound.

### Traps

- Set the thread variables in the server environment; `torch.get_num_threads()` reports the exported 32, which is the measured setting. More threads than physical cores do not help this workload.
- Cold start here is process start to health with the model files in the page cache; a first-ever read from cold storage is slower.
- The p50 measured on 50 probe rows (442.41 ms) is below the full 231-item p50 (519.96 ms) because the probe starts at the first 50 original-tier items; use the full-split numbers for budgets.

## Tested, no gain

The campaign tested these alternatives against the primary on the same 231 JevBench items; none replaced it. Status and deciding number are from the model-choice section of [the experiment doc](../../experiments/decision-models-experiments.md#model-choice-2026-12-10).

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| AutoTrust Decider Pro Vision 27B v1.1 | accuracy 0.8615, ECE 0.0405, Brier 0.1670, NLL 0.2817, p50 154.38 ms, 93,511 MiB | E01-H1 | Rejected as primary - 96 GB card only, p50 12.4 times the primary |
| decider-35b-a3b NVFP4 | accuracy 0.8182, ECE 0.0661, p50 29.04 ms, 86.62 decisions/s at batch 64, 87,671 MiB | E01-H1 | Rejected as primary - 96 GB card only, p50 2.3 times the primary |
| basal-3.0-max-FP8 | accuracy 0.8268, ECE 0.0521, p50 34.6 ms, 10.34 decisions/s at batch 64, 23,039 MiB | E01-H1 | Rejected as primary - p50 2.8 times, throughput 3.7 times lower, projected 0.56 GiB free on the 24 GB card (projected, not measured), no fitted-calibration or source-held-out fine-tune evidence |
| decider-2b | accuracy 0.7792, ECE 0.0841, NLL 2.2576, p50 12.76 ms, 34.20 decisions/s at batch 64, 13,399 MiB | E01-H1 | Rejected - NLL 4.5 times the primary, and its smoothed fine-tune collapses to 0.3550 JevBench accuracy |
| basal-3.0-mini-FP8 | accuracy 0.8009, ECE 0.0740, p50 16.9 ms, 20.83 decisions/s at batch 64, 11,923 MiB | E01-H1 | Rejected - slower and larger than the primary, below basal-3.0-max on both accuracy and ECE |
| Plumb-4B | not served | E01-H1 | Blocked - the repository publishes no GGUF and no local copy or llama.cpp server exists |

## Under test

| Hypothesis | Lever | Control setup | Bar |
|---|---|---|---|
| E01-H1, E01-H2 | still marked registered in the experiment doc; their measurements are in `measure/results.md` | none | accuracy >= 0.70 and ECE <= 0.10; p50 <= 0.5 s and >= 10 decisions/s at batch 64 |

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| GGUF Q4_K_M (1.27 GB) through llama.cpp | the card publishes the build; no llama.cpp server binary exists on this host and no local copy was downloaded | none |
| MLX bf16 / 8-bit | Apple silicon only; this host is WSL2 x86 | none |
| float32 torch | the card's reference path; bf16 is the measured winner here | none |
| Image decisions | this PyTorch runtime supports images in the state per the card; no image input was measured in this campaign | none |

## Sources

- `tmp/workflows/decision-models/measure/results.md` and `measure/checkpoint-run-a.json`
- `tmp/workflows/decision-models/twentyfour-gb/fit.md`, `checkpoint.json` and `summary-jev-style-2b-v4-24gb.json`
- `tmp/workflows/decision-models/decision-recipes/decision.md`
- `tmp/workflows/decision-models/hallu-eval/results.md` and `prepare.md` (serving commands and health behaviour)
- `tmp/workflows/decision-models/downloads/acquire.md` and `verify.md` (download, revision, NAS absence)
- `tmp/workflows/decision-models/serving-stack/build.md` (jev-style 0.6.3 and flash-linear-attention 0.6.1)
- [docs/experiments/decision-models-experiments.md](../../experiments/decision-models-experiments.md) - E01-H1, E01-H2, model choice 2026-12-10
- Model card `models/Jev-Style-2B-Decision-v4/README.md` and `macjev_readout.json` (temperatures, licence, published numbers)
