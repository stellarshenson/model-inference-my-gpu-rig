# Qwen 4 35B-A3B - the deployment gate on one RTX PRO 6000

**Canonical Experiments Document**

Experiments log for the Qwen 4 35B-A3B deployment screen: whether the official FP8 build loads inside the card's CUDA budget, what it serves at one stream and at 32 lanes against the served DeepSeek V4.1 Coder, and whether FP8 holds quality and agentic work. The build shortlist, the fit arithmetic, the pinned engine digest and the exact serve flags live in [`tmp/workflows/qwen4-scout/shortlist.json`](../../tmp/workflows/qwen4-scout/shortlist.json); the readable checkpoint is [`shortlist.md`](../../tmp/workflows/qwen4-scout/shortlist.md).

## Authors

- `@cc` Claude Code

## Problem overview

Qwen 4 35B-A3B is the next candidate for local serving on this rig, and the campaign follows the probing ladder in order: load, single-stream speed, saturation, quality, agentic work. Each step is one hypothesis, and the five hypotheses were registered before the first trial.

- **Model** - Qwen4-35B-A3B (revision c93e56b8): 56.8B total parameters, 3B active per token, 8 of 256 experts active; the official FP8 artifact Qwen4-35B-A3B-FP8 (revision 96ea0a85) is 60.2 GB
- **Rig** - one WSL2 workstation with three Blackwell cards: RTX PRO 6000 Max-Q Workstation Edition 96 GB (93.87 GiB CUDA free), RTX PRO 5000 72 GB (69.65 GiB free), RTX PRO 4000 24 GB; every hypothesis in this document runs on one PRO 6000
- **Doctrine** - one hypothesis document per model, from 2026-12-08: the probing ladder and its hypotheses run per model, so Qwen 4's hypotheses live in this document; the shared [`quantized-inference-experiments.md`](quantized-inference-experiments.md) keeps E01-E31 as the cross-model history
- **Core difficulty** - the 35B-A3B MoE fits one card only at FP8 or below, the 20.48 GB n-gram table must move to host RAM, and quality must be judged against a bf16 reference that does not fit one card
- **Not tested here** - multi-GPU placement, contexts above the registered window, training

## Setup

- **Rig** - RTX PRO 6000 Blackwell Max-Q Workstation Edition, nvidia-smi index 1, 97,859 MiB total and 93.87 GiB CUDA free at the gate, pinned with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES`; one GPU experiment at a time
- **Shortlist** - [`tmp/workflows/qwen4-scout/shortlist.json`](../../tmp/workflows/qwen4-scout/shortlist.json): fit arithmetic, the pinned vLLM nightly image digest, the exact serve flags and expected VRAM at 32,768 and 262,144 tokens
- **Build** - Qwen4-35B-A3B-FP8 at `/home/lab/models/Qwen4-35B-A3B-FP8` (NAS archive `/mnt/nas-shared/models/Qwen--Qwen4-35B-A3B-FP8`), served by vLLM 0.36.0 nightly with fp8 KV, MTP 3, tensor parallel 1 and a 32,768-token window
- **DeepSeek control** - the served DeepSeek V4.1 Coder (NInfer 2026-12-03.2, WaveCut Coder IQ2_XXS, one PRO 6000): 114.05 tok/s mean at 512 tokens single-stream (report 25), 291.9 tok/s mean aggregate at 32 lanes, and 8 of 8 runs of jupyterlab-hello-anim under the DeepSeek Harness (E31-H145; report 29)
- **Execution vehicle** - `src/scripts/bench_saturation.py` for throughput (fixed prompt, temperature 0, 512 output tokens, three rounds per level), the fixed 60-item exact-answer set for quality, and the DeepSeek Harness 0.1.5-rc.1 for the agentic runs

## E01 - qwen4-ladder

### E01-H1 qwen4-fp8-load

- **Hypothesis** - The official FP8 Qwen4-35B-A3B loads on one RTX PRO 6000 under vLLM 0.36.0 nightly with fp8 KV and MTP 3 at a 32,768-token window, leaves at least 10 GiB of the 93.87 GiB CUDA free budget, and answers both exact-answer probes
- **Lever** - engine and precision - the official FP8 artifact on vLLM 0.36.0 nightly, fp8 KV, MTP with 3 speculative tokens, tensor parallel 1
- **Mechanism** - the fit table puts 36.99 GiB of weights on the card after the 20.48 GB n-gram table moves to host RAM and about 50 GiB spare at 32k with fp8 KV; a refused startup, an out-of-memory or a wrong probe answer refutes it
- **Prediction** - Confirmation band - loads and both probes pass with 10 GiB or more CUDA free; refuted on a refused startup, an out-of-memory, or a failed probe
- **Acceptance bar** - Confirmed when /v1/models answers, the probes return 4 and 2468, and CUDA free memory is 10 GiB or more; refuted otherwise
- **Log**
  - log: 2026-12-08 @cc - registered

### E01-H2 qwen4-single-stream

- **Hypothesis** - The FP8 build with MTP 3 reaches a single-stream mean of at least 150 tok/s at 512 completion tokens on the PRO 6000, above the 100 tok/s target and above the served DeepSeek V4.1 Coder 114.05
- **Lever** - speculative decoding - MTP with 3 draft tokens on the same build
- **Mechanism** - 3B active parameters per token at FP8 under a 96 GB card; the served DeepSeek runs 16B active at 2 bpw and measures 114.05 at the same protocol
- **Prediction** - Confirmation band - 150 or more; refuted below 100; null between 100 and 150
- **Acceptance bar** - Confirmed at 150 or more, refuted below 100, null between
- **Log**
  - log: 2026-12-08 @cc - registered

### E01-H3 qwen4-saturation

- **Hypothesis** - Without the drafter at 32 lanes, the build reaches a mean aggregate of at least 291.9 tok/s at 32 requests at 512 tokens, the served DeepSeek Coder mean aggregate
- **Lever** - concurrency - 32 lanes, no drafter, continuous batching
- **Mechanism** - 8 of 256 experts are active per token, and the n-gram table is read from host RAM; DeepSeek measures 291.9 at the same protocol with 16B active at 2 bpw
- **Prediction** - Confirmation band - 291.9 or more mean aggregate at 32; refuted below 200; null between
- **Acceptance bar** - Confirmed at 291.9 or more, refuted below 200, null between
- **Log**
  - log: 2026-12-08 @cc - registered

### E01-H4 qwen4-quality

- **Hypothesis** - The FP8 build answers at least 55 of the fixed 60 exact-answer items, within 5 points of the set 60/60 ceiling
- **Lever** - precision - FP8 against the set exact-match ceiling
- **Mechanism** - FP8 is near-lossless and the ceiling cannot resolve drops under about 5 points; the bf16 reference does not fit one card
- **Prediction** - 55 or more of 60; refuted below 50; null between
- **Acceptance bar** - Confirmed at 55 or more, refuted below 50, null between
- **Log**
  - log: 2026-12-08 @cc - registered

### E01-H5 qwen4-agentic

- **Hypothesis** - The FP8 build under the DeepSeek Harness passes at least 7 of 8 runs of jupyterlab-hello-anim, a pass-rate gap to the served DeepSeek 8/8 within the 25-point refutation line
- **Lever** - agentic scaffold - the E31-H145 DeepSeek Harness setup with the same task
- **Mechanism** - agentic tasks compound quantization error across tool calls; the 8-run resolution is 12.5 points per run
- **Prediction** - 7 or more of 8, gap 12.5 points or less; refuted at 6 or fewer, gap 25 points or more
- **Acceptance bar** - Confirmed at 7 or more, refuted at 6 or fewer
- **Log**
  - log: 2026-12-08 @cc - registered
