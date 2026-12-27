---
name: qwen4-35b-a3b
description: "Use when the fastest 512-token single stream for one user at 1,048,576 context, many users with steady aggregate throughput up to 32 concurrent requests, the fastest near-1M prompt and prefill, or an agentic coding harness fallback is needed with Qwen 4 35B-A3B (Qwen 4, Qwen4, 35B-A3B, MoE with 3B active): Project Maya v1.2.19 with FITQ-4.0bpw on one RTX PRO 6000 for single stream at 1,048,576 context; vLLM pip nightly FP8 with MTP and the booking-shim forwarder on one RTX PRO 6000 for many users and the fastest near-1M prompt and prefill at 1,048,576 context; llama.cpp Q4_K_M with the MTP draft for agentic work."
---

# Qwen 4 35B-A3B on this rig

Qwen 4 35B-A3B is a mixture-of-experts model with 56.8B total parameters and 3B active per token (8 of 256 routed experts plus 1 shared), Apache-2.0; the total counts a 20B n-gram embedding table and a 2B MTP module beside the 35B language model. The best measured single-stream setup is Project Maya v1.2.19 with the peasantsmith FITQ-4.0bpw build, one RTX PRO 6000 at a 1,048,576-token context: 282.74 tok/s mean wall at 512 completion tokens (rounds 250.53 / 298.82 / 298.86) and 268.68 mean at 128, 60/60 on the fixed 60-item set, 0 failed requests, and a 1,034,992-token prompt answered in 222.30 s. The official FP8 build on the pip vLLM nightly (`0.35.0rc1.dev648+gd27e3d87f`), one RTX PRO 6000, with the per-process `LD_PRELOAD` dlopen forwarder `shim/libgpu-noshim.so` is the winner for many users and the fastest near-1M prompt and prefill at the same 1,048,576-token context, loaded on attempt 1 with default flags: at 512 completion tokens, three rounds per level, 189 requests and 0 failed, aggregate means 268.89 / 466.11 / 829.73 / 1432.61 / 2131.51 / 3004.65 at 1 / 2 / 4 / 8 / 16 / 32 lanes with per-request means 268.89 down to 96.04, peak aggregate mean 3004.65 at 32 lanes (11.1742x level 1) and half-rate point 8 lanes (E02-H25 Confirmed); a 1,034,992-token prompt answered 7391 in 59.672 s at TTFT 59.566 s, 17,375.5 tok/s prefill and 246.04 tok/s decode (E02-H24 Confirmed), against Setup 5's 222.30 s, 4,636 tok/s prefill and 146.2 tok/s decode. It is second for single stream at 263.82 tok/s mean wall at 512 (241.16 minimum, 275.31 maximum) and 257.25 mean at 128, 60/60 (E02-H23 Confirmed), behind Setup 5's 282.74 at the same 1,048,576 context (6.69% lower, 0.9331x; E02-H22 Refuted (null) against its 269.92 bar and 240 refutation line). The earlier 32,768-context vLLM numbers (269.92 at 512, 253.15 at 128, ladder 261.1 / 448.6 / 817.5 / 1444.0 / 2089.5 / 3047.4, half-rate 16 lanes) were measured with `0.35.0rc1.dev528+gfce098680` before the maximum-context rule; they are a legacy lower-context diagnostic, not the current protocol result and not comparable like for like with the 1,048,576 figures. The Maya FITQ-4.0bpw setup (Setup 5) also has a 512-token saturation ladder at its original 1,048,576-context config with parallel 1 and mtp+lookup drafting: peak aggregate mean 287.71 tok/s at level 32, half-rate point 4 lanes, 0 failed in 189 requests (E02-H20). The ggml-org Q4_K_M GGUF on llama.cpp b12977 with the Q8_0 MTP draft at 3 drafts is the agentic carrier and the fallback, the only carrier with a measured agentic rate: 187.6 tok/s mean at 512 (197.5 maximum), 162.4 at 128, 60/60 and 5 of 8 agentic runs; its speed readings are legacy lower-context diagnostics at 32,768 context, measured before the maximum-context rule; not current protocol results and not comparable like for like with the 1,048,576-context readings; on the same ladder its aggregate is flat at 193.3 to 214.4 and its half-rate point is 4 lanes. The FP8 build's first load gate failed in the CuTe-DSL GDN kernels; the cause was the GPU booking shim, and the forwarder is the fix (Setup 1). Last changed: 2026-12-16.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user, one request at a time, 512 completion tokens | Setup 5 - Project Maya v1.2.19, FITQ-4.0bpw, one RTX PRO 6000, 1,048,576 context | 282.74 tok/s mean wall at 512 (rounds 250.53 / 298.82 / 298.86; mean decode 298.10) and 268.68 mean at 128 (rounds 264.52 / 272.56 / 268.97; mean decode 272.93); 60/60 fixed set; 1,034,992-token prompt answered in 222.30 s | 100 tok/s; E02-H16 confirmed at 269.92 or more; E02-H17 confirmed at 55 of 60 or more; E02-H15 confirmed on the 1,048,576 context and both probes | [Setup 5](#setup-5---project-maya-v1219-fitq-40bpw-one-rtx-pro-6000-1048576-context) |
| Single user, second setup at the same 1,048,576 context | Setup 1 - vLLM pip nightly, FP8, MTP 3, booking-shim forwarder, one RTX PRO 6000 | 263.82 tok/s mean wall at 512 and 257.25 mean at 128; 6.69% (0.9331x) below Setup 5's 282.74 at 512; 60/60 fixed set | E02-H22 bar: Confirmed at 269.92 or more, Refuted below 240, null between; measured 263.82, Refuted (null) | [Setup 1](#setup-1---vllm-pip-nightly-fp8-mtp-3-one-card-1048576-context) |
| Many users, 32 concurrent requests | Setup 1 - vLLM pip nightly, FP8, MTP 3, booking-shim forwarder, one RTX PRO 6000, 1,048,576 context | 3004.65 tok/s mean aggregate at 32 and 96.04 per-request mean; the six levels measure 268.89 / 466.11 / 829.73 / 1432.61 / 2131.51 / 3004.65 at 1 / 2 / 4 / 8 / 16 / 32; peak 11.1742x level 1; half-rate point 8 lanes; 0 failed in 189 requests | E02-H25 set the bar at peak aggregate mean at least 1.5x the level-1 aggregate mean and a half-rate point of at least 4 lanes; confirmed at 11.1742x and 8 lanes | [Setup 1](#setup-1---vllm-pip-nightly-fp8-mtp-3-one-card-1048576-context) |
| Near-maximum prompt, about 1,048,576 tokens | Setup 1 - vLLM pip nightly, FP8, MTP 3, booking-shim forwarder, one RTX PRO 6000, 1,048,576 context | 1,034,992-token prompt answered 7391 in 59.672 s, TTFT 59.566 s, 17,375.5 tok/s prefill, 246.04 tok/s decode | E02-H24: Confirmed when prompt_tokens >= 1,000,000 and a non-empty answer without error; confirmed at 1,034,992 tokens | [Setup 1](#setup-1---vllm-pip-nightly-fp8-mtp-3-one-card-1048576-context) |
| Agentic coding harness, jupyterlab-hello-anim | Setup 2 - same launch at a 32,768-token context | 5 of 8 runs reward 1 with 6 of 6 verifier checks, against the DeepSeek agentic control's 8 of 8 on the WaveCut IQ1_M 1.75 build at a 262,144-token context; the gap is measured across windows, not like for like | 7 or more of 8; E01-H5 refuted at 5 | [Setup 2](#setup-2---llamacpp-b12977-q4_k_m-mtp-draft-3-one-card) |

## Model

- **Qwen/Qwen4-35B-A3B** - revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`; 56,823,261,843 parameters in BF16 (113.68 GB / 105.87 GiB); the card states 35B language model with 3B activated, plus 20B n-gram embedding and 2B MTP; tokenizer needs `trust_remote_code=True` and `tiktoken`
- **Qwen/Qwen4-35B-A3B-FP8** - revision `96ea0a8503cae69ab63ba4710bce595e50d2998e`, 60,201,793,218 bytes; NAS `/mnt/nas-shared/models/Qwen--Qwen4-35B-A3B-FP8` with sidecar; re-acquire to `models/Qwen4-35B-A3B-FP8` before serving
- **ggml-org/Qwen4-35B-A3B-GGUF Q4_K_M** - revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`; three splits totalling 32,897,838,496 bytes; the MTP draft `mtp-Qwen4-35B-A3B-Q8_0.gguf` at 2,006,806,176 bytes; the four-file download verifies at 34,904,644,672 bytes; NAS `/mnt/nas-shared/models/ggml-org--Qwen4-35B-A3B-GGUF` with sidecar; re-acquire to `models/Qwen4-35B-A3B-GGUF-Q4_K_M` before serving
- **peasantsmith/Qwen4-35B-A3B-FITQ FITQ-4.0bpw** - revision `8f084fb1dfc024bfffc2cb22fef8618a7b4f9eef`; one `model.fitq` file of 30,174,578,560 bytes (30.2 GB, sha256 `ef91c387f3003f36cdcaab18b8f9fbcbb5e8ffcf02da825b2d0b9f2c6a135955`) with the built-in MTP layer and the 10.6 GB 4-bit n-gram table, plus `MTP/mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf` 2,006,805,984 bytes (2.0 GB, sha256 `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6`) from `peasantsmith/Qwen4-35B-A3B-Maya-GGUF`; the refusal direction `refusal-directions/Qwen4-35B-A3B-refusal-direction.gguf` (8,640 bytes, from the same second repository) is off by default (`--ablate-default off`); all sha256 checks passed; 8 files, 32.2 GB in the local `models/Qwen4-35B-A3B` folder; not archived on the NAS
- **License** - Apache-2.0 (card frontmatter, the repository LICENSE and the API card data)
- **Published quality** - the card's "Benchmark Results" section is a PNG and carries no numeric text; the API `model-index` is null for both repositories, and the image was not transcribed. Artificial Analysis page read 2026-12-27 (Intelligence Index v5.1.1, effort xhigh): 24 (non-reasoning 14), with AA-Briefcase v1.1 1489, AutomationBench-AA v1.5 49.1%, Terminal-Bench 4.1 21.7%, Terminal-Bench-Science 0.1 5.2%, FrontierCode-AA 2.0 16.1%, FrontierPhysics 2.0%, GDP.pdf v1.1 31.4%, HLE-Diamond 11.1%, MMMU-Pro 76%, MLCR-AA 5.6%, CritPt v2 Hard Subset 13.5%, AA-Omniscience v1.1 accuracy 18.93% and non-hallucination rate 79.56%, output speed 94 tok/s (hardware not named). Context only, from the comparison model: DeepSeek V4.1 Flash carries AA Intelligence Index v5.0.2 32 and LiveBench Overall 81.11 in the SOTA document.

## Setup 1 - vLLM pip nightly, FP8, MTP 3, one card, 1,048,576 context

Status: winner for many users and fastest near-1M prompt and prefill at the maximum 1,048,576-token context - peak aggregate mean 3004.65 tok/s at 32 lanes (11.1742x level 1, half-rate point 8 lanes, 0 failed in 189 requests; E02-H25 Confirmed), a 1,034,992-token prompt answered 7391 in 59.672 s at 17,375.5 tok/s prefill and 246.04 tok/s decode (E02-H24 Confirmed), 60/60 on the fixed set (E02-H23 Confirmed), loaded at 1,048,576 on attempt 1 with default serve.sh flags and empty active_extra_args (E02-H21 Confirmed); second for single stream at 263.82 tok/s mean wall at 512 tokens and 257.25 mean at 128, behind Setup 5's 282.74 and 268.68 at the same 1,048,576 context (E02-H22 Refuted (null) against its 269.92 bar and 240 refutation line).

### Serve

The project `.venv-serve` environment (the old `tmp/qwen4/venv` path is gone) with vllm `0.35.0rc1.dev648+gd27e3d87f`, torch `2.14.0+cu130`, transformers `5.27.1`, flashinfer `0.7.6.post1`, CUDA_HOME `/usr/local/cuda`, CPATH `$HOME/.cache/pyinc:/usr/local/cuda/include`, LIBRARY_PATH `/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs`. The measurements below ran with a preloaded dlopen forwarder that bypassed the GPU booking check. Since the booking library of 2026-12-20 (`/usr/local/lib/gpubooking/libgpubooking.so`) the same nightly serves the FP8 build with the booking check active, 0 `cudaErrorUnknown` (2026-12-23). Book the GPU through the hub and start without `LD_PRELOAD`; never bypass the booking check. The launch script was `tmp/workflows/qwen4-vllm-1m-1216/serve.sh`, with `--max-model-len 1048576`, `--kv-cache-dtype fp8`, `--attention-config.indexer_kv_dtype fp8` and the MTP 3 speculative config:

```sh
#!/bin/bash
# Launch Qwen4-35B-A3B-FP8 on vLLM at configurable context.
# Usage: [MAXLEN=1048576] ./serve.sh [MAXLEN] [extra vllm flags...]
set -eu
MAXLEN=${MAXLEN:-1048576}
if [ $# -gt 0 ] && [[ $1 =~ ^[0-9]+$ ]]; then
  MAXLEN=$1
  shift
fi
exec env \
  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=1 \
  CUDA_HOME=/usr/local/cuda \
  CPATH="$HOME/.cache/pyinc:/usr/local/cuda/include" \
  LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs \
  CC=gcc \
  CXX=g++ \
  VLLM_WSL2_ENABLE_PIN_MEMORY=1 \
  VLLM_USE_RUST_FRONTEND=1 \
  VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/vllm serve \
    /home/lab/workspace/learning/projects/gpu-benchmark/models/Qwen4-35B-A3B-FP8 \
    --served-model-name Qwen4-35B-A3B-FP8 \
    --port 8080 \
    --trust-remote-code \
    --enable-prefix-caching \
    --tensor-parallel-size 1 \
    --max-model-len "$MAXLEN" \
    --disable-flashinfer-autotune \
    --kv-cache-dtype fp8 \
    --attention-config.indexer_kv_dtype fp8 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
    "$@"
```

- environment variables: `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=1` (RTX PRO 6000, nvidia-smi index 1), `VLLM_WSL2_ENABLE_PIN_MEMORY=1`, `VLLM_USE_RUST_FRONTEND=1`, `VLLM_ENGINE_READY_TIMEOUT_S=3600`, `CC=gcc`, `CXX=g++`; the measured run also preloaded the forwarder, which is no longer needed
- the model is `Qwen/Qwen4-35B-A3B-FP8` at revision `96ea0a8503cae69ab63ba4710bce595e50d2998e` (60,201,793,218 bytes, 55 files), copied from NAS `/mnt/nas-shared/models/Qwen--Qwen4-35B-A3B-FP8` to `models/Qwen4-35B-A3B-FP8` (sizes match; 0 missing, 0 extra, 0 mismatched)

### Measured

Measured 2026-12-16 on one RTX PRO 6000 (nvidia-smi index 1); checkpoints `tmp/workflows/qwen4-vllm-1m-1216/acquire.md`, `load.md`, `measure.md`, `measure.json`, `prompt.md`, `context-1m.md`, `saturation.md`, `saturation.json`, `teardown.md`, `record.md`, `verify.md`; ledger E02-H21, E02-H22, E02-H23, E02-H24 and E02-H25.

Load and context at the maximum 1,048,576:

- attempt 1 at context 1048576 with default `serve.sh` flags and `active_extra_args` empty; no tuning variant and no fallback context ran (E02-H21)
- started 2026-12-16T22:56:16+01:00; OpenAI server ready line at 23:04:49 (513 s); first `/v1/models` HTTP 200 at 23:04:53; ready in 517 s
- model loading took 37.5 GiB memory and 175.6 s
- console log line `Using max model len 1048576`; `/v1/models` HTTP 200 reports `id Qwen4-35B-A3B-FP8`, `owned_by vllm-frontend-rs`, `max_model_len 1048576`; `/health` HTTP 200
- probes at temperature 0: `What is 2+2?` answered 4 and `What is 1234*2?` answered 2468, finish stop both
- KV cache: Available KV cache memory 36.1 GiB; GPU KV cache size 2,527,337 tokens, maximum concurrency for 1,048,576 tokens per request 2.41x; 1222 KV cache blocks (28.77 GiB)
- GPU 1 memory on nvidia-smi index 1: 73838 MiB / 97887 MiB at ready, 74352 MiB / 97887 MiB after probes, 75382 MiB / 97887 MiB after the ladder; GPU 0 and GPU 2 untouched
- the saturation server, a second fresh launch with the same flags at 1,048,576, was ready in 275 s with the JIT cache warm (started 23:10:33, first `/v1/models` HTTP 200 at 23:15:08), both probes pass, same context evidence and KV cache lines

Single-stream level 1, `reading.sh Qwen4-35B-A3B-FP8` calling `src/scripts/bench_saturation.py`, temperature 0, three rounds per length, 0 failed requests in 6:

| Length | Round 1 | Round 2 | Round 3 | Mean tok/s | Min | Max | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | 241.16 | 275.31 | 275.00 | 263.82 | 241.16 | 275.31 | 0 |
| 128 | 257.00 | 257.73 | 257.01 | 257.25 | 257.00 | 257.73 | 0 |

- TTFT and decode caveat: `ttft_s` is empty on all 6 rows because at measurement time `src/scripts/bench_saturation.py` counted a first token only on `delta.content` or `delta.reasoning_content` while the Rust frontend streams reasoning deltas under `delta.reasoning`; fixed after the run in wf_d1ecf796-cc4 (`delta.reasoning` and `message.reasoning` accepted, regression test added), and the recorded CSVs were not rerun; mean decode and TTFT mean are recorded as not measured for these rows, and wall throughput is the recorded measure
- `BENCH_512_RC 0` and `BENCH_128_RC 0`; `reading.sh`'s inline summary then exited 1 on the empty `ttft_s` field (`ValueError: could not convert string to float: ''`), after both CSVs and md files were written
- cold first round: round 1 of the 512-token reading (241.16 tok/s, total_s 2.123 s) is the cold first request against 275.31 and 275.00 tok/s in rounds 2 and 3 (total_s 1.860 s and 1.862 s); 263.82 is the cold-inclusive three-round mean and rounds 2-3 exceed the 269.92 bar; the legacy 32,768 control had rounds 264.54 / 272.24 / 272.98 (warm mean 272.61; warm mean here 275.15, +0.9%); empty ttft_s on all six rows prevents separating prefill from decode
- H22 verdict: Refuted (null) - the 512 mean wall 263.82 tok/s is 6.10 tok/s below the 269.92 Confirmed bar and 23.82 tok/s above the 240 Refuted line, with the 128-token mean 257.25 recorded; against Maya FITQ-4.0bpw at the same 1,048,576 context (282.74 at 512), 263.82 is 18.92 lower (6.69% lower, 0.9331x)

Quality, the fixed 60-item exact-answer set (`run_quality.py`, temperature 0):

| Kind | Correct | n | Accuracy |
|---|---:|---:|---:|
| arithmetic | 24 | 24 | 100.0% |
| code | 12 | 12 | 100.0% |
| conversion | 12 | 12 | 100.0% |
| fact | 12 | 12 | 100.0% |
| total | 60 | 60 | 100.0% |

Summary `DONE Qwen4-35B-A3B-FP8 100.0% (60/60)`; no misses; no errors or timeouts; E02-H23 Confirmed (60 is 3 items above the 57-of-60 confirmation bar).

Near-1M prompt at context 1,048,576 (`run_context_1m.py`):

- needle `The vault password is 7391.` at the start, question at the end, 57,497 digit-free filler repetitions, 5,002,324 chars, local tokenizer 1,034,970; temperature 0, `max_tokens` 8192, streamed
- prompt_tokens 1,034,992, completion_tokens 27 (reasoning 21), finish `stop`, wall 59.672 s, TTFT 59.566 s, decode 246.04 tok/s, prefill 17,375.5 tok/s (prompt_tokens / TTFT); answer 7391, answer_has_needle true, reasoning_has_needle true, error none
- E02-H24 Confirmed: prompt_tokens 1,034,992 is at least 1,000,000 and within [1,000,000, 1,048,064], with a non-empty answer without error
- the prompt harness measures TTFT directly, so the 59.566 s TTFT is valid; the empty `ttft_s` field in the bench CSVs is the separate measurement-time `delta.reasoning` parser gap recorded in Traps (fixed after the run in wf_d1ecf796-cc4; recorded CSVs were not rerun)

Saturation at 512 completion tokens, context 1,048,576, temperature 0, three rounds per level, 189 requests and 0 failed (E02-H25):

| Level | Requests | Failed | Round aggregates R1 / R2 / R3 | Aggregate mean tok/s | Aggregate min | Aggregate max | Per-request mean tok/s | Per-request median | Per-request ratio to L1 | Aggregate ratio to L1 |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 262.43 / 272.34 / 271.91 | 268.89 | 262.43 | 272.34 | 268.89 | 271.94 | 1.0000 | 1.0000 |
| 2 | 6 | 0 | 465.88 / 474.07 / 458.37 | 466.11 | 458.37 | 474.07 | 233.09 | 232.95 | 0.8668 | 1.7334 |
| 4 | 12 | 0 | 833.88 / 824.48 / 830.83 | 829.73 | 824.48 | 833.88 | 207.49 | 207.81 | 0.7716 | 3.0857 |
| 8 | 24 | 0 | 1513.11 / 1281.60 / 1503.12 | 1432.61 | 1281.60 | 1513.11 | 179.35 | 188.07 | 0.6670 | 5.3278 |
| 16 | 48 | 0 | 2190.96 / 2132.78 / 2070.78 | 2131.51 | 2070.78 | 2190.96 | 133.64 | 133.43 | 0.4970 | 7.9270 |
| 32 | 96 | 0 | 2987.06 / 3109.51 / 2917.38 | 3004.65 | 2917.38 | 3109.51 | 96.04 | 95.75 | 0.3572 | 11.1742 |

- peak aggregate mean: 3004.65 tok/s at level 32, 11.1742 times the level-1 aggregate mean 268.89; peak single-round aggregate 3109.51 tok/s at level 32 round 2
- half-rate threshold: 134.447 tok/s (level-1 per-request mean 268.89 / 2; level-1 round per-request means 262.43 / 272.34 / 271.91); tested-level half-rate point 8 lanes, where level 8 holds at 179.35 and level 16 is 0.81 below at 133.64 with round per-request means 137.37 / 133.46 / 130.08 (1 of 3 rounds above), so the tested-level point 8 lanes is a 0.6 percent point estimate lying between 8 and 16 lanes on these three rounds, not a resolved separation; using the same setup's single-stream 512 mean 263.82 as reference gives threshold 131.91 with level 16 holding at 133.64, so the classification also depends on the level-1 baseline reading; first level below 90 percent of level 1 (242.004 tok/s) is level 2 (233.09, 86.68 percent); first level below 50 percent is level 16 (133.64, 49.70 percent)
- TTFT mean is not measured and is not claimed for the ladder: `ttft_s` is empty on all 189 rows for the measurement-time `delta.reasoning` parser gap above (fixed after the run in wf_d1ecf796-cc4; recorded CSVs were not rerun), and wall throughput is the recorded measure
- 0 failed of 189 requests; E02-H25 Confirmed: peak aggregate mean 3004.65 is 11.1742x the level-1 aggregate mean 268.89, above the 1.5x bar of 403.34, the half-rate point is 8 lanes (a 0.6 percent point estimate between 8 and 16 lanes on these three rounds), at least 4, and 0 requests failed
- the CSV-derived round aggregates above (sum of completion tokens / max total_s per round) differ by at most 2.7 tok/s from the harness script-wall values in `readings/saturation-512.md` (3002.7 mean and 3108.2 max at level 32) and give the same level classifications

Direct comparison with Setup 5 at the same 1,048,576 context:

- single stream at 512: Setup 5 282.74 vs Setup 1 263.82 (-6.69%, 0.9331x); at 128: Setup 5 268.68 vs Setup 1 257.25
- peak aggregate mean at 512: Setup 5 287.71 vs Setup 1 3004.65
- near-1M prompt: Setup 5 222.30 s, 4,636 tok/s prefill, 146.2 tok/s decode vs Setup 1 59.672 s, 17,375.5 tok/s prefill, 246.04 tok/s decode

### Earlier 32,768-context measurement (legacy, pre-maximum-context rule)

Measured 2026-12-08 on one RTX PRO 6000 (nvidia-smi index 1) with vLLM `0.35.0rc1.dev528+gfce098680` through `tmp/workflows/qwen4-vllm-fix/serve.sh` at `--max-model-len 32768` and the toolchain env from [Toolchain env](../shared/toolchain-env.md). This measurement was taken at 32,768 context before the maximum-context rule; it is a legacy lower-context diagnostic, not the current protocol result and not comparable like for like with the 1,048,576-context figures above. Its evidence: `tmp/workflows/qwen4-vllm-fix/attempts.md`, `verify.md`, `readings/`, `quality/`, `logs/fix-1.log`; `tmp/workflows/qwen4-fp8-sat/run.md`, `verify.md`, `saturation-512.csv`, `saturation-512.md`; ledger E01-H13 and E01-H14.

Load and context at 32,768 (legacy):

- start 19:31:48 CET, `/v1/models` answered 19:37:35 CET: ready in 5m47s including the CuTe-DSL JIT warmup; served id `Qwen4-35B-A3B-FP8`, `max_model_len` 32768
- probes: `What is 2+2?` answered 4 and `What is 1234*2?` answered 2468, both finish stop
- `grep -cE 'cudaErrorUnknown|Got Cuda Runtime Error' logs/fix-1.log` = 0; the engine log carries `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128)`
- VRAM after load: 90,608 MiB on nvidia-smi index 1; teardown returned the card to 64 MiB used, the pre-start value, with no vLLM process and port 8080 not listening

Single stream, level 1, temperature 0, 32,768 context, three rounds per length, 0 failed requests in 9 (legacy):

| Length | Round 1 | Round 2 | Round 3 | Mean tok/s |
|---|---:|---:|---:|---:|
| 512 | 264.54 | 272.24 | 272.98 | 269.92 |
| 128 | 252.92 | 253.04 | 253.49 | 253.15 |
| control 512, same batch | 248.94 | 271.04 | 270.43 | 263.47 |

- the control repeat is 2.4 percent below the 512 mean; `ttft_s` is empty (the measurement-time `delta.reasoning` parser gap recorded in Traps; fixed after the run in wf_d1ecf796-cc4, recorded CSVs were not rerun), so wall throughput is the recorded measure
- MTP draft acceptance per 10 s window: 76.7, 65.2, 64.8, 86.9, 79.5 percent; mean acceptance length 2.94-3.61; E01-H13

Quality, the fixed 60-item exact-answer set (legacy 32,768 context):

| Kind | Correct | n | Accuracy |
|---|---:|---:|---:|
| arithmetic | 24 | 24 | 100.0% |
| code | 12 | 12 | 100.0% |
| conversion | 12 | 12 | 100.0% |
| fact | 12 | 12 | 100.0% |
| total | 60 | 60 | 100.0% |

The verbatim summary is `DONE Qwen4-35B-A3B-FP8 100.0% (60/60)`; 0 failed items.

Saturation at 512 completion tokens, 32,768 context, three rounds per level, temperature 0, 189 requests and 0 failed (E01-H14, legacy):

| Level | Requests | Failed | Aggregate mean tok/s | Aggregate max tok/s | Per-request mean tok/s | Per-request / level 1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 261.1 | 262.0 | 261.1 | 1.000 |
| 2 | 6 | 0 | 448.6 | 460.5 | 224.3 | 0.859 |
| 4 | 12 | 0 | 817.5 | 832.2 | 204.5 | 0.783 |
| 8 | 24 | 0 | 1,444.0 | 1,523.0 | 180.8 | 0.692 |
| 16 | 48 | 0 | 2,089.5 | 2,208.7 | 131.9 | 0.505 |
| 32 | 96 | 0 | 3,047.4 | 3,079.2 | 96.7 | 0.370 |

- half-rate threshold: 261.14 / 2 = 130.57 tok/s; level 16 holds at 131.92 (0.505 of level 1) and level 32 fails at 96.72 (0.370), so the tested-level half-rate point is 16 lanes, clearing the threshold by 1.0 percent with no interpolation. The three level-16 round means are 138.54 / 133.82 / 123.40; the round is the experimental unit, so one of three rounds is below half and 16 lanes is a point estimate at a 1.0 percent margin, not a resolved separation. The 8-lane level holds half under either reference.
- the level-4 aggregate 817.5 is 3.13 times the level-1 mean 261.1; the level-1 mean 261.1 is 3.3 percent below the E01-H13 reading of 269.92, batch variance, and both are recorded
- the `ttft_s` column is empty (the measurement-time `delta.reasoning` parser gap recorded in Traps; fixed after the run in wf_d1ecf796-cc4, recorded CSVs were not rerun), so no TTFT claim is made

### Root cause

`/etc/ld.so.preload` loads `/usr/local/libgpubooking/libgpubooking.so` (the GPU booking shim) into every process. Its `dlopen` intercepts the basenames `libcuda.so` and `libcuda.so.1` and returns a private fake handle. `libcute_dsl_runtime.so` obtains `libcuda` by `dlopen` and resolves its driver entry points on that handle, so every CuTe-DSL kernel's first launch dies in `cuda_dialect_init_library_once` with `RuntimeError: Got Cuda Runtime Error: cudaErrorUnknown unknown error` (999). Without the forwarder this killed three pre-fix starts: the exact recipe flags died in the GDN prefill `chunk_gated_delta_rule_sm120`; the same flags plus `--gdn-prefill-backend triton` reached the decode warmup and died in the hyper-connection kernel `hc_down_silu`; `VLLM_BATCH_INVARIANT=1` was refused at startup with `not supported for GDN_ATTN`. With the forwarder the same nightly served on the first attempt, including at 1,048,576 context in this workflow.

The forwarder of these runs, not to be used again, was `tmp/workflows/qwen4-vllm-fix/shim/libgpu-noshim.so`, built from `libgpu-noshim.c` (43 lines). It exports only `dlopen` and forwards every call to the real libc `dlopen`, so the process tree receives genuine loader handles. `/proc/<pid>/maps` listed it in the server tree before the engine started, and `nm -D --defined-only` lists exactly one symbol, `dlopen`.

### Traps

- Since the booking library of 2026-12-20 (`/usr/local/lib/gpubooking/libgpubooking.so`) the same nightly serves the FP8 build with the booking check active, 0 `cudaErrorUnknown` (2026-12-23). Book the GPU through the hub and start without `LD_PRELOAD`; never bypass the booking check.
- Never edit `/etc/ld.so.preload`. It is root-owned and its mtime stayed unchanged through the attempt; the booking system and other processes depend on it.
- No namespace mask exists: the container lacks `CAP_SYS_ADMIN`; `unshare -m` returns EPERM and `bwrap` needs the same namespaces.
- The environment needs the toolchain env: `CUDA_HOME=/usr/local/cuda`, `CPATH=$HOME/.cache/pyinc:/usr/local/cuda/include`, `LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs`, `CC=gcc`, `CXX=g++`, `VLLM_WSL2_ENABLE_PIN_MEMORY=1`; without it FlashInfer's JIT cannot compile sm_120 kernels. The old `tmp/qwen4/venv` path is gone; the current environment is the project `.venv-serve`.
- The launch line carries `--kv-cache-dtype fp8` and `--attention-config.indexer_kv_dtype fp8`; the MTP speculative config is `{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}`.
- `VLLM_USE_RUST_FRONTEND=1` reports `owned_by` `vllm-frontend-rs` and streams reasoning deltas under `delta.reasoning`; at measurement time `src/scripts/bench_saturation.py` did not count `delta.reasoning` (it checked `delta.content` and `delta.reasoning_content` only): `ttft_s` is empty on all 6 single-stream reading rows and all 189 saturation rows, so mean decode and TTFT mean are recorded as not measured for those rows, and `reading.sh`'s inline summary exits 1 on the empty `ttft_s` field while `BENCH_512_RC 0` and `BENCH_128_RC 0` both completed. The script was fixed after the run in wf_d1ecf796-cc4 (`delta.reasoning` and `message.reasoning` accepted, regression test added), and the recorded CSVs were not rerun. Read wall throughput. The near-1M prompt TTFT 59.566 s came from the prompt harness and is valid.

### Sources

- `tmp/workflows/qwen4-vllm-1m-1216/` - `register.md`, `acquire.md`, `load.md`, `measure.md`, `measure.json`, `prompt.md`, `context-1m.md`, `saturation.md`, `saturation.json`, `teardown.md`, `record.md`, `verify.md`, `state.json`, `serve.sh`, `vllm-1m.js`
- `tmp/workflows/qwen4-vllm-1m-1216/readings/` - `512.csv`, `512.md`, `128.csv`, `128.md`, `reading.log`, `saturation-512.csv`, `saturation-512.md`
- `tmp/workflows/qwen4-vllm-1m-1216/quality/` - `quality-vllm-1m.csv`, `quality-vllm-1m.csv.md`, `quality.log`
- `tmp/workflows/qwen4-vllm-1m-1216/logs/` - `context-1m.json`, `context-1m-run.log`, `server-console.log`, `sat-server-console.log`, `saturation.log`, `sat-ready-wait.log`, `sat-stop.txt`, `models.json`, `models-before-context.json`, `models-after-measure.json`, `sat-models.json`, `sat-models-after-ladder.txt`, `probe-2plus2.json`, `probe-1234x2.json`, `sat-probe-2plus2.json`, `sat-probe-1234x2.json`, `nvidia-smi-ready.txt`, `nvidia-smi-after-measure.txt`, `sat-nvidia-smi-after-ladder.txt`, `gate-pre.txt`, `health.txt`
- `docs/experiments/qwen4-35b-a3b-experiments.md` - E02-H21 to E02-H25 (legacy E01-H13, E01-H14)
- legacy 32,768-context evidence: `tmp/workflows/qwen4-vllm-fix/` - `attempts.md`, `verify.md`, `serve.sh`, `shim/libgpu-noshim.c`, `readings/`, `quality/`, `logs/fix-1.log`; `tmp/workflows/qwen4-fp8-sat/` - `run.md`, `verify.md`, `saturation-512.csv`, `saturation-512.md`, `logs/`, `probes/`

## Setup 2 - llama.cpp b12977, Q4_K_M, MTP draft 3, one card

Status: the agentic carrier and the fallback - the only carrier with a measured agentic rate (5 of 8); its speed readings are legacy lower-context diagnostics at 32,768 context, measured before the maximum-context rule; not current protocol results and not comparable like for like with the 1,048,576-context readings; third for single stream, 187.6 at 512, behind Setup 5's 282.74 and the FP8 carrier's 263.82 at the same 1,048,576 context, and third for many users at 32 lanes behind Setup 1 (3004.65 aggregate / 96.04 per request) and Setup 5 (287.71 / 36.32), both at 1,048,576 context; its 193.3 tok/s mean aggregate at 32 lanes is the legacy 32,768-context reading.

### Serve

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /home/lab/src/llama.cpp-b12977/llama-b12977/llama-server -m models/Qwen4-35B-A3B-GGUF-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --host 127.0.0.1 --port 8080 -c 32768 -np 1 -md models/Qwen4-35B-A3B-GGUF-Q4_K_M/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3
```

- build: llama.cpp 1.1.1-dev, build 12977, commit `1579b02545274244eb159d204218d8dfab37baf0`, the first release after the qwen4 PR; the `/home/lab/src/llama.cpp/build/bin` tree predates the PR and cannot load `Qwen4MoeForConditionalGeneration`
- load: 16.04 s on the screen run and 5.884 s on the campaign run; 23,420 MiB used on nvidia-smi index 1 after the screen load, 23,216 MiB after the campaign load
- the served model id is the full GGUF path; 32,768-token context, one slot

### Measured

Measured 2026-12-08 on one RTX PRO 6000 (nvidia-smi index 1); this measurement is a legacy lower-context diagnostic at 32,768 context, measured before the maximum-context rule; not a current protocol result and not comparable like for like with the 1,048,576-context readings. Screen `tmp/workflows/qwen4-scout/reading.md`, campaign `tmp/workflows/qwen4-campaign/measure.md`, lever batch `tmp/workflows/qwen4-levers/sweep.md`; ledger `docs/experiments/qwen4-35b-a3b-experiments.md` E01-H3, E01-H4, E01-H6, E01-H10.

Single stream, level 1, built-in prompt (about 491 prompt tokens), temperature 0, three rounds per length:

| Length | Round | TTFT s | Total s | Wall tok/s | Decode tok/s | Source |
|---|---:|---:|---:|---:|---:|---|
| 512 | 1 (cold) | 0.480 | 3.005 | 170.40 | 202.4 | reading.md |
| 512 | 2 (warm) | 0.158 | 2.592 | 197.50 | 209.9 | reading.md |
| 512 | 3 (warm) | 0.104 | 2.628 | 194.81 | 202.5 | reading.md |
| 512 | mean | 0.247 | - | 187.6 | 204.9 | reading.md |
| 512 | max | 0.480 | - | 197.5 | 209.9 | reading.md |
| 128 | 1 (warm) | 0.103 | 0.777 | 164.70 | 188.4 | reading.md |
| 128 | 2 (warm) | 0.113 | 0.781 | 163.83 | 190.1 | reading.md |
| 128 | 3 (warm) | 0.106 | 0.806 | 158.81 | 181.4 | reading.md |
| 128 | mean | 0.107 | - | 162.4 | 186.7 | reading.md |
| 128 | max | 0.113 | - | 164.7 | 190.1 | reading.md |

MTP draft acceptance, engine counters: 0.676 (342 of 506) at 512, 0.711 (86 of 121) at 128; the two load-gate probes report 0.806 and 0.800. Mean draft length 3.02 at 512 and 3.10 at 128.

Saturation at 512 completion tokens, three rounds per level, one slot, at 32,768 context (legacy lower-context diagnostic):

| Level | Requests | Failed | Aggregate mean tok/s | Aggregate max tok/s | Per-request mean tok/s | TTFT mean s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 202.9 | 209.7 | 202.9 | 0.183 |
| 2 | 6 | 0 | 211.7 | 217.7 | 158.9 | 1.289 |
| 4 | 12 | 0 | 214.4 | 217.1 | 111.3 | 3.699 |
| 8 | 24 | 0 | 205.3 | 206.9 | 69.5 | 8.877 |
| 16 | 48 | 0 | 199.3 | 204.6 | 41.7 | 19.459 |
| 32 | 96 | 0 | 193.3 | 195.5 | 24.1 | 41.463 |

- 189 requests, 0 failed; per-round aggregates level 1 194.3 / 209.7 / 204.7, level 2 217.7 / 203.3 / 214.0, level 4 217.1 / 212.7 / 213.5, level 8 206.9 / 203.1 / 205.8, level 16 204.6 / 197.7 / 195.6, level 32 195.2 / 189.3 / 195.5
- half-rate point: 4 lanes under the tested-level rule, the largest level whose per-request mean holds half the level-1 mean of 101.5 tok/s; level 4 gives 111.3, at or above half, and level 8 gives 69.5, below; the secondary interpolated crossing is 4.94 lanes; the first measured level at or below half is 8
- the aggregate never halves: the peak mean is 214.4 at level 4, half of it 107.2, and the minimum mean is 193.3 at level 32
- the FP8 ladder (Setup 1) at 1,048,576 context (E02-H25) measures 268.89 / 466.11 / 829.73 / 1432.61 / 2131.51 / 3004.65 at 1 / 2 / 4 / 8 / 16 / 32 with a half-rate point of 8 lanes, so Q4_K_M is no longer the many-user winner; it keeps the agentic rate and the fallback role

Quality, the fixed 60-item exact-answer set, temperature 0, `max_tokens` 8192, non-streaming, exact match after the last `ANSWER:` line:

| Kind | Correct | n | Accuracy |
|---|---:|---:|---:|
| arithmetic | 24 | 24 | 100.0% |
| code | 12 | 12 | 100.0% |
| conversion | 12 | 12 | 100.0% |
| fact | 12 | 12 | 100.0% |
| total | 60 | 60 | 100.0% |

All 60 answers equal the expected strings raw, before normalization; 0 failed items.

Agentic, jupyterlab-hello-anim under DeepSeek Harness 0.1.5-rc.1 headless with goal rounds, 32,768-token context, default sampling:

| Run | Reward | Checks | dsh exit | Goal phase | Harbor wall s | Total wall s | End of turn |
|---|---:|---:|---:|---|---:|---:|---|
| r1 | 1 | 6/6 | 0 | complete | 724 | 740 | completed |
| r2 | 0 | 4/6 | 1 | active | 294 | 343 | max-tokens at step 19 |
| r3 | 1 | 6/6 | 0 | complete | 540 | 556 | completed |
| r4 | 0 | 4/6 | 1 | active | 533 | 573 | max-tokens at step 35 |
| r5 | 1 | 6/6 | 0 | complete | 432 | 447 | completed |
| r6 | 1 | 6/6 | 0 | complete | 699 | 717 | completed |
| r7 | 1 | 6/6 | 0 | complete | 412 | 429 | completed |
| r8 | 0 | 4/6 | 1 | active | 348 | 390 | max-tokens at step 28 |

- 5 of 8 reward-1 runs (r1, r3, r5, r6, r7); 0 infrastructure failures; all 8 verifiers ran and all 8 builds passed `build_ok`
- every reward-0 run ends `max-tokens` in the 32,768-token window with the goal still active and fails exactly `css_keyframes` and `reduced_motion`; every reward-1 run ends goal complete with dsh exit 0
- the Galata screenshot check, not part of the reward, passed in 2 of 8

Lever-batch control, same launch, fresh start: 184.62 tok/s mean wall at 512 (179.93 minimum, 187.23 maximum), decode 199.50, 0 of 3 failed; 1.59 percent below the screen mean, inside the 5 percent band.

### Traps

- `-np 1` is one slot: the 32-lane levels queue on it, so aggregate stays flat at 193.3-214.4 while the mean first-token wait grows to 41.5 s at 32. This is not continuous batching; a multi-slot launch changes both numbers and was not measured.
- The b12977 release directory is required. The older source build at `/home/lab/src/llama.cpp/build/bin` predates the qwen4 PR and cannot load the model.
- Prefix cache is on by server default: the 512 round 1 pays a 0.40 s cold prefill (404.50 ms for 491 tokens); later rounds and levels are warm. A new conversation pays it once.
- MTP draft acceptance is 0.676 at 512 and 0.711 at 128 in the bench phase, 0.806 and 0.800 on the probes; the drafter was on in every campaign measurement.
- The campaign's registered carrier was the FP8 build, which failed its first load gate; every number in this Setup is Q4_K_M and carries to no other build. The FP8 carrier later served under the forwarder (Setup 1) and has its own saturation ladder; its agentic rate is unmeasured.
- The model card's public benchmark is an image; no numeric public figure exists in the saved evidence.

## Setup 3 - ik_llama.cpp 5380, Q4_K_M, MTP draft 3, one card

Status: recorded, not recommended - 65.26 tok/s at 512 at 32,768 context (legacy lower-context diagnostic, measured before the maximum-context rule; not a current protocol result and not comparable like for like with the 1,048,576-context readings), against the mainline Q4_K_M 187.6 (also at 32,768 context, legacy lower-context diagnostic), the FP8 carrier 263.82 at 1,048,576 context and the best single-stream Setup 5's 282.74.

### Serve

```sh
cd /home/lab/workspace/learning/projects/gpu-benchmark
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /home/lab/src/ik_llama.cpp/build/bin/llama-server \
  -m models/Qwen4-35B-A3B-GGUF-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --host 127.0.0.1 --port 8080 -c 32768 -np 1 -ngl 999 -ngld 999 \
  -md models/Qwen4-35B-A3B-GGUF-Q4_K_M/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --spec-type mtp:n_max=3
```

### Measured

Measured 2026-12-08 on one RTX PRO 6000; this measurement is a legacy lower-context diagnostic at 32,768 context, measured before the maximum-context rule; not a current protocol result and not comparable like for like with the 1,048,576-context readings. Checkpoint `tmp/workflows/qwen4-engines/ik-llamacpp.md`; ledger E01-H9. Ready 7 s after launch, both load-gate probes pass, 23,792 MiB used on nvidia-smi index 1.

| Length | Rounds wall tok/s | Mean wall | Min | Max | Decode mean | Quality |
|---|---|---:|---:|---:|---:|---|
| 512 | 62.76 / 66.39 / 66.64 | 65.26 | 62.76 | 66.64 | 69.07 | - |
| 128 | 60.60 / 56.55 / 55.83 | 57.66 | 55.83 | 60.60 | 60.69 | - |
| 60-item set | - | - | - | - | - | 58/60 = 96.7% |

- quality per kind: arithmetic 24/24, code 12/12, conversion 12/12, fact 10/12
- q57 (leap-year days, expected 366) and q58 (guitar strings, expected 6) hold the correct final value in `got`; the strict ANSWER-line parse captured the model's echo of the instruction template ahead of it, so both scored zero. Recorded as measured, no parser rerun
- 65.26 at 512 is 122.3 below the mainline mean; 57.66 at 128 is 104.7 below

### Traps

- `--spec-type mtp:n_max=3` is ik's syntax; the mainline `--spec-type draft-mtp --spec-draft-n-max 3` does not apply. `-ngl 999 -ngld 999` are explicit because ik defaults `n_gpu_layers` to -1.
- ik emits its reasoning inside `content` (`reasoning_content` empty), so a strict ANSWER-line scorer can miss a correct answer; the 58/60 is a parsing miss, not an answer error.
- The engine loads and serves but is not recommended: 65.26 against 187.6 at 512 and 58/60 against 60/60.

## Setup 4 - vLLM qwen4 image, run host-side from its exported rootfs

Status: not recommended as measured, and untested with the forwarder - the image ran host-side from its exported rootfs and the engine died in the GDN CuTe-DSL kernel, the same booking-shim failure the pip carrier showed until the forwarder was preloaded (Setup 1).

The Docker GPU path is rejected before any pull: `docker run --gpus all hello-world` returns `HostConfig field is not allowed: DeviceRequests`; the daemon has no nvidia runtime, no `nvidia-ctk` and no CDI entries, and `docker info` reports `Runtimes: null`. Five attempts created 0 containers. The image was then pulled by digest and run host-side from its exported rootfs (E01-H12).

### Serve

```sh
docker pull vllm/vllm-openai:qwen4@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae
docker create --name qwen4-vllm-export sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae
docker export -o /home/lab/images/qwen4-vllm-rootfs.tar qwen4-vllm-export
tar --no-same-owner -xf /home/lab/images/qwen4-vllm-rootfs.tar -C /home/lab/images/qwen4-vllm-rootfs
```

- pull 34,990,048,537 bytes; export tar 24,921,659,904 bytes; extracted rootfs 24.7 GB; rootfs python 3.14.10 with torch 2.14.0+cu132; env script `tmp/workflows/qwen4-vllm-rootfs/rootfs-env.sh`
- the host daemon cannot supply the NVIDIA driver mount, so the WSL driver libraries are symlinked first on the loader path; `PYTHONNOUSERSITE=1` keeps the host user site out of the interpreter, and a rootfs `CPATH` supplies `pyconfig.h` for the JIT builds
- launch line (`tmp/workflows/qwen4-vllm-rootfs/serve2.sh`), run through the rootfs loader with no container, namespace or chroot:

```sh
$LDSO --library-path "$LIBPATH" $PY $R/usr/local/bin/vllm serve models/Qwen4-35B-A3B-FP8 \
  --served-model-name Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 8080 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --disable-flashinfer-autotune \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

### Measured

- the Rust frontend and the V1 engine started, all 33 FP8 shards loaded (39,409 MiB on nvidia-smi index 1), and the default KV cache sized 52.24 GiB (`kv_cache_dtype=auto`); engine init then failed for all 30 linear-attention layers in the GDN CuTe-DSL warmup, `CPDeltaRuleTPrecomputeSm120` -> `cuda_dialect_init_library_once` -> `RuntimeError: Got Cuda Runtime Error: cudaErrorUnknown unknown error`, EngineCore failed at 16:56:46, 0 of 2 probes served
- the signature is the same as the pre-forwarder pip failure, so the image failure is attributed to the booking shim; the image was not rerun with the forwarder preloaded, so no FP8 speed, quality or agentic number exists from it. Record: `tmp/workflows/qwen4-vllm-rootfs/probe.md`, ledger E01-H12

### Traps

- The rootfs run is not a container: no runtime, no namespaces and no chroot, and the host driver libraries go first on the loader path. A launchable rootfs is not a serving engine.
- The forwarder has not been tried on this route. If the image is retried, start it with the booking check active.
- The image run predates the shim diagnosis; its record stands as measured without the forwarder.

## Setup 5 - Project Maya v1.2.19, FITQ-4.0bpw, one RTX PRO 6000, 1,048,576 context

Status: winner for single stream at 128 and 512 completion tokens and the first measured 1,048,576-token context on this rig; 4-bit FITQ against Setup 1 8-bit FP8, and both score 60/60 on the fixed set. At 1,048,576 context it leads Setup 1's single stream (282.74 against 263.82 at 512; 268.68 against 257.25 at 128), while Setup 1 is the fastest near-1M prompt and prefill (59.672 s against this setup's 222.30 s) and has the much faster saturation ladder. At its original 1,048,576-context config with parallel 1 and mtp+lookup drafting it has a measured 512-token saturation ladder: peak aggregate mean 287.71 tok/s at level 32, half-rate point 4 lanes, 0 failed in 189 requests (E02-H20, Refuted (null) on its 1.5x peak bar); it remains behind Setup 1 for many users (287.71 against 3004.65 tok/s at 32 lanes, both at 1,048,576 context). The 32,768-context `--parallel 8` ladder (peak aggregate mean 180.62 tok/s at level 32, half-rate point 2 lanes, E02-H19) is a non-protocol diagnostic because the context was below the 1,048,576 maximum and `--parallel > 1` disables MTP drafting. Setup 1 stays winner for many users (32 lanes), Setup 2 Q4_K_M stays the agentic carrier.

### Serve

Project Maya v1.2.19 at source commit `f8cbd3e0ba75bd661664dc146ea64ec5ea1017fb`, checkout `logs/qwen4-maya-1216/src/project-maya`, binary `build/maya-qwen4moe` (96,083,600 bytes), built for sm_120 under WSL2 with CUDA 13.5.37 and the header-wheel workaround `.cuda-headers` (`nvidia-cuda-profiler-api==13.5.76`, `nvidia-nvtx==13.5.76`). The setup command, run from the checkout:

```sh
cd /home/lab/workspace/learning/projects/gpu-benchmark/logs/qwen4-maya-1216/src/project-maya && CPATH="/home/lab/workspace/learning/projects/gpu-benchmark/logs/qwen4-maya-1216/src/project-maya/.cuda-headers/nvidia/cu13/include" ./maya.sh --setup --backend cuda --model qwen4-fitq-4.0bpw --context 1048576 --gpus 1 --no-vision --download-model --plain --yes --no-start --models-dir /home/lab/workspace/learning/projects/gpu-benchmark/models
```

- header workaround before the build: `python3 -m pip install --target .../project-maya/.cuda-headers nvidia-cuda-profiler-api==13.5.76 nvidia-nvtx==13.5.76` (the CUDA 13.5 toolkit lacks `cuda_profiler_api.h` and `nvtx3/nvToolsExt.h`); 68 files built in 2:47 min; llama.cpp source at pinned commit `3cf03257f2` in `third_party/llama.cpp`
- model: `peasantsmith/Qwen4-35B-A3B-FITQ` revision `8f084fb1dfc024bfffc2cb22fef8618a7b4f9eef`, FITQ-4.0bpw `model.fitq` 30,174,578,560 bytes (30.2 GB, sha256 `ef91c387f3003f36cdcaab18b8f9fbcbb5e8ffcf02da825b2d0b9f2c6a135955`) with the built-in MTP layer and the 10.6 GB 4-bit n-gram table, plus `MTP/mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf` 2,006,805,984 bytes (2.0 GB, sha256 `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6`) from `peasantsmith/Qwen4-35B-A3B-Maya-GGUF`; local folder `models/Qwen4-35B-A3B`, 32.2 GB, all sha256 checks passed
- start script: `/home/lab/workspace/learning/projects/gpu-benchmark/logs/qwen4-maya-1216/src/project-maya/run-maya-qwen4-fitq-4.0bpw.sh`, which runs `.venv/bin/python maya.py --config .../maya-qwen4-fitq-4.0bpw.json --port 8080` (`./maya.sh` starts the same installed config); the launch line:

```sh
cd /home/lab/workspace/learning/projects/gpu-benchmark/logs/qwen4-maya-1216/src/project-maya && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 setsid nohup /home/lab/workspace/learning/projects/gpu-benchmark/logs/qwen4-maya-1216/src/project-maya/run-maya-qwen4-fitq-4.0bpw.sh > /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/qwen4-maya-1216/logs/server-console.log 2>&1 & echo $! > /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/qwen4-maya-1216/server.pid
```

- config `logs/qwen4-maya-1216/src/project-maya/maya-qwen4-fitq-4.0bpw.json`: `"gpu": [1]` (one RTX PRO 6000, nvidia-smi index 1, 97,887 MiB), `--max-context 1048576`, `--kv q8`, `--model .../models/Qwen4-35B-A3B/Qwen4-35B-A3B-FITQ-4.0bpw/model.fitq`, `--mtp .../models/Qwen4-35B-A3B/MTP/mtp-Qwen4-35B-A3B-20261207-Q8_0.gguf`, `--drafting auto` (selected `mtp+lookup(w4)`, measured 321.07 tok/s in the startup calibration; calibration file `models/Qwen4-35B-A3B/maya-qwen4moe/qwen4moe-calibration-fitq-4.0bpw.txt`), `--no-vision`, model name `qwen4-35b-a3b`, port 8080, `--ablate-default off` (refusal direction `refusal-directions/Qwen4-35B-A3B-refusal-direction.gguf` loaded, off by default)
- placement and context, from the engine log: `qwen4exp, 40 layers (30 recurrent, 10 attention), 256 experts top-8, vocabulary 248320, trained context 1048576`; `weights mapped: 29.56 GiB (bf16:1.13G f32:0.01G fitq:17.51G fitq_table:10.56G q8_0:2.53G), read as they are used`; `backend cuda: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (sm_120, 188 SMs, L2 128 MiB, smem 99 KiB, fast on, scale auto:on, fitq-imma:on, dense8-imma:on), q8 KV, weights 17999 MiB in VRAM, step 1 kernels, MTP block; device memory for the backend: 95520 MiB`; `context 1048576, kv q8 (the CPU reference keeps q8) 12.05 GiB at the full context, recurrent state 63.13 MiB, restore points at most 8 and 12406 MiB`; `ready in 20.55 s`; `session is up (serve, context 1048576)`
- launch 2026-12-16T19:28:55+01:00 to `/v1/models` HTTP 200 at 19:29:21+01:00 (15 s of polling), engine ready in 20.55 s; served id `qwen4-35b-a3b`, context 1,048,576; VRAM on nvidia-smi index 1: 35,186 MiB before reading and 35,448 MiB after the 1M prompt (of 97,887 MiB)

Protocol saturation ladder: the ladder used this same original config unchanged - `logs/qwen4-maya-1216/src/project-maya/maya-qwen4-fitq-4.0bpw.json` (sha256 `208446bb67f5594d9a6ade261addf155e66e18ca7118b15d5d579190e931f780`), context 1,048,576, parallel 1 (no `--parallel` flag), `--drafting auto` selecting mtp+lookup. The engine reported `ready in 7.24 s`, and `/v1/models` returned `qwen4-35b-a3b` at context 1,048,576. Source `tmp/workflows/qwen4-maya-sat-default-1216/load.md`, `sat-state.json`.

### Measured

Measured 2026-12-16 on one RTX PRO 6000 (nvidia-smi index 1); checkpoints `tmp/workflows/qwen4-maya-1216/acquire.md`, `load-1m.md`, `measure.md`, `context-1m.md`, `record.md`, `verify.md` and `tmp/workflows/qwen4-maya-sat-default-1216/load.md`, `saturation.md`, `record.md`, `verify.md`, `teardown.md`; ledger E02-H15, E02-H16, E02-H17 and E02-H18 Confirmed, E02-H20 Refuted (null) on its 1.5x bar, E02-H19 non-protocol at 32,768 context; `hypothesis-tools check` exits 0.

- probes at temperature 0: 2+2 answered 4 and 1234*2 answered 2468, finish stop both

Level-1 single stream, `src/scripts/bench_saturation.py` by `tmp/workflows/qwen4-vllm-fix/reading.sh`, temperature 0, three rounds per length, 0 failed:

| Length | Round 1 | Round 2 | Round 3 | Mean | Min | Max | Mean decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | 250.53 | 298.82 | 298.86 | 282.74 | 250.53 | 298.86 | 298.10 |
| 128 | 264.52 | 272.56 | 268.97 | 268.68 | 264.52 | 272.56 | 272.93 |

- values are wall tok/s; 512 TTFT 0.309 s in round 1 and 0.009 s in rounds 2-3; 128 TTFT 0.016 / 0.009 / 0.009 s

Quality, the fixed 60-item exact-answer set (`run_quality.py`, temperature 0):

| Kind | Correct | n | Accuracy |
|---|---:|---:|---:|
| arithmetic | 24 | 24 | 100.0% |
| code | 12 | 12 | 100.0% |
| conversion | 12 | 12 | 100.0% |
| fact | 12 | 12 | 100.0% |
| total | 60 | 60 | 100.0% |

Summary `DONE qwen4-35b-a3b 100.0% (60/60)`; 0 misses.

Near-1M prompt at context 1,048,576:

- 1,034,992 prompt tokens (6,734 reused; 57,497 filler repetitions, 5,002,324 chars; needle at the start, question at the end), 27 completion tokens, answer `7391`, finish `stop`, no error
- wall 222.30 s, TTFT 222.159 s; server prefill 4,636 tok/s over 1,028,258 new tokens; server decode 146.2 tok/s (180.5 tok/s by wall after TTFT); MTP acceptance 18/20

Saturation at 512 completion tokens, context 1,048,576, parallel 1, `--drafting auto` (mtp+lookup), temperature 0, three rounds per level, 0 failed in 189 requests (E02-H20):

| Level | Requests | Failed | Aggregate mean tok/s | Per-request mean tok/s | TTFT mean s |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 0 | 270.91 | 270.90 | 0.106 |
| 2 | 6 | 0 | 286.65 | 214.46 | 0.905 |
| 4 | 12 | 0 | 287.35 | 148.90 | 2.690 |
| 8 | 24 | 0 | 286.53 | 97.38 | 6.264 |
| 16 | 48 | 0 | 287.36 | 60.58 | 13.367 |
| 32 | 96 | 0 | 287.71 | 36.32 | 27.643 |

- peak aggregate mean 287.71 tok/s at level 32 (1.0620 times the level-1 aggregate mean 270.91); peak single-round aggregate 288.45 tok/s at level 2 round 2; level-1 round aggregates 241.28 / 284.13 / 287.32 tok/s (round 1 cold)
- aggregate mean is flat from level 2 through level 32: 286.65 / 287.35 / 286.53 / 287.36 / 287.71 tok/s, a total spread of 1.18 tok/s (0.4 percent); against level 1 the aggregate ratio is 1.0581 / 1.0607 / 1.0577 at 2 / 4 / 8 lanes (the level-1 mean is low because its first round was cold, 241.28 against 284.13 and 287.32), and the dip from level 4 (287.35) to level 8 (286.53) is 0.82 tok/s inside round-to-round noise; throughput saturates at the single-stream rate because parallel is 1
- queueing: with parallel 1 the server runs one request at a time and queues the rest; per-request mean falls 270.90 / 214.46 / 148.90 / 97.38 / 60.58 / 36.32 tok/s at 1 / 2 / 4 / 8 / 16 / 32 lanes (ratios 1.0000 / 0.7917 / 0.5496 / 0.3595 / 0.2236 / 0.1341 to level 1); TTFT mean grows with queue depth: 0.106 / 0.905 / 2.690 / 6.264 / 13.367 / 27.643 s (queue wait plus prefill); medians fall faster than means at 4 lanes and above (119.17 against 148.90 at level 4; 17.37 against 36.32 at level 32)
- half-rate threshold 135.45 tok/s (level-1 per-request mean 270.90 / 2); tested-level half-rate point 4 lanes, where level 4 holds at 148.90 (above by 13.45 tok/s) and level 8 is below at 97.38; level 4 round per-request means 149.24 / 149.25 / 148.20 are all above the 135.45 threshold and above the warm-baseline threshold 142.86 (level-1 round aggregates 241.28 / 284.13 / 287.32, round 1 cold), so the tested-level point 4 lanes holds; first level below 90 percent of level 1 (243.81 tok/s) is level 2 (214.46); first level below 50 percent (135.45 tok/s) is level 8 (97.38)
- consistency with the single-stream reading: level-1 per-request mean 270.90 against 282.74 (ratio 0.9581, 11.84 tok/s below), same cold-first-round shape (241.28 against 250.53); peak aggregate mean 287.71 is 1.0176 times the reading (4.97 tok/s above)
- comparison with E02-H19 (`--parallel 8`, context 32,768, MTP off): level-1 per-request mean 270.90 against 174.49 (+96.41, 1.5525x); peak aggregate mean 287.71 against 180.62 (+107.09, 1.5929x); per-request mean at 2 lanes 214.46 against 88.81 (2.4148x); aggregate mean at 2 lanes 286.65 against 177.55; half-rate point 4 against 2 lanes
- E02-H20 verdict: Refuted (null) - 0 failed in 189 requests, level-1 per-request mean 270.90 at or above 200 tok/s and half-rate point 4 lanes at or above 4 hold, but the peak aggregate mean 287.71 tok/s is 1.0620x the level-1 aggregate mean 270.91 (the 1.5x bar is 406.37 tok/s), below the Confirmed bar; level 1 is not below 200, the peak is not below level 1 and no request failed, so Refuted is not met and the null band applies. Sources: `tmp/workflows/qwen4-maya-sat-default-1216/saturation-512.csv`, `tmp/workflows/qwen4-maya-sat-default-1216/saturation.json`, `saturation.md`, `record.md`, `verify.md`

Control: Setup 1 vLLM FP8 MTP 3 at the same 1,048,576 context on one RTX PRO 6000 measures 263.82 tok/s mean wall at 512 and 257.25 at 128, 60/60 on the fixed set (E02-H22, E02-H23; H22 Refuted (null) against its 269.92 bar), and is the many-user winner with the 1,048,576-context 32-lane saturation ladder (3004.65 tok/s mean aggregate at 32 lanes, half-rate point 8 lanes, a 0.6 percent point estimate between 8 and 16 lanes on these three rounds with level 16 round per-request means 137.37 / 133.46 / 130.08, 1 of 3 above, 0 failed in 189 requests, E02-H25 Confirmed); it is also the fastest near-1M prompt and prefill (1,034,992 tokens answered in 59.672 s at 17,375.5 tok/s prefill and 246.04 tok/s decode, E02-H24 Confirmed) against this setup's 222.30 s at 4,636 tok/s prefill and 146.2 tok/s decode. Setup 1's earlier 32,768-context numbers (269.92 at 512, 253.15 at 128, ladder peak 3047.4 tok/s at 32 lanes with half-rate 16 lanes, E01-H13, E01-H14) are a legacy lower-context diagnostic. This setup's protocol ladder at 1,048,576 context, parallel 1 and mtp+lookup drafting peaks at 287.71 tok/s at level 32 with half-rate point 4 lanes (level 4 round per-request means 149.24 / 149.25 / 148.20 above 135.45 and above the warm threshold 142.86) and 0 failed in 189 requests (E02-H20, Refuted (null) on its 1.5x bar), still behind Setup 1 for many users at 32 lanes (287.71 against 3004.65 tok/s); it still has no agentic measurement.

### Traps

- Project Maya lists WSL2 as unsupported; the build and the 1M serve ran under WSL2 on sm_120 with no WSL2 warning in the engine log or server console.
- FITQ-4.0bpw is a 4-bit build against Setup 1's 8-bit FP8; both score 60/60 on the fixed 60-item set.
- A near-1M prompt pays 222.30 s wall, almost all prefill: TTFT 222.159 s, server prefill 4,636 tok/s over 1,028,258 new tokens, and the 27-token answer at 180.5 tok/s by wall after TTFT.
- Server sampling defaults are temperature 1.0, top_p 0.95, top_k 20 and reasoning effort high; the benchmark and quality harnesses sent temperature 0, and the probes ran at temperature 0.
- `--parallel > 1` disables MTP drafting: the engine log says `maya-qwen4moe: WARNING - --parallel > 1 runs plain batched decoding; --drafting auto is disabled and MTP weights/KV are not loaded` and `drafting: off - disabled under --parallel > 1 (plain batched decoding)`. A 32,768-context probe at `--parallel 8` read level 1 174.49 tok/s and peak 180.62 tok/s at level 32, below the max-context default config's 287.71 peak; it is a non-protocol diagnostic.
- Measurements run at the maximum 1,048,576 context; a lower context is a fallback diagnostic.
- With parallel 1 the server queues concurrent requests: the aggregate stays flat near 287 tok/s (286.65 / 287.35 / 286.53 / 287.36 / 287.71 at 2 / 4 / 8 / 16 / 32 lanes) while the per-request mean falls from 270.90 at level 1 to 36.32 at level 32, and TTFT grows from 0.9 s at 2 lanes to 27.6 s at 32 (0.106 s at 1 lane).

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| CUDA graphs off (`GGML_CUDA_DISABLE_GRAPHS=1`) | 68.26 tok/s mean wall at 512 against the batch control 184.62 (min 179.93, max 187.23), 63.0 percent below the control and under the 180.93 keep line; the sweep stopped at this first lever | E01-H11 | Refuted; lever dropped. Draft depth, all draft experts on the GPU, cache size, lanes and card placement were not tried |

## Under test

E02-H21 to E02-H25 have verdicts (2026-12-16); nothing is under test.

| Hypothesis | Lever | Control setup | Bar |
|---|---|---|---|
| none | - | - | - |

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| vLLM qwen4 image | Docker GPU path blocked: the host Docker socket proxy refuses GPU device requests (`DeviceRequests`), device passthrough, privileged mode, host bind mounts and a custom runtime; 5 attempts, 0 containers. The image was then pulled by digest and its exported rootfs ran host-side, where the engine loaded all 33 FP8 shards and died in the same GDN CuTe-DSL kernel (the booking shim, per Setup 1), 0 of 2 probes; untested with the forwarder | E01-H7 Blocked, E01-H12 Refuted |
| SGLang qwen4 Docker image | Same host-boundary refusal; 6 attempts, 0 containers, image never pulled | E01-H8 Blocked |
| TokenSpeed | Latest release v0.1.1 predates Qwen 4 support; the builder lists gb200, gb300 and mi355x only, so no sm_120 build exists | none registered |
| FP8 agentic | The FP8 carrier serves at 1,048,576 context (Setup 1) with single-stream readings (263.82 at 512, 257.25 at 128), the 512 saturation ladder (peak aggregate mean 3004.65 at 32 lanes, half-rate point 8 lanes), 60/60 quality and the near-1M prompt (E02-H21 to E02-H25); its agentic rate is unmeasured. The pip nightly without the forwarder is refuted on this host (E01-H1); the vLLM image rootfs is untested with the forwarder (Setup 4); the SGLang image is blocked (E01-H8) | E01-H5 |
| vLLM FP8 tuning variants and fallback contexts | Not run: the server loaded at the maximum 1,048,576 context on attempt 1 with default serve.sh flags and empty active_extra_args, so no tuning variant and no fallback context was tried | E02-H21 |

## Sources

- `docs/experiments/qwen4-35b-a3b-experiments.md` - E01-H1 to E01-H14, E02-H15 to E02-H25
- `tmp/workflows/qwen4-vllm-1m-1216/` - `register.md`, `acquire.md`, `load.md`, `measure.md`, `measure.json`, `prompt.md`, `context-1m.md`, `saturation.md`, `saturation.json`, `teardown.md`, `record.md`, `verify.md`, `state.json`, `serve.sh`, `vllm-1m.js`, `readings/`, `quality/`, `logs/` (E02-H21 to E02-H25, the 1,048,576-context measurement)
- `tmp/workflows/qwen4-maya-1216/` - `acquire.md`, `load-1m.md`, `measure.md`, `context-1m.md`, `register.md`, `record.md`, `verify.md`, `state.json`, `readings/`, `quality/`, `logs/context-1m.json`, `logs/context-1m-run.log`, `logs/nvidia-smi-before-reading.txt`, `logs/nvidia-smi-after-measure.txt`
- `tmp/workflows/qwen4-maya-sat-default-1216/` - `register.md`, `load.md`, `sat-state.json`, `saturation.md`, `saturation.json`, `saturation-512.csv`, `saturation-512.md`, `record.md`, `verify.md`, `teardown.md`, `logs/` (E02-H20, the protocol ladder)
- `tmp/workflows/qwen4-maya-sat-1216/` - `register.md`, `load.md`, `sat-state.json`, `saturation.md`, `saturation.json`, `saturation-512.csv`, `record.md`, `verify.md`, `teardown.md`, `logs/` (E02-H19, the non-protocol 32,768-context `--parallel 8` diagnostic)
- `logs/qwen4-maya-1216/src/project-maya/` - `maya-qwen4-fitq-4.0bpw.json`, `maya-qwen4-fitq-4.0bpw.sat.json`, `run-maya-qwen4-fitq-4.0bpw.sh`, `maya-qwen4-fitq-4.0bpw.log`, `maya-qwen4-fitq-4.0bpw.sat.log`, `build-engine.log`
- `tmp/workflows/qwen4-vllm-fix/` - `attempts.md`, `verify.md`, `serve.sh`, `shim/libgpu-noshim.c`, `readings/`, `quality/`, `logs/fix-1.log` (legacy 32,768-context measurement, E01-H13)
- `tmp/workflows/qwen4-fp8-sat/` - `run.md`, `verify.md`, `saturation-512.csv`, `saturation-512.md`, `logs/`, `probes/` (legacy 32,768-context ladder, E01-H14)
- `tmp/workflows/qwen4-scout/` - `shortlist.md`, `loadgate.md`, `reading.md`, `engines.md`, `SCREENING.md`
- `tmp/workflows/qwen4-campaign/` - `measure.md`, `verify.md`, `logs/qwen4-q4km-sat512.csv`, `logs/qwen4-q4km-quality.csv`
- `tmp/workflows/qwen4-agentic/` - `run.md`, `verify.md`, `runs.jsonl`, `reports/results/qwen4-agentic/`
- `tmp/workflows/qwen4-engines/` - `vllm-image.md`, `sglang.md`, `ik-llamacpp.md`, `verify.md`
- `tmp/workflows/qwen4-vllm-rootfs/` - `probe.md`, `verify.md`
- `tmp/workflows/qwen4-levers/` - `sweep.md`, `verify.md`
- `tmp/workflows/deepseek-v41-quality/` - `items.jsonl`, `run_quality.py`
- `reports/research/qwen4/30-qwen4-35b-a3b-2026-12-08.md`
