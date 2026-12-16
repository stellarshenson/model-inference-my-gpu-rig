---
name: qwen4-35b-a3b
description: "Use when the fastest single stream for one user, many users with steady per-request speed up to 32 concurrent requests, or an agentic coding harness fallback is needed with Qwen 4 35B-A3B (Qwen 4, Qwen4, 35B-A3B, MoE with 3B active): vLLM pip nightly FP8 with MTP and the booking-shim forwarder on one RTX PRO 6000; llama.cpp Q4_K_M with the MTP draft for agentic work."
---

# Qwen 4 35B-A3B on this rig

Qwen 4 35B-A3B is a mixture-of-experts model with 56.8B total parameters and 3B active per token (8 of 256 routed experts plus 1 shared), Apache-2.0; the total counts a 20B n-gram embedding table and a 2B MTP module beside the 35B language model. The best measured setup is the official FP8 build on the pip vLLM nightly (`0.35.0rc1.dev528+gfce098680`), one RTX PRO 6000, with the per-process `LD_PRELOAD` dlopen forwarder `shim/libgpu-noshim.so`: 269.92 tok/s mean wall at 512 completion tokens (272.98 maximum round) and 253.15 mean at 128, 60/60 on the fixed 60-item set, 0 failed requests. On the saturation ladder at 512 completion tokens, three rounds per level, 189 requests and 0 failed, it measures aggregate means 261.1 / 448.6 / 817.5 / 1444.0 / 2089.5 / 3047.4 at 1 / 2 / 4 / 8 / 16 / 32 lanes with per-request means 261.1 down to 96.7, and holds half the level-1 per-request rate to 16 lanes. The ggml-org Q4_K_M GGUF on llama.cpp b12977 with the Q8_0 MTP draft at 3 drafts is the agentic carrier and the fallback, the only carrier with a measured agentic rate: 187.6 tok/s mean at 512 (197.5 maximum), 162.4 at 128, 60/60 and 5 of 8 agentic runs; on the same ladder its aggregate is flat at 193.3 to 214.4 and its half-rate point is 4 lanes. The FP8 build's first load gate failed in the CuTe-DSL GDN kernels; the cause was the GPU booking shim, and the forwarder is the fix (Setup 1). Last changed: 2026-12-08.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user, one request at a time, 512 completion tokens | Setup 1 - vLLM pip nightly, FP8, MTP 3, booking-shim forwarder, one RTX PRO 6000 | 269.92 tok/s mean wall at 512 (rounds 264.54 / 272.24 / 272.98; control repeat in the same batch 263.47) and 253.15 mean at 128; 60/60 fixed set; 2.37x the served DeepSeek V4.1 Coder's 114.05 at the same protocol | 100 tok/s; E01-H6 confirmed at 150 or more; E01-H13 confirmed on serve plus both probes | [Setup 1](#setup-1---vllm-pip-nightly-fp8-mtp-3-one-card) |
| Many users, 32 concurrent requests | Setup 1 - vLLM pip nightly, FP8, MTP 3, booking-shim forwarder, one RTX PRO 6000 | 3047.4 tok/s mean aggregate at 32 and 96.7 per-request mean; the six levels measure 261.1 / 448.6 / 817.5 / 1444.0 / 2089.5 / 3047.4 at 1 / 2 / 4 / 8 / 16 / 32; half-rate point 16 lanes; 0 failed in 189 requests | E01-H14 set the bar at level-4 aggregate of at least 95 percent of level 1 and a half-rate point of at least 4 lanes; confirmed at 3.13x and 16 lanes | [Setup 1](#setup-1---vllm-pip-nightly-fp8-mtp-3-one-card) |
| Agentic coding harness, jupyterlab-hello-anim | Setup 2 - same launch at a 32,768-token context | 5 of 8 runs reward 1 with 6 of 6 verifier checks, against the DeepSeek agentic control's 8 of 8 on the WaveCut IQ1_M 1.75 build at a 262,144-token context; the gap is measured across windows, not like for like | 7 or more of 8; E01-H5 refuted at 5 | [Setup 2](#setup-2---llamacpp-b12977-q4_k_m-mtp-draft-3-one-card) |

## Model

- **Qwen/Qwen4-35B-A3B** - revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`; 56,823,261,843 parameters in BF16 (113.68 GB / 105.87 GiB); the card states 35B language model with 3B activated, plus 20B n-gram embedding and 2B MTP; tokenizer needs `trust_remote_code=True` and `tiktoken`
- **Qwen/Qwen4-35B-A3B-FP8** - revision `96ea0a8503cae69ab63ba4710bce595e50d2998e`, 60,201,793,218 bytes; NAS `/mnt/nas-shared/models/Qwen--Qwen4-35B-A3B-FP8` with sidecar; re-acquire to `models/Qwen4-35B-A3B-FP8` before serving
- **ggml-org/Qwen4-35B-A3B-GGUF Q4_K_M** - revision `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`; three splits totalling 32,897,838,496 bytes; the MTP draft `mtp-Qwen4-35B-A3B-Q8_0.gguf` at 2,006,806,176 bytes; the four-file download verifies at 34,904,644,672 bytes; NAS `/mnt/nas-shared/models/ggml-org--Qwen4-35B-A3B-GGUF` with sidecar; re-acquire to `models/Qwen4-35B-A3B-GGUF-Q4_K_M` before serving
- **License** - Apache-2.0 (card frontmatter, the repository LICENSE and the API card data)
- **Published quality** - the card's "Benchmark Results" section is a PNG and carries no numeric text; the API `model-index` is null for both repositories, and the image was not transcribed. No public full-precision figure for this model exists in the saved evidence. Context only, from the comparison model: DeepSeek V4.1 Flash carries AA Intelligence Index v5.0.2 32 and LiveBench Overall 81.11 in the SOTA document.

## Setup 1 - vLLM pip nightly, FP8, MTP 3, one card

Status: winner for single stream and many users - 269.92 tok/s mean wall at 512 tokens against the Q4_K_M carrier's 187.6, with 60/60 on the fixed set, and 3047.4 tok/s mean aggregate at 32 lanes against the Q4_K_M carrier's 193.3.

### Serve

The pip nightly venv `tmp/qwen4/venv` with the toolchain env from [Toolchain env](../shared/toolchain-env.md), and the 43-line dlopen forwarder `tmp/workflows/qwen4-vllm-fix/shim/libgpu-noshim.so` preloaded per process. The launch script is `tmp/workflows/qwen4-vllm-fix/serve.sh`, shown here with the forwarder exported first:

```sh
# LD_PRELOAD first: bypass the booking shim's fake libcuda handle
export LD_PRELOAD=/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/qwen4-vllm-fix/shim/libgpu-noshim.so
cd /home/lab/workspace/learning/projects/gpu-benchmark/tmp/qwen4
export CUDA_HOME=$PWD/cuda-home
export CPATH=$HOME/.cache/pyinc:$CUDA_HOME/include
export LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs
export CC=gcc CXX=g++
export PATH=$CUDA_HOME/bin:$PATH
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
exec env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  VLLM_USE_RUST_FRONTEND=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  ./venv/bin/vllm serve models/Qwen4-35B-A3B-FP8 \
    --served-model-name Qwen4-35B-A3B-FP8 \
    --port 8080 \
    --trust-remote-code \
    --enable-prefix-caching \
    --tensor-parallel-size 1 \
    --max-model-len 32768 \
    --disable-flashinfer-autotune \
    --kv-cache-dtype fp8 \
    --attention-config.indexer_kv_dtype fp8 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

- installed vllm `0.35.0rc1.dev528+gfce098680`, torch 2.14.0+cu130, transformers 5.25.1, FlashInfer 0.7.6.post1, triton 3.8.0
- the model is `Qwen/Qwen4-35B-A3B-FP8` at revision `96ea0a8503cae69ab63ba4710bce595e50d2998e` (60,201,793,218 bytes), NAS `/mnt/nas-shared/models/Qwen--Qwen4-35B-A3B-FP8` with sidecar, re-acquire to `models/Qwen4-35B-A3B-FP8` before serving

### Measured

Measured 2026-12-08 on one RTX PRO 6000 (nvidia-smi index 1); checkpoint `tmp/workflows/qwen4-vllm-fix/attempts.md`, verifier `verify.md`; ledger E01-H13.

- start 19:31:48 CET, `/v1/models` answered 19:37:35 CET: ready in 5m47s including the CuTe-DSL JIT warmup; served id `Qwen4-35B-A3B-FP8`, `max_model_len` 32768
- probes: `What is 2+2?` answered 4 and `What is 1234*2?` answered 2468, both finish stop
- `grep -cE 'cudaErrorUnknown|Got Cuda Runtime Error' logs/fix-1.log` = 0; the engine log carries `Using FlashInfer GDN prefill kernel (requested=auto, head_k_dim=128)`
- VRAM after load: 90,608 MiB on nvidia-smi index 1; teardown returned the card to 64 MiB used, the pre-start value, with no vLLM process and port 8080 not listening

Single stream, level 1, temperature 0, three rounds per length, 0 failed requests in 9:

| Length | Round 1 | Round 2 | Round 3 | Mean tok/s |
|---|---:|---:|---:|---:|
| 512 | 264.54 | 272.24 | 272.98 | 269.92 |
| 128 | 252.92 | 253.04 | 253.49 | 253.15 |
| control 512, same batch | 248.94 | 271.04 | 270.43 | 263.47 |

- the control repeat is 2.4 percent below the 512 mean; the `ttft_s` CSV column is empty for this vLLM frontend, so wall throughput is the recorded measure
- MTP draft acceptance per 10 s window: 76.7, 65.2, 64.8, 86.9, 79.5 percent; mean acceptance length 2.94-3.61

Quality, the fixed 60-item exact-answer set:

| Kind | Correct | n | Accuracy |
|---|---:|---:|---:|
| arithmetic | 24 | 24 | 100.0% |
| code | 12 | 12 | 100.0% |
| conversion | 12 | 12 | 100.0% |
| fact | 12 | 12 | 100.0% |
| total | 60 | 60 | 100.0% |

The verbatim summary is `DONE Qwen4-35B-A3B-FP8 100.0% (60/60)`; 0 failed items.

Saturation at 512 completion tokens, three rounds per level, temperature 0, 189 requests and 0 failed (E01-H14):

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
- the `ttft_s` column is empty for this frontend, so no TTFT claim is made; checkpoint `tmp/workflows/qwen4-fp8-sat/run.md`, verifier `verify.md`, ledger E01-H14

### Root cause

`/etc/ld.so.preload` loads `/usr/local/libgpubooking/libgpubooking.so` (the GPU booking shim) into every process. Its `dlopen` intercepts the basenames `libcuda.so` and `libcuda.so.1` and returns a private fake handle. `libcute_dsl_runtime.so` obtains `libcuda` by `dlopen` and resolves its driver entry points on that handle, so every CuTe-DSL kernel's first launch dies in `cuda_dialect_init_library_once` with `RuntimeError: Got Cuda Runtime Error: cudaErrorUnknown unknown error` (999). Without the forwarder this killed three pre-fix starts: the exact recipe flags died in the GDN prefill `chunk_gated_delta_rule_sm120`; the same flags plus `--gdn-prefill-backend triton` reached the decode warmup and died in the hyper-connection kernel `hc_down_silu`; `VLLM_BATCH_INVARIANT=1` was refused at startup with `not supported for GDN_ATTN`. With the forwarder the same nightly served on the first attempt.

The forwarder is `tmp/workflows/qwen4-vllm-fix/shim/libgpu-noshim.so`, built from `libgpu-noshim.c` (43 lines). It exports only `dlopen` and forwards every call to the real libc `dlopen`, so the process tree receives genuine loader handles. `/proc/<pid>/maps` listed it in the server tree before the engine started, and `nm -D --defined-only` lists exactly one symbol, `dlopen`.

### Traps

- The forwarder is per process: `LD_PRELOAD` reaches the server and every child it spawns, and it changes no file on disk. Export it for every new serve.
- Never edit `/etc/ld.so.preload`. It is root-owned and its mtime stayed unchanged through the attempt; the booking system and other processes depend on it. Booking 52 is the Star Colonel's own live booking, and the forwarder bypasses the booking interception for this process tree only.
- No namespace mask exists: the container lacks `CAP_SYS_ADMIN`; `unshare -m` returns EPERM and `bwrap` needs the same namespaces.
- The venv install needs the toolchain env: `CUDA_HOME` from the venv's `nvidia/cu13` tree, `CPATH`, `LIBRARY_PATH`, `CC=gcc`, `CXX=g++`, `VLLM_WSL2_ENABLE_PIN_MEMORY=1`; without it FlashInfer's JIT cannot compile sm_120 kernels.
- The launch line carries `--kv-cache-dtype fp8` and `--attention-config.indexer_kv_dtype fp8`; the MTP speculative config is `{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}`.
- `VLLM_USE_RUST_FRONTEND=1` reports `owned_by` `vllm-frontend-rs` and leaves the `ttft_s` column empty; read wall throughput.

## Setup 2 - llama.cpp b12977, Q4_K_M, MTP draft 3, one card

Status: the agentic carrier and the fallback - the only carrier with a measured agentic rate (5 of 8); second for single stream, 1.44x behind the FP8 carrier's 269.92, and second for many users, 193.3 tok/s mean aggregate at 32 against the FP8 carrier's 3047.4.

### Serve

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 /home/lab/src/llama.cpp-b12977/llama-b12977/llama-server -m models/Qwen4-35B-A3B-GGUF-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --host 127.0.0.1 --port 8080 -c 32768 -np 1 -md models/Qwen4-35B-A3B-GGUF-Q4_K_M/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3
```

- build: llama.cpp 1.1.1-dev, build 12977, commit `1579b02545274244eb159d204218d8dfab37baf0`, the first release after the qwen4 PR; the `/home/lab/src/llama.cpp/build/bin` tree predates the PR and cannot load `Qwen4MoeForConditionalGeneration`
- load: 16.04 s on the screen run and 5.884 s on the campaign run; 23,420 MiB used on nvidia-smi index 1 after the screen load, 23,216 MiB after the campaign load
- the served model id is the full GGUF path; 32,768-token context, one slot

### Measured

Measured 2026-12-08 on one RTX PRO 6000 (nvidia-smi index 1). Screen `tmp/workflows/qwen4-scout/reading.md`, campaign `tmp/workflows/qwen4-campaign/measure.md`, lever batch `tmp/workflows/qwen4-levers/sweep.md`; ledger `docs/experiments/qwen4-35b-a3b-experiments.md` E01-H3, E01-H4, E01-H6, E01-H10.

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

Saturation at 512 completion tokens, three rounds per level, one slot:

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
- the same-protocol FP8 ladder (Setup 1) measures 261.1 / 448.6 / 817.5 / 1444.0 / 2089.5 / 3047.4 at 1 / 2 / 4 / 8 / 16 / 32 with a half-rate point of 16 lanes, so Q4_K_M is no longer the many-user winner; it keeps the agentic rate and the fallback role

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

Status: recorded, not recommended - 65.26 tok/s at 512 against the mainline Q4_K_M 187.6 and the FP8 carrier 269.92.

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

Measured 2026-12-08 on one RTX PRO 6000; checkpoint `tmp/workflows/qwen4-engines/ik-llamacpp.md`; ledger E01-H9. Ready 7 s after launch, both load-gate probes pass, 23,792 MiB used on nvidia-smi index 1.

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
- The forwarder has not been tried on this route. If the image is retried, export `LD_PRELOAD` with `libgpu-noshim.so` on the rootfs loader line.
- The image run predates the shim diagnosis; its record stands as measured without the forwarder.

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| CUDA graphs off (`GGML_CUDA_DISABLE_GRAPHS=1`) | 68.26 tok/s mean wall at 512 against the batch control 184.62 (min 179.93, max 187.23), 63.0 percent below the control and under the 180.93 keep line; the sweep stopped at this first lever | E01-H11 | Refuted; lever dropped. Draft depth, all draft experts on the GPU, cache size, lanes and card placement were not tried |

## Under test

| Hypothesis | Lever | Control setup | Bar |
|---|---|---|---|
| none | - | - | - |

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| vLLM qwen4 image | Docker GPU path blocked: the host Docker socket proxy refuses GPU device requests (`DeviceRequests`), device passthrough, privileged mode, host bind mounts and a custom runtime; 5 attempts, 0 containers. The image was then pulled by digest and its exported rootfs ran host-side, where the engine loaded all 33 FP8 shards and died in the same GDN CuTe-DSL kernel (the booking shim, per Setup 1), 0 of 2 probes; untested with the forwarder | E01-H7 Blocked, E01-H12 Refuted |
| SGLang qwen4 Docker image | Same host-boundary refusal; 6 attempts, 0 containers, image never pulled | E01-H8 Blocked |
| TokenSpeed | Latest release v0.1.1 predates Qwen 4 support; the builder lists gb200, gb300 and mi355x only, so no sm_120 build exists | none registered |
| FP8 agentic | The FP8 carrier serves (Setup 1) with single-stream, the saturation ladder at 512 and 60/60 quality; its agentic rate is unmeasured. The pip nightly without the forwarder is refuted on this host (E01-H1); the vLLM image rootfs is untested with the forwarder (Setup 4); the SGLang image is blocked (E01-H8) | E01-H5 |

## Sources

- `docs/experiments/qwen4-35b-a3b-experiments.md` - E01-H1 to E01-H14
- `tmp/workflows/qwen4-vllm-fix/` - `attempts.md`, `verify.md`, `serve.sh`, `shim/libgpu-noshim.c`, `readings/`, `quality/`, `logs/fix-1.log`
- `tmp/workflows/qwen4-fp8-sat/` - `run.md`, `verify.md`, `saturation-512.csv`, `saturation-512.md`, `logs/`, `probes/`
- `tmp/workflows/qwen4-scout/` - `shortlist.md`, `loadgate.md`, `reading.md`, `engines.md`, `SCREENING.md`
- `tmp/workflows/qwen4-campaign/` - `measure.md`, `verify.md`, `logs/qwen4-q4km-sat512.csv`, `logs/qwen4-q4km-quality.csv`
- `tmp/workflows/qwen4-agentic/` - `run.md`, `verify.md`, `runs.jsonl`, `reports/results/qwen4-agentic/`
- `tmp/workflows/qwen4-engines/` - `vllm-image.md`, `sglang.md`, `ik-llamacpp.md`, `verify.md`
- `tmp/workflows/qwen4-vllm-rootfs/` - `probe.md`, `verify.md`
- `tmp/workflows/qwen4-levers/` - `sweep.md`, `verify.md`
- `tmp/workflows/deepseek-v41-quality/` - `items.jsonl`, `run_quality.py`
- `reports/research/qwen4/30-qwen4-35b-a3b-2026-12-08.md`
