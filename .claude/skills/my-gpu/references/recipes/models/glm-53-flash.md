---
name: glm-53-flash
description: "Use when choosing GLM-5.3-Flash (GLM, mixture-of-experts with text and vision, long context) for one user, a single stream at 512 completion tokens: ExLlamaV3 + TabbyAPI with the EXL3 3.05 bpw build and MTP drafts on the RTX PRO 6000 + RTX PRO 5000 pair; a bar challenger that did not replace the served model."
---

# GLM-5.3-Flash on this rig

GLM-5.3-Flash is a 321,323,031,390-parameter mixture-of-experts model (16.7-18B active per token, MIT) with 45 decoder layers plus one MTP layer, 34 KDA linear-attention layers and 11 DSA sparse-attention layers, a 1,048,576-token context, and text and vision; the official FP8 (305.78 GiB) and BF16 (598.51 GiB) checkpoints do not fit the pair, so only quantized builds were in play. The best measured setup is the EXL3 3.05 bpw build on the RTX PRO 6000 + RTX PRO 5000 pair under ExLlamaV3 1.6.2 + TabbyAPI main 63860e6: 81.40 tok/s mean wall at 512 completion tokens (rounds 81.17 / 81.73 / 81.29; same-config tuning-block reading 79.67), 80.12 mean at 128, and 60/60 on the fixed 60-item exact-answer set, all measured at a 32,768-token window (legacy lower-context diagnostic at 32,768 context, measured before the maximum-context rule; not a current protocol result and not comparable like for like with the 1,048,576-context readings). That is 1.40x below the served DeepSeek V4.1 Coder's 114.05 at the same 32,768 context (legacy lower-context diagnostic) and 3.47x below Qwen 4's 282.74 (Project Maya v1.2.19 FITQ-4.0bpw, 2026-12-16) at 1,048,576 context (cross-context); the highest kept configuration measures 81.40, so the model did not replace the served model. Last changed: 2026-12-16.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user, one request at a time, 512 completion tokens | Setup 1 - ExLlamaV3 1.6.2 + TabbyAPI main 63860e6, EXL3 3.05 bpw, gpu_split [80, 50] and draft_gpu_split [0, 8], MTP 3 drafts, the PRO 6000 + PRO 5000 pair | 81.40 tok/s mean wall at 512 (rounds 81.17 / 81.73 / 81.29) and 80.12 mean at 128, measured at a 32,768-token window (legacy lower-context diagnostic at 32,768 context, measured before the maximum-context rule; not a current protocol result and not comparable like for like with the 1,048,576-context readings); 60/60 on the fixed 60-item set; same-config tuning-block reading 79.67 at 512; 1.40x below DeepSeek V4.1's 114.05 at the same 32,768 context (legacy lower-context diagnostic) and 3.47x below Qwen 4's 282.74 at 1,048,576 context (cross-context) | Served DeepSeek V4.1 Coder 114.05 at 32,768 context (legacy lower-context diagnostic) and the 100 tok/s comfort target; Qwen 4 FITQ-4.0bpw on Project Maya at 282.74 at 1,048,576 context is the rig's fastest single stream; the FP8 carrier is 263.82 at 1,048,576 context; the highest kept GLM configuration measures 81.40 | [Setup 1](#setup-1---exllamav3-162--tabbyapi-main-63860e6-exl3-305-bpw-the-pair) |

## Model

- **NAS copies removed** - the NAS copies of this model's builds were removed on 2026-12-16 by the owner's order; any rerun must re-download them from the listed Hugging Face repositories
- **Base model** - `zai-org/GLM-5.3-Flash` (MIT; weights unchanged since 2026-08-26); 321,323,031,390 parameters, 16.7-18B active per token, 45 decoder layers plus one MTP layer, 288 routed experts with 8 per token, 154,880-token vocabulary, 1,048,576-token context; text and vision. The official FP8 checkpoint is 305.78 GiB of tensor payload and the BF16 checkpoint 598.51 GiB, so neither fits the 164.37 GiB free pair.
- **EXL3 3.05 bpw** - `turboderp/GLM-5.3-Flash-exl3`, branch `3.05bpw`, revision `332ab457b709b7ba30dd9a448be5de03b80a7ac9` (2026-08-28); 29 files, 125,263,712,791 B (116.66 GiB), with the MTP block in `mtp.safetensors` (2,862,645,889 B) and the vision tower included; was archived at `/mnt/nas-shared/models/turboderp--GLM-5.3-Flash-exl3` with sidecar `turboderp--GLM-5.3-Flash-exl3.md`, all 29 files verified by size and head-and-tail sha256 against the source, removed from the NAS on 2026-12-16; the local `models/GLM-5.3-Flash-exl3` copy was deleted on 2026-12-09; re-download branch `3.05bpw` at that revision when needed
- **EXL3 2.05 bpw** - same repository, branch `2.05bpw`, revision `51058cd551c7e570d87bd32a4adee720edce2349` (2026-08-28); 24 files, 85,233,484,348 B (79.38 GiB); the MTP head is embedded in the shards (3,508 tensors at layer 45, `mtp_bits` 2), not a separate file; the local `models/GLM-5.3-Flash-exl3-2.05` copy was deleted on 2026-12-09 and is not archived; re-download branch `2.05bpw` at that revision when needed
- **Maya-L IQ3_S GGUF** - `peasantsmith/GLM-5.3-Flash-Maya-GGUF`, revision `6f6c6a8394c32f556c09bea0a06dce0b76a3dc37` (2026-11-19); four GGUF shards, 156,319,213,408 B (145.58 GiB); was archived at `/mnt/nas-shared/models/peasantsmith--GLM-5.3-Flash-Maya-GGUF` with sidecar `peasantsmith--GLM-5.3-Flash-Maya-GGUF.md`, removed from the NAS on 2026-12-16; the local `models/GLM-5.3-Flash-Maya-L/Maya-L` copy was deleted on 2026-12-09; re-download it from `peasantsmith/GLM-5.3-Flash-Maya-GGUF` at revision `6f6c6a8394c32f556c09bea0a06dce0b76a3dc37` when needed
- **DFlash2 drafter** - `peasantsmith/GLM-5.3-Flash-Maya-GGUF`, `DFlash2/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf`, 687,590,912 B, sha256 `49df9b924458bf5c337aaceeead887f74b46c51c64acb74b11a54a2f0dbeb487`; was archived in `/mnt/nas-shared/models/peasantsmith--GLM-5.3-Flash-Maya-GGUF/DFlash2/` with its entry in the same sidecar, removed from the NAS on 2026-12-16; the local `models/GLM-5.3-Flash-Maya-L/DFlash2` copy was deleted on 2026-12-09; re-download it from `peasantsmith/GLM-5.3-Flash-Maya-GGUF` at revision `6f6c6a8394c32f556c09bea0a06dce0b76a3dc37` when needed
- **License** - MIT for the base model and for all three repositories
- **Published quality** - external context, not measured here. Z.ai's vendor table (own harnesses, read 2026-10-16): Terminal-Bench 2.1 84.3, DeepSWE v1.1 63.4, NL2Repo 56.3, Toolathlon Verified 78.4, AutomationBench v1.0.6 48.8, Agents' Last Exam 26.3, HLE with tools 55.3; base-model MMLU 88.1. Against DeepSeek V4.1 Flash on the same external harness: Artificial Analysis Intelligence Index v4.3.2 gives GLM 42 against DeepSeek 39, and the Vals Index gives 44.58% against 51.32%; the two families are split across harnesses and the numbers are context, never this rig's state of the art. Artificial Analysis page read 2026-12-27 (Intelligence Index v5.1.1, effort max): 26, with AA-Briefcase v1.1 1443, AA-LCR v1.1 80.0%, AutomationBench-AA v1.5 54.0%, Terminal-Bench 2.1 84.3%, Terminal-Bench 4.0 32.8%, Terminal-Bench 4.1 32.8%, Terminal-Bench-Science 0.1 4.8%, FrontierCode-AA 2.0 17.2%, FrontierPhysics 1.5%, GDP.pdf v1.1 30.8%, GDPval-AA v2.1 1655, GPQA Diamond 91.2%, HLE 39.9%, HLE-Diamond 18.2%, SciCode 51.6%, MLCR-AA 11.7%, CritPt v2 Hard Subset 24.5%, tau3-Banking 47.2%, VIALS-AA v2 40%, AA-Omniscience v1.1 accuracy 28.20% and non-hallucination rate 61.65%, output speed 60 tok/s (hardware not named).

## Setup 1 - ExLlamaV3 1.6.2 + TabbyAPI main 63860e6, EXL3 3.05 bpw, the pair

Status: winner for single stream on this model - 81.40 tok/s mean at 512 with 60/60, measured at a 32,768-token window (legacy lower-context diagnostic at 32,768 context, measured before the maximum-context rule; not a current protocol result and not comparable like for like with the 1,048,576-context readings), the highest kept configuration for GLM-5.3-Flash on this rig; 1.40x below the served DeepSeek V4.1 Flash-1017 Setup 20's 114.05 at the same legacy 32,768 context (legacy lower-context diagnostic) and 3.47x below Qwen 4 Setup 5's 282.74 at 1,048,576 context (cross-context), while the FP8 carrier is 263.82 at 1,048,576 context, so the model is not promoted.

### Serve

The stack is a python 3.12.13 venv at `tmp/workflows/glm53-exl3/venv` with torch 2.13.0+cu132, the precompiled exllamav3 1.6.2 wheel, and TabbyAPI main at commit `63860e6` in `tmp/workflows/glm53-exl3/tabbyAPI`; the window is 32,768 tokens, batch 1, FP16 cache, vision disabled, MTP drafting on. The installed config, `tmp/workflows/glm53-exl3/tabbyAPI/config.yml` (sha256 `b5385fd9225b8c13d2bdf147e69185f633664610b8e89c51b4f799af91a65a60`):

```yaml
network:
  host: 127.0.0.1
  port: 8080
  disable_auth: true
  api_servers: ["OAI"]
  web_ui: false
  access_log: false

logging:
  log_prompt: false
  log_generation_params: false
  log_requests: false
  log_timestamps: true
  log_live_status: false

model:
  model_dir: models/
  model_name: GLM-5.3-Flash-exl3
  backend: exllamav3
  max_seq_len: 32768
  cache_size: 32768
  cache_mode: FP16
  gpu_split_auto: false
  gpu_split: [80, 50]
  vision: false
  warmup: false
  max_batch_size: 1
  chunk_size: 2048

draft_model:
  draft_mode: mtp
  draft_gpu_split: [0, 8]

sampling:
  override_preset: safe_defaults
```

The serve wrapper `tmp/workflows/glm53-exl3/serve.sh` launches the server, records the real pid, waits for readiness under a cap, then sends one discarded 512-token request before it returns:

```sh
#!/bin/sh
C=/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/glm53-exl3
cd "$C/tabbyAPI" || exit 1
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
  setsid nohup "$C/venv/bin/python" main.py \
  > "$C/logs/server-console.log" 2>&1 < /dev/null &
echo $! > "$C/logs/server.pid"
# setsid forks, so $! is the wrapper; record the real server pid
for i in 1 2 3 4 5; do
  PID=$(pgrep -f "$C/venv/bin/python main.py" | head -n 1)
  [ -n "$PID" ] && break
  sleep 1
done
[ -n "$PID" ] && echo "$PID" > "$C/logs/server.pid"
CAP=${READY_CAP:-1200}
"$C/wait-ready.sh" "$CAP" || exit 2
"$C/venv/bin/python" "/home/lab/workspace/learning/projects/gpu-benchmark/src/scripts/bench_saturation.py" \
  --base-url http://127.0.0.1:8080 --model GLM-5.3-Flash-exl3 \
  --levels 1 --max-tokens 512 --repeats 1 \
  --csv-out "$C/logs/startup-warmup.csv" --md-out "$C/logs/startup-warmup.md" \
  > "$C/logs/startup-warmup.run.log" 2>&1 || exit 3
echo "SERVED_WARM $(date -u +%Y-%m-%dT%H:%M:%SZ)"
```

- the commented `gpu_split [82, 31.3]` in the script header is stale; the served split is [80, 50] GiB on the PRO 6000 and [0, 8] GiB for the MTP head on the PRO 5000, because the registered [82, 31.3] failed the load (`Insufficient VRAM in split for model and cache` at module 45 of 50) and the plan allowed one retry
- `max_batch_size: 1` and `chunk_size: 2048`; the engine resolves the unset `draft_num_tokens` to the MTP default 3
- VRAM after load: 80,153 MiB used on nvidia-smi index 1 and 44,335 MiB on index 2, consistent with [80, 50] plus the MTP head on the second card
- launch to READY in the matrix block: 106 s (engine load 48.5 s in the earlier block); both exact-answer probes pass at temperature 0 (`2 + 2 = 4`, `1234 x 2 = 2468`, finish stop)

### Measured

Measured 2026-12-09 in the matrix block (C0, the same-block control) and 2026-12-08 in the tuning block (B0, E01-H6), on the RTX PRO 6000 + RTX PRO 5000 pair, one request per round at level 1, temperature 0, greedy, three rounds per length, no early stop, 0 of 3 failed in every block. The matrix C0 and tuning B0 means exclude one discarded wrapper warm-up and one discarded protocol warm-up at 512; E01-H5 excludes one protocol warm-up and E01-H4 none, its round 1 being the cold reading the row labels warm-up bound.

| Measure | Rounds (tok/s wall) | Mean | Min | Max | Source |
|---|---|---:|---:|---:|---|
| 512 tokens, matrix block C0 | 81.17 / 81.73 / 81.29 | 81.40 | 81.17 | 81.73 | `tmp/workflows/glm53-exl3-matrix/readings/c0-512.csv` |
| 128 tokens, matrix block C0 | 78.11 / 80.10 / 82.14 | 80.12 | 78.11 | 82.14 | `tmp/workflows/glm53-exl3-matrix/readings/c0-128.csv` |
| 512 tokens, tuning block B0 (E01-H6) | 79.70 / 80.49 / 78.83 | 79.67 | 78.83 | 80.49 | `tmp/workflows/glm53-exl3-tuning/readings/lever-0-512.csv` |
| 128 tokens, tuning block (E01-H6) | 74.24 / 66.23 / 75.66 | 72.04 | 66.23 | 75.66 | `tmp/workflows/glm53-exl3-tuning/readings/lever-0-128.csv` |
| 512 tokens, first clean trial (E01-H5) | 67.94 / 64.81 / 75.95 | 69.57 | 64.81 | 75.95 | `tmp/workflows/glm53-exl3-h5/readings/512.csv` |
| 512 tokens, E01-H4 (warm-up bound) | 29.33 / 62.00 / 66.28 | 52.54 | 29.33 | 66.28 | `tmp/workflows/glm53-exl3/logs/512.csv` |

- engine decode on the C0 512 rounds 85.2 / 85.7 / 85.1 T/s, MTP draft 331/543 accepted (61 percent); on the C0 128 rounds 95.0 / 98.0 / 99.9 T/s, draft 89/117 (76 percent); console counts in `tmp/workflows/glm53-exl3-matrix/logs/c0-server-console.log`
- the matrix C0 block is the state-of-the-art reading; the tuning B0 block measured the same config 79.67 and the E01-H5 block measured it 69.57, so the carrier's measured range across blocks is 69.57-81.40; the 2.2 percent is the difference between the two same-protocol blocks B0 and C0 only
- E01-H4's 52.54 is warm-up-bound: round 1 ran 29.33 with a 495-token cold prefill, rounds 2-3 ran 62.00 and 66.28; its registered early-stop rule required a Refuted verdict (two-round mean 45.67 below 49.4) and the ledger log records that the Confirmed record is invalid, with E01-H5 carrying the clean trial
- probes and server evidence: `tmp/workflows/glm53-exl3-matrix/logs/c0-probe-2plus2.json`, `c0-probe-1234x2.json`, `logs/c0-server-console.log`

Quality, the fixed 60-item exact-answer set at temperature 0, exact match:

| Kind | Correct | n | Accuracy |
|---|---:|---:|---:|
| arithmetic | 24 | 24 | 100.0% |
| code | 12 | 12 | 100.0% |
| conversion | 12 | 12 | 100.0% |
| fact | 12 | 12 | 100.0% |
| total | 60 | 60 | 100.0% |

- summary `DONE GLM-5.3-Flash-exl3 100.0% (60/60)` in `tmp/workflows/glm53-exl3/logs/quality-exl3.csv.md`, rows `logs/quality-exl3.csv`; max completion 386 tokens; the Maya-L carrier scored 59/60 on the same set
- the fixed set is at its ceiling: its hosted reference (the DeepSeek V4.1 API) scored 60/60, so it cannot resolve a drop under about 5 points; no full-precision GLM base was run because the FP8 and BF16 checkpoints do not fit the pair
- quality reuses E01-H4's 60/60 on this build and was not re-measured per block; every lever arm below also reuses it
- provenance: ledger `docs/experiments/glm-53-flash-experiments.md` E01-H4 (52.54), E01-H5 (69.57), E01-H6 (79.67); matrix C0 carries no hypothesis, it is the same-block control of `tmp/workflows/glm53-exl3-matrix/matrix-result.md`

### Traps

- The registered `gpu_split [82, 31.3]` fails the load at module 45 of 50 with `RuntimeError: Insufficient VRAM in split for model and cache`: the per-device budgets sum to 113.3 GiB against the 113.34 GiB text payload, leaving nothing for the loader's transients. Use [80, 50] with `draft_gpu_split [0, 8]`.
- The first request after readiness pays Triton compilation, the cooperative GEMM autotuner and per-process CUDA graph capture. The serve wrapper sends one discarded 512-token request; do not count it in any mean. `model.warmup: true` exists but skips the MTP component, so the request-shaped warm-up is the one that works.
- The MTP head is a full 288-expert MoE layer, and each drafted token costs one forward through it. The effective draft count is 3; `draft_num_tokens` is not in the config and the engine default supplies it. Every draft-count lever measured below B0.
- `vision: false` is required: the model declares vision and the default would load the tower and consume VRAM on the pair.
- The kept config is byte-verified after every lever: sha256 `b5385fd9...a65a60`; every reverted arm restored it with `cmp` OK.
- Host load from other projects ran 5-13 on 64 cores through the matrix block (1-min and 5-min; 15-min 14-17), and the tuning block records no host load, so compare levers against a same-block control, never across blocks.

## Setup 2 - ExLlamaV3 1.6.2 + TabbyAPI main 63860e6, EXL3 2.05 bpw, the pair

Status: recorded - 75.94 tok/s mean at 512 with 60/60, 0.953x the 3.05 B0 79.67 and 0.666x the 114.05 bar; not recommended against the 3.05 carrier.

### Serve

Same stack and config as Setup 1 with exactly two changed values: `model_name: GLM-5.3-Flash-exl3-2.05` and `gpu_split: [54, 34]`; `draft_gpu_split [0, 8]`, `draft_mode: mtp`, vision false, max_seq_len and cache 32768, FP16, batch 1, chunk 2048. One load attempt, success. The wrapper is `tmp/workflows/glm53-exl3-205/serve-205.sh`; its launch core:

```sh
C=/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/glm53-exl3
CP=/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/glm53-exl3-205
cd "$C/tabbyAPI" || exit 1
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
  setsid nohup "$C/venv/bin/python" main.py \
  > "$CP/logs/server-console-205.log" 2>&1 < /dev/null &
```

The wrapper records the real pid, waits for readiness under a 1,200 s cap, then sends one discarded 512-token request into `logs/startup-warmup-205.csv` before it returns.

### Measured

Measured 2026-12-08T23:08Z to 23:14Z on the pair; launch to READY 45 s; both probes pass; one discarded wrapper warm-up and one discarded protocol warm-up at 512.

| Length | Rounds (tok/s wall) | Mean | Min | Max | Engine T/s | Source |
|---|---|---:|---:|---:|---|---|
| 512 | 74.85 / 76.58 / 76.40 | 75.94 | 74.85 | 76.58 | 78.6 / 79.9 / 79.5 | `tmp/workflows/glm53-exl3-205/readings/512.csv` |
| 128 | 64.66 / 67.54 / 65.63 | 65.94 | 64.66 | 67.54 | 76.5 / 75.9 / 76.7 | `tmp/workflows/glm53-exl3-205/readings/128.csv` |

Quality 60/60 (arithmetic 24/24, code 12/12, conversion 12/12, fact 12/12), summary `DONE GLM-5.3-Flash-exl3-2.05 100.0% (60/60)` in `readings/quality-205.csv.md`; max completion 555 tokens. The 2.05 build moved about a third fewer weight bytes per token yet its engine decode stayed at 78.6-79.5 T/s against B0's 82.4-84.3 T/s, so decode is not weight-bandwidth-bound here. Provenance: ledger E01-H11, `tmp/workflows/glm53-exl3-205/trial-205.md`, `verify-205.md`.

### Traps

- The 2.05 branch has no `mtp.safetensors`; the MTP head is embedded in the 12 shards at layer 45 and `quantization_config.mtp_bits` is 2.
- The quality runner posts to `base_url + "/chat/completions"`, and TabbyAPI serves only `/v1/chat/completions`. Run it with `--base-url http://127.0.0.1:8080/v1`; the literal plan command without `/v1` returns HTTP 404 on all 60 items and is preserved as a failed attempt.

## Setup 3 - ExLlamaV3 1.6.2 + TabbyAPI main 63860e6, EXL3 2.05 bpw, one PRO 6000

Status: recorded - 77.20 tok/s mean at 512, 1.017x the 2.05 pair's 75.94 and 0.948x the 3.05 carrier's 81.40, below the 83.84 keep bar; not kept.

### Serve

The same config as Setup 2 with `model_name: GLM-5.3-Flash-exl3-2.05`, `gpu_split: [85]`, and the `draft_gpu_split` line removed so the MTP head autosplits on the single card; one visible card. The wrapper is `tmp/workflows/glm53-exl3-onecard/serve-onecard.sh`; its launch core:

```sh
C=/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/glm53-exl3
CP=/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/glm53-exl3-onecard
cd "$C/tabbyAPI" || exit 1
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  setsid nohup "$C/venv/bin/python" main.py \
  > "$CP/logs/server-console.log" 2>&1 < /dev/null &
```

The wrapper waits for readiness and sends one discarded 512-token request. The console logs `Disabling GPU split because one GPU is in use`, so the whole 79.28 GiB pack sits on the PRO 6000 and `[85]` is inert.

### Measured

Measured 2026-12-09T08:29Z to 08:31Z; launch to READY 30 s (model load 20.9 s); both probes pass; discarded wrapper and protocol warm-ups at 512.

| Length | Rounds (tok/s wall) | Mean | Min | Max | Engine T/s | Source |
|---|---|---:|---:|---:|---|---|
| 512 | 77.52 / 75.93 / 78.16 | 77.20 | 75.93 | 78.16 | 81.2 / 79.2 / 82.1 | `tmp/workflows/glm53-exl3-onecard/readings/512.csv` |
| 128 | 67.45 / 67.75 / 69.44 | 68.21 | 67.45 | 69.44 | 80.1 / 79.1 / 81.6 | `tmp/workflows/glm53-exl3-onecard/readings/128.csv` |

MTP acceptance 312/600 (52 percent) on every 512 round against the 2.05 pair's 51 percent. One-card engine decode is within 0.7-2.6 T/s of the pair's 78.6 / 79.9 / 79.5 T/s on the same protocol, the one-card 512 mean of 77.20 is 1.7 percent above the pair's cross-block 75.94, but no same-block pair control exists, so the difference is not attributed to the layer split, and the predicted 25 percent gain did not appear. Quality was not run in this arm: the keep rule failed, and the same 2.05 pack scored 60/60 on the pair (Setup 2). Provenance: ledger E01-H16, `tmp/workflows/glm53-exl3-onecard/onecard-result.md`.

### Traps

- `gpu_split [85]` is inert with one visible card; the pack fits at 82,571 MiB used of 97,887.
- The keep rule compared against the matrix pair carrier: 1.03 x 81.40 = 83.84; the arm did not enter the [83.8, 94.9) band where a fresh pair control was registered, so no same-block pair control exists for it.

## Setup 4 - Project Maya v1.1.14, Maya-L IQ3_S GGUF, the pair

Status: recorded, not recommended - 60.73 tok/s mean at 512 with 59/60, 0.75x the EXL3 carrier's 81.40 and 1.88x below the served DeepSeek V4.1's 114.05.

### Serve

Project Maya v1.1.14 at source commit `e05fe731a988162aca8cd2198b6db7f492079b9f`, binary `build/strata` 104,068,392 B, built for sm_120 with nvcc 13.5.37 and the CUDA 13.5.76 header wheels. The launcher `setsid nohup .venv/bin/python maya.py --config maya-maya-l.json --port 8080`, run from the Project Maya checkout, starts the engine with:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 build/strata --serve \
  --glm-pack models/GLM-5.3-Flash-Maya-L/Maya-L/pack \
  --max-context 262144 --expert-cache auto --prefill auto --kv-streaming on \
  --vram-reserve-mib 9800 --vram-reserve-later-mib 7400 \
  --expert-profile data/expert-profile-glm.bin --layer-split auto
```

- placement: layers [0, 28) on CUDA0 and [28, 45) on CUDA1; expert pools 79.07 GB and 43.94 GB with RAM tiers 4.82 GB and 18.81 GB; KV streaming keeps 32,768 of 262,144 positions of each DSA layer in VRAM; the loaded MTP block drafts at 75.1-75.7 percent acceptance on the three measured 512 rounds
- launch to READY 98 s; both probes pass; VRAM after load 86,875 MiB on nvidia-smi index 1 and 50,789 MiB on index 2

### Measured

Measured 2026-12-08T19:48Z to 19:53Z on the pair; one request per round, level 1, temperature 0, three rounds.

| Length | Rounds (tok/s wall) | Mean | Min | Max | Source |
|---|---|---:|---:|---:|---|
| 512 | 52.91 / 65.22 / 64.07 | 60.73 | 52.91 | 65.22 | `tmp/workflows/glm53-maya/logs/512.csv` |
| 512 control, same batch | 65.11 / 67.46 / 72.59 | 68.39 | 65.11 | 72.59 | `tmp/workflows/glm53-maya/logs/control-512.csv` |
| 128 | 58.17 / 77.81 / 68.82 | 68.27 | 58.17 | 77.81 | `tmp/workflows/glm53-maya/logs/128.csv` |

Quality 59/60 (98.3 percent: arithmetic 24/24, code 11/12, conversion 12/12, fact 12/12); the one miss q43 is a malformed response carrying a leaked `<|assistant|>` marker and a duplicated turn, recorded as a miss as scored. Summary `DONE glm-5.3-flash 98.3% (59/60)`. Provenance: ledger E01-H3, `tmp/workflows/glm53-maya/load.md`, `SCREENING.md`.

### Traps

- The pack builder reported dropping 26 MTP tensors, but the engine loaded the NextN block `blk.45` from the GGUF and drafted for the whole trial: `glm spec: 6979 speculative positions, 85.5% accepted`. Do not carry the build note's "the runner skips MTP" forward.
- The CUDA 13.5 toolkit lacks `cuda_profiler_api.h` and `nvtx3/nvToolsExt.h`; install the 13.5.76 profiler-api and nvtx wheels and export their include tree through `CPATH` before `./maya.sh --setup`.
- The control repeat ran 12.6 percent above the measurement, and host load averaged 21-31 on 64 cores from other projects; the 512 mean is the registered three-round statistic, not a quiet-host figure.
- The engine settles below the registered placement: CUDA1's expert pool was sized to 43.94 GB plus an 18.81 GB RAM tier after the split search reported the shortfall, holding a share of the experts in pinned RAM at 98.3-99.4 percent VRAM hit on the three measured 512 rounds and 0 disk reads.

## Setup 5 - Project Maya v1.1.14 + DFlash2 drafter, Maya-L IQ3_S GGUF, the pair

Status: recorded, not recommended - 40.60 tok/s mean at 512, 0.484x the 83.84 bar, below the EXL3 carrier 81.40 and below the same engine's MTP 60.73.

### Serve

Setup 4 plus the acquired drafter, which turns MTP off:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 build/strata --serve \
  --glm-pack models/GLM-5.3-Flash-Maya-L/Maya-L/pack \
  --max-context 262144 --expert-cache auto --prefill auto --kv-streaming on \
  --vram-reserve-mib 9800 --vram-reserve-later-mib 7400 \
  --expert-profile data/expert-profile-glm.bin \
  --dflash models/GLM-5.3-Flash-Maya-L/DFlash2/GLM-5.3-Flash-DFlash2-Q4_K_M.gguf \
  --layer-split auto
```

The engine log reads `glm dflash: MTP off - the NextN draft block is not loaded, DFlash drafts instead` and `glm dflash: 5 layers, hidden 4096, 32 heads (8 kv), block 8, window 2048, selector top-16 rank 256, reads trunk layers 6,15,25,34,43; 717 MB on CUDA1`.

### Measured

Measured 2026-12-09T11:50Z to 11:55Z; launch to READY 74 s (70 s from the readiness poll's 11:50:06Z start); both probes pass; one discarded 512-token warm-up; three measured rounds.

| Length | Rounds (tok/s wall) | Mean | Min | Max | Source |
|---|---|---:|---:|---:|---|
| 512 | 35.86 / 43.86 / 42.09 | 40.60 | 35.86 | 43.86 | `tmp/workflows/glm53-dflash2/readings/512.csv` |
| 128 | 45.20 / 47.02 / 46.14 | 46.12 | 45.20 | 47.02 | `tmp/workflows/glm53-dflash2/readings/128.csv` |

Spec acceptance 276/356 (77.5 percent), 259/350 (74.0 percent), 247/365 (67.7 percent) on the 512 rounds. Quality was not run: the plan gated it on a 512 mean of at least 83.84, and 40.60 is below it. The best single round of the block is 47.02, so reaching 83.84 would need a 1.78x correction on the best round. Provenance: ledger E01-H17, `tmp/workflows/glm53-dflash2/maya-result.md`.

### Traps

- The DFlash2 drafter is a 0.69 GB Q4_K_M GGUF; loading it disables the model's MTP head, so this setup cannot be combined with the 60.73 MTP carrier.
- The engine is the same binary as Setup 4; no serve or build change is involved, only the `--dflash` flag. The regression is the drafter's per-step cost, not a different engine.

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| `draft_model.draft_num_tokens: 2` | 512 mean 78.12 (79.38 / 74.91 / 80.08), 0.981 times B0 79.67 and below the 82.06 bar; 128 mean 74.65; reverted | E01-H7 | Refuted |
| `gpu_split: [88, 44]` | 512 mean 78.74 (78.78 / 79.80 / 77.65), 0.988 times B0 and below the 81.26 bar; 128 mean 74.52; 8,278 MiB more model moved to the PRO 6000 and cost 1.2 percent; reverted | E01-H8 | Refuted |
| `draft_model.dynamic_draft: true` | 512 mean 67.28 (65.52 / 67.17 / 69.15) in the first block, 0.844 times B0; second quiet block 512 mean 81.47 (82.24 / 81.04 / 81.13), 1.001 times C0 81.40 and below the 83.84 bar, 128 mean 78.27; the calibrator pruned only 0.1-0.2 draft positions per step while engine decode fell; reverted | E01-H9, E01-H12 | Refuted (both) |
| `draft_model.draft_num_tokens: 4` | 512 mean 65.98 (66.87 / 66.32 / 64.76) in the first block, 0.828 times B0; second quiet block 512 mean 74.19 (74.46 / 73.49 / 74.61), 0.911 times C0 81.40, 128 mean 78.18; the fourth draft cost a full 288-expert MoE forward per step; reverted | E01-H10, E01-H13 | Refuted (both) |
| `draft_model` block removed | 512 mean 46.63 (55.17 / 39.69 / 45.04), 128 mean 50.67; MTP multiplies the trunk 1.75 times (81.40 / 46.63); Confirmed on the ceiling, not kept because 46.63 is below 0.95 times B 77.33; reverted | E01-H14 | Confirmed |
| llama.cpp b12977 serving the Maya-L IQ3_S GGUF | 512 mean 1.27 over two complete rounds (1.99 / 0.54), best round 1.99, VRAM saturated and decode collapsed round over round; engine dropped | E01-H2 | Refuted |

Quality was not re-measured on any lever arm: every lever ran on the 3.05 build whose 60/60 stands, and the arm's decision was taken on speed.

## Under test

| Hypothesis | Lever | Control setup | Bar |
|---|---|---|---|
| none | - | - | - |

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| vLLM fork 0.31.1rc1.dev376 + vllm-exl3 0.4.2, EXL3 2.05 pack, one card | Metadata-only conversion passes and resolves, but the trunk load fails with `KeyError: 'layers.0.self_attn.conv1d.weight'`: the pack carries one fused `conv1d` per KDA layer and the installed Glm5Next loader indexes the checkpoint name directly, with no fused-conv mapping. A metadata rewrite cannot change tensor layout; no speed number | none registered (`tmp/workflows/glm53-vllm-205/verify-vllm.md`) |
| vLLM fork, BF16 dense overlay pack, one card | Weights load 13/13 at 86.36 GiB, then the mandatory profile run OOMs in the MLA chunked-prefill workspace: 4.00 GiB at 65,536 rows, 64 heads and 512 dims with max-model-len 32768 and 16384, 2.00 GiB at 4096 and 1.00 GiB at 2048, on top of the weights. Peak 95.08-95.09 GiB of 95.57 at every tested max-model-len (32768, 16384, 4096, 2048) and utilization 0.93-0.98, with 514-526 MiB free at the OOM. The one-card route is closed by the profile allocations, not the utilization budget; a separate 88.08 GiB BF16 build also OOMed in the multimodal encoder profile | none registered (`tmp/workflows/glm53-vllm-bf16/mem-serve.md`, `verify-mem.md`, `verify-4k.md`, `verify-bf16b.md`) |
| vLLM fork, BF16 dense overlay pack, PP2 on the pair | Both stages load all 13 shards (42.94 GiB and 44.71 GiB) after the 4 MiB message queue clears `/dev/shm`, then PP worker 1 dies at init: `AttributeError: 'Glm5NextForConditionalGeneration' object has no attribute 'make_empty_intermediate_tensors'`. The installed model source gates PP off (`vllm/models/glm5next/common/model.py:836,1235`); the generic PP runner calls the method on every non-first rank | none registered (`tmp/workflows/glm53-vllm-bf16/pp2c-serve.md`) |
| vLLM fork, BF16 dense overlay pack, TP2 on the pair | Both ranks load all 13 shards (44.75 GiB and 44.36 GiB), then no all-reduce backend exists at world size 2: `Using [] all-reduce backends ... for group 'tp:0'`, with FlashInfer all-reduce disabled at world_size=2 and custom all-reduce disabled for lack of GPU P2P; a worker dies and the engine core fails | none registered (`tmp/workflows/glm53-vllm-bf16/pp2-serve.md`, `verify-pp2.md`) |
| SGLang | Not installed: no `sglang` package in any venv, only stale caches dated 2026-11-07. The local research note records no working native sm_120 path for the sparse attention, and its community numbers come from 2 or 4 96 GB cards on native Linux with P2P, which this pair does not have | none registered (`tmp/workflows/glm53-engine-survey/report.md`) |
| NInfer | Cannot serve this architecture: the installed source has no `glm5` model directory and its resolver accepts only Qwen3_5 and Qwen3_5Moe. This is the engine that set the 114.05 bar for DeepSeek V4.1 | none (`tmp/workflows/glm53-engine-survey/report.md`) |
| EXL3 TP=2 under TabbyAPI, no drafter, the pair | The load failed after 10 s during Model load (tensor parallel): the tensor-parallel shared arena needs 64.0 MiB of POSIX shared memory and `/dev/shm` on this WSL2 host is a 64 MiB tmpfs with 64.0 MiB of 64.0 MiB free, so the arena cannot be backed; no speed number, a failed arm with no verdict, kept config restored | E01-H15 (`tmp/workflows/glm53-exl3-matrix/logs/a4-server-console.log`) |
| unsloth UD-Q3_K_XL GGUF (llama.cpp) | A shortlisted candidate, never downloaded or served; the campaign spent its loads on EXL3 and Maya-L. Predicted 53.9 tok/s central on the pair, below the kept EXL3 carrier's 69.57-81.40 readings | none registered |

## Sources

- `docs/experiments/glm-53-flash-experiments.md` - E01-H1 to E01-H17 with their Results and Verdicts
- `tmp/workflows/glm53-exl3/` - `build.md`, `load.md`, `SCREENING.md`, `serve.sh`, `tabbyAPI/config.yml`, `logs/` (512, control, 128, quality, probes)
- `tmp/workflows/glm53-exl3-h5/` - `trial.md`, `verify-h5.md`, `readings/`
- `tmp/workflows/glm53-exl3-tuning/` - `tuning-result.md`, `readings/` (lever 0 B0, lever 1, lever 2)
- `tmp/workflows/glm53-exl3-techniques/` - `lever-a.md`, `lever-b.md`, `readings/`
- `tmp/workflows/glm53-exl3-matrix/` - `matrix-result.md`, `readings/` (C0, A1-A3), `logs/a4-server-console.log` (the TP=2 /dev/shm failure)
- `tmp/workflows/glm53-exl3-205/` - `trial-205.md`, `verify-205.md`, `readings/`
- `tmp/workflows/glm53-exl3-onecard/` - `onecard-result.md`, `readings/`
- `tmp/workflows/glm53-maya/` - `build.md`, `load.md`, `SCREENING.md`, `logs/`
- `tmp/workflows/glm53-dflash2/` - `maya-result.md`, `readings/`
- `tmp/workflows/glm53-vllm-205/` - `verify-vllm.md`
- `tmp/workflows/glm53-vllm-bf16/` - `verify-bf16.md`, `verify-bf16b.md`, `mem-serve.md`, `verify-mem.md`, `verify-4k.md`, `pp2c-serve.md`, `pp2-serve.md`, `verify-pp2.md`
- `tmp/workflows/glm53-engine-survey/report.md` - engine inventory, SGLang and NInfer state
- `reports/research/glm-53-flash/02-model-facts-quality.md` - published quality, external context
- `reports/research/glm-53-flash/03-fit-analysis.md` - fit arithmetic and the candidate table
