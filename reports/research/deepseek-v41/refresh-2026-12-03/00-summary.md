# DeepSeek V4.1 Flash-1017 - serving path for this rig, 2026-12-03

Scope: the five refreshed reports and their verifications in this directory, filtered by the rig facts (RTX PRO 6000 Max-Q 96 GB at nvidia-smi index 1; PRO 5000 held by another process; host RAM 503.2 GiB; no GPU peer-to-peer under WSL2) and by the 3-bit floor.

## Ranking

| Rank | Engine and checkpoint (repo id @ revision) | Cards | Single-user decode | Concurrency | Install cost | Risk |
|---:|---|---|---|---|---|---|
| 1 | FreeToken + `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e10` | 1 | 21.3 tok/s estimate (15-39); 40.5 measured on a Server Edition card, native Linux | Yes: continuous batching, `--max-running-requests` | Low: prebuilt nightly wheel and kernel cache | WSL2 pin cap; 1017 load unproven; CPU-pin contention |
| 2 | llama.cpp + `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` UD-Q4_K_XL with the Q6_K Engram @ `dfcee0ec` | 1 | 14.5 tok/s estimate (10.5-23.7) | Yes: `-np` slots, continuous batching | Medium: CUDA build, 500.7 GB download | sm_120 with `--ple` unverified; gibberish if the MXFP8 table is read |
| 3 | llama.cpp + same repo, UD-Q8_K_XL with the Q6_K Engram @ `dfcee0ec` | 1 | 13.0 tok/s estimate (9.4-20.8) | Yes: `-np` slots | Medium: same build; 434.8 GiB RAM, 30 GiB spare | Same as rank 2 |
| 4 | vLLM + `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` @ `3ae9c0d3` | 1 or more; untested | None on sm_120; blocked by vLLM issue #56837 | Yes in principle | High: vLLM build with PR #61530 | SM120 sparse-MLA kernel missing; not runnable today |
| 5 | vLLM + vllm-exl3, `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` @ `df0e545f` | 2 | 277-289 tok/s claimed on 2 cards (224 GPU-only); none on 1 | Yes | High: TP2 kit and EXL3 patches | Needs two 96 GB cards; this rig has one free |

The Unsloth UD-IQ3_XXS, UD-IQ3_S and UD-Q3_K_XL files are excluded per tensor: they carry 41.26, 14.51 and 8.71 GB of IQ2 tensors.

SGLang is not ranked: the smallest verified layout is 4x 96 GB (community kit) and the official recipe is 8x 96 GB, while one card holds 102.7 GB against 307.5 GB of non-Engram weights. Strata is not ranked: V4.1 support was removed in v0.2.14 (2026-11-15), and the last working release, 0.2.13 with engine `strata-dsv41` 0.1.59, offered the 1.75-2.25 bpw ISTA sets plus UD-Q8_K_XL, which was never measured on one 96 GB card.

Not shortlisted: fork-only engines (`mxxm-t` mx-llama.cpp, `nathanmp` delphi.cpp), MXFP4 repacks with no size saving (`magnitudedev`, `kernelpool`), and formats with unfinished engines (GRAFT, exlr8).

## Recommended campaign path

Run FreeToken with the official checkpoint on the PRO 6000 (index 1). It has the highest estimate, keeps the official weights, holds the only measured anchor from a checkpoint at or above the floor (40.52/40.68 tok/s, PR #603, Server Edition, native Linux, batch 1, 128 output tokens), and streams the 189 GiB Engram table from NVMe instead of holding it in RAM.

Checkpoint, 510.31 GB (475.25 GiB) in 48 shards:

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 --max-workers 8
```

The download is already running into the HF cache at `/home/lab/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017`; serve from the revision directory `snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170` below it.

NAS alternative, if the HF download fails. NAS reads measured 4 MB/s on 2026-09-14, about 35 hours for 510 GB:

```bash
mkdir -p /home/lab/models
rsync -a --info=progress2 \
  /mnt/nas-shared/models/deepseek-ai--DeepSeek-V4.1-Flash-1017/ \
  /home/lab/models/DeepSeek-V4.1-Flash-1017/
```

Serve from `/home/lab/models/DeepSeek-V4.1-Flash-1017` in that case.

Checkpoint check before the first boot: 48 `*.safetensors` files, `du -sbL <snapshot>` = 510,296,708,312 B, and `sha256sum config.json` = `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879`.

Engine install, nightly wheel and kernel cache, already running in this session:

```bash
uv pip install \
  "freetoken[accel] @ https://github.com/FlashML-org/FreeToken/releases/download/nightly/freetoken-0.2.3%2Bg1bfb1a9e4-cp312-cp312-linux_x86_64.whl" \
  "freetoken_kernel_cache @ https://github.com/FlashML-org/FreeToken/releases/download/nightly/freetoken_kernel_cache-0.2.3%2Bcu130.g1bfb1a9e4-py3-none-linux_x86_64.whl"
ft bench serve --help
```

If `ft bench serve` is absent (PR #974 merged 2026-12-03, after the 0.2.3 release), install from the verified commit:

```bash
git clone https://github.com/FlashML-org/FreeToken.git /home/lab/opt/FreeToken
cd /home/lab/opt/FreeToken
git checkout bd210ed115744c02e7d4f96d61b1e4b8b34278c1
uv venv && source .venv/bin/activate && uv pip install -e ".[accel]"
```

Calibrate, then serve:

```bash
ft bench bw --model dsv4.1-flash --gpu 1

ft serve \
  --model /home/lab/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170 \
  --gpu 1 --moe-strategy hybrid --moe-cpu-layers auto --moe-cache-auto \
  --kv-reserve-tokens 8192 --max-running-requests 32 \
  --enable-cache-report --enable-timings-report
```

`ft bench bw` must run once before the first serve; without its profile a hybrid locked layer fetches at most one expert per step. `--moe-cpu-layers auto` selects the WSL2 pin-probe path, which measures the 40% pin budget instead of aborting at it. `--max-running-requests 32` sets the top of the sweep and sizes the CUDA graphs; if the boot refuses 32, use the largest count that boots and end the sweep there. The ready line is `API server is ready to serve on 127.0.0.1:1919`.

Smoke test before any benchmark:

```bash
curl -s http://127.0.0.1:1919/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"What is 2+2? Answer with one number."}],"max_tokens":16,"stream":false}'
```

A correct `4`, then the same request with `1234*2` returning `2468`, precedes the sweep.

Concurrency sweep, c = 1, 2, 4, 8, 16, 32:

```bash
cd /home/lab/workspace/learning/projects/gpu-benchmark
python src/scripts/bench_saturation.py \
  --base-url http://127.0.0.1:1919 \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --levels 1,2,4,8,16,32 --max-tokens 256 --repeats 3 \
  --csv-out logs/rerun-freetoken-saturation.csv \
  --md-out tmp/workflows/bench-rerun/freetoken-saturation.md
```

The client posts to `POST /v1/chat/completions` with `stream: true`, `temperature: 0`, `max_tokens: 256` and `ignore_eos: true`; it runs each level three times and writes per-request rows to the CSV named by `--csv-out` and the summary to the markdown named by `--md-out`; both flags are required, and a rerun must use fresh paths so the campaign records stay untouched. If FreeToken rejects `ignore_eos`, remove that field; the request still uses the chat template.

Record from the CSV and the summary: tok/s per request (mean and median), aggregate tok/s (mean and max per level), time to first token (mean), and the maximum aggregate with the level that produced it. The summary file prints the maximum on its last line.

`ft bench serve --workload aime --backend openai-chat --bs 1 --output-len 128` gives the single-user reference on a standard workload; keep it as the c=1 cross-check.

If the FreeToken load probe fails, fall back to rank 2: llama.cpp with UD-Q4_K_XL, `--ple` Q6_K Engram, `--n-cpu-moe 30`, `--no-op-offload`.

## Blockers

| Blocker | Check that clears it |
|---|---|
| The checkpoint is incomplete; the HF download is early and the NAS reads at 4 MB/s | 48 `*.safetensors` files, config sha256 = `8be45ce0...`, and a `du -sb` total of 510.30 GB (510,296,708,312 B from HF, 510,311,074,523 B for the NAS archive) |
| The WSL2 pin budget is 201.3 GiB (40% of 503.2 GiB) against 268.95 GiB of expert banks; a plain boot aborts at `_check_pin_budget` | The boot line `--moe-cpu-layers auto (pin probe): pinned N MoE layers (X GiB) ... locked M [...]` and the ready line on 127.0.0.1:1919; on failure set `FREETOKEN_PIN_BUDGET_GB` below 201 and retry |
| The 1017 revision is unproven on this engine under WSL2: issue #745 is an unresolved load failure on a Desktop bundle, and #744 ran an older nightly | `PYTHONPATH=python python scripts/checkpoint_diagnose/diagnose.py <model dir>` reports the load belongs to the engine, then the 2+2 and 1234*2 probes |
| `ft bench serve` may be absent from the nightly wheel | `ft bench serve --help` succeeds; otherwise the source pin `bd210ed` |
| A foreign thread on a spinning CPU-MoE pool core halves decode (23 to 11 tok/s, issue #744), and this workstation runs other projects | Fence the server's CPU pool with `taskset` or a cgroup, then compare one run with and without a foreign load |
| GPU 1 must stay free; the Max-Q is 300 W and DEF-ENV-12 measured 88.1 to 72.1 tok/s at 91 C | `nvidia-smi -i 1 --query-gpu=memory.used,temperature.gpu,clocks.sm --format=csv` before and during the sweep |
| Engram row reads use io_uring or a pread pool; WSL2 behaviour is unmeasured | The boot line names the disk backend, either wait-sync or launch-gating, and the first TTFT |

## Open questions

1. Does the 3-bit floor apply per tensor or per checkpoint? Per tensor excludes Unsloth UD-IQ3_XXS (394.7 GB, 41.26 GB of IQ2 tensors) and leaves UD-Q4_K_XL as the llama.cpp fallback; per checkpoint UD-IQ3_XXS is admissible at 19.3 tok/s estimated, above UD-Q4_K_XL's 14.5.
2. How many of the 40 layers does the WSL2 pin probe pin? The split moves the FreeToken estimate between about 16 and 23 tok/s.
3. Does `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` (399.6 GiB, GPQA-D 92.93 against 92.77 source) load in FreeToken once vLLM #56837 closes or a FreeToken NVFP4 path exists? It is not in the known-good table.
4. If the PRO 5000 is freed, does llama.cpp `--tensor-split` across 96 + 72 GB raise decode? Layer splits need no peer-to-peer and the expert budget rises from 77.5 GB to about 137 GB, but no measurement exists.
5. How much does the Max-Q lose to throttling during a 30-minute sweep at 300 W?
6. Does Strata re-add DeepSeek? The maintainer said it would on 2026-11-19; v0.2.24 still refuses it, so it stays unranked.

<!-- complete -->
