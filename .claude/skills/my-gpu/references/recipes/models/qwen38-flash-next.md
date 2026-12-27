---
name: qwen38-flash-next
description: "Use when running Claude Code on a local model with the measured Claude Code launcher, a chat or prompt-read single stream for one user, or a coding harness agent trial with Qwen3.8-Flash-Next (Qwen3.8, qwen38, 180B hybrid MoE): Strata with an IQ3_S GGUF on the RTX PRO 6000 for one user, and FreeToken with the NVFP4 checkpoint for the agent trial."
---

# Qwen3.8-Flash-Next on this rig

Qwen3.8-Flash-Next is a 180B hybrid MoE: a 125B language model with 6B active parameters, a 51B n-gram per-layer-embedding table and a 4B MTP head (license not recorded in the sources). The best measured setup on this rig is Strata with an IQ3_S GGUF at 187.1 tok/s decode over 100-token outputs for one user; the setup that passed the E30 goal-round agent trial is FreeToken (reward 1, context to 118,727 tokens), the Star Colonel's recommendation. Last changed: 2026-12-07.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user - chat, prompt read, Claude Code | Strata v0.1.44.1, IQ3_S GGUF, PRO 6000 | 187.1 tok/s decode over 100-token outputs, first token 0.20 s (tools/strata_bench.py, 9 runs = 3 questions x 3, median) | none registered | [Setup 1](#setup-1---strata-v01441-iq3_s-gguf-pro-6000) |
| Multi-agent - coding harness | FreeToken nightly e0886ccfb, NVFP4 checkpoint, PRO 6000 | agent trial reward 1: 94 steps, 1,283 s, context peak 118,727 tokens, 98.4% of prompt tokens cached | reward 1, or context past 100,000 tokens with no max_tokens hit and no reply without a tool call while the goal is active (E30-H112) | [Setup 2](#setup-2---freetoken-nightly-e0886ccfb-nvfp4-checkpoint-pro-6000) |

## Model

- Checkpoints and builds - `RadixArk/Qwen3.8-Flash-Next-NVFP4`, revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594`: a 126.0 GiB checkpoint, NVFP4 experts with an FP8 PLE table of 47.68 GiB in 128 shards of 320,001,536 rows x 160 B (E30-H107 log, E30-H108)
- Local path - `~/.cache/huggingface/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4/snapshots/<revision>` (r10, r11); absent from the NVMe cache on 2026-12-06
- NAS path - absent: the RadixArk NVFP4 checkpoint is not under `/mnt/nas-shared/models/`; serving the recommended FreeToken setup requires a 126.0 GiB re-download, which the Star Colonel did not order on 2026-12-07. The IQ3_S build was archived on 2026-12-07: 21 files, 86,413,318,046 B, under `/mnt/nas-shared/models/ISTA-DASLab--Qwen3.8-Flash-Next-GSQ-RCO-GGUF/` and `/mnt/nas-shared/models/incoai--Qwen3.8-Flash-Next-DFlash2/`, each with a sidecar, every file's SHA-256 matched on read-back (`tmp/workflows/decisions/archive.md`).
- Strata build - ISTA-DASLab GSQ-RCO IQ3_S GGUF (`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` and `-00002-of-00002.gguf` for the PLE table); the v0.1.44.1 install (Setup 1) downloads 83.6 GB + 5.2 GB MTP tensors into `/home/lab/.cache/strata-data`; the 2026-12-06 fresh clone (Setup 5) downloaded 83.6 GB + 0.34 GB DFlash2 drafter + 2.5 GB vision and engine pack, about 86.4 GB, and that cache is present (measured 2026-12-06)
- License - not recorded in the sources
- Published quality - Strata's authors state IQ3_S "matches the full model" (context, not measured here); publisher card read 2026-12-27 (huggingface.co/Qwen/Qwen3.8-Flash-Next; 125B total, 6B activated, plus 51B n-gram embedding and 4B MTP; context 262,144 native, extensible to 1,000,000): DeepSWE 1.1 58.7, SWE-bench Pro 62.5, SWE-bench Multilingual 81.0, NL2Repo-Bench 48.1, CoWorkBench 73.9, JobBench 55.7, Agents' Last Exam pass@1 24.3 and score 51.2, Toolathlon Verified pass@1 73.5, IFBench 81.3, GPQA Diamond 91.7, HLE 35.9, LiveCodeBench v6 91.9, OSWorld 2.0 binary 19.4 and partial 52.3, AndroidWorld 84.5, LVBench 76.6, RealWorldQA 88.5, MathVision 90.6 without CI and 95.7 with CI; an Artificial Analysis page read 2026-12-27 (Intelligence Index v5.1.1 shows no index score; a v5.0.2 snapshot listed 28): AA-Briefcase v1.1 1560, AA-LCR v1.1 79.7%, AutomationBench-AA v1.5 54.8%, Terminal-Bench 2.1 86.1%, Terminal-Bench 4.0 25.3%, Terminal-Bench 4.1 24.2%, Terminal-Bench-Science 0.1 7.1%, FrontierCode-AA 2.0 27.1%, GDPval-AA v2.1 1642, GPQA Diamond 92.3%, HLE 38.0%, HLE-Diamond 16.3%, MMMU-Pro 79%, SciCode 50.6%, MLCR-AA 20.6%, CritPt v2 Hard Subset 24.5%, tau3-Banking 45.4%, AA-Omniscience v1.1 accuracy 23.53% and non-hallucination rate 53.23%, output speed 89 tok/s (hardware not named).
- Other hardware, context only - the vLLM recipe page (updated 2026-09-10) uses `qwen3_xml` and reports MTP slower than no MTP on 4x H100; the official `nvidia/Qwen3.8-Flash-Next-NVFP4` keeps attention weights in BF16 and its model card serves with 1 MTP draft token; a primitive-ai NVFP4 build reports 74.4 tok/s single stream and about 570 ms first token on an RTX PRO 6000 with `VLLM_PLE_CPU_OFFLOAD=1` and `VLLM_PLE_OFFLOAD_READY_TIMEOUT=1800`, using about 100 GB of host RAM; DGX Spark reports 36.8-45.8 tok/s with MTP 3 draft tokens
- FreeToken paper - [`references/papers/[paper digest] FreeToken.md`](../../../references/papers/%5Bpaper%20digest%5D%20FreeToken.md) (arXiv 2608.16157) predates Qwen3.8 support, so no paper number transfers here
- Upstream status, vLLM, checked on 2026-09-13, none tested here - PR 54129 was still open then (closed unmerged on 2026-09-26); open vLLM PRs that may change the vLLM setup are 56577 (FP8 MTP head), 55557 (FP8 KV cache on the Qwen Sparse Attention layers), 56273 (packed NVFP4 embedding table) and 56240 (FlashInfer PrimTS kernels for Qwen Sparse Attention); SGLang PR 39126 (embedding table read from a file) is merged; llama.cpp issue 28734 reports qwen4exp decode slowing linearly with context length
- Upstream status, FreeToken, checked on 2026-09-15, none tested here - speculative decoding is not implemented for Qwen3.8-Flash-Next: `models/qwen4_exp/weight.py` drops the checkpoint's `mtp.*` head at load, and issue #421 asks for it with no maintainer reply; DSpark draft/verify for DeepSeek-V4 is in the unmerged #70 series; DFlash PR #258 covers Qwen3.6-35B-A3B only; WSL2 pinned memory (PR #233, probe the real WSL pin budget instead of assuming 40% of RAM) is open

## Setup 1 - Strata v0.1.44.1, IQ3_S GGUF, PRO 6000

Status: winner for single user among the Qwen3.8-Flash-Next setups; DeepSeek V4.1 Flash stays the served model under the Star Colonel's 2026-12-07 tie rule (ACC-DSV-27); no agent trial has run on Strata

Strata (MIT, v0.1.44.1, commit `296b59d2`) is an engine built for this model on top of llama.cpp/ggml. It serves a 3.5-bit GGUF (ISTA-DASLab GSQ-RCO IQ3_S) with the model's own MTP head as a 4-token draft. On the RTX PRO 6000 every one of the 24,576 routed experts fits in VRAM, and single-user decode measures 187.1 tok/s median over 100-token outputs, 178.5-183.4 over 2,048-token prose and 177.5 over an 8,192-token output, all on the pinned v0.1.44.1 install; the 262,144-token window is configured capacity and its decode is unmeasured; vLLM with MTP 3 measures 89.3 tok/s median over 1,024-4,096-token outputs, so the comparison is not like-for-like. It answers the OpenAI and the Anthropic Messages API, so Claude Code runs on it directly.

### Serve

```bash
# install once: clones, compiles the engine for sm_120 against /usr/local/cuda (13.2), downloads 83.6 GB + 5.2 GB MTP tensors
git clone --branch v0.1.44.1 https://github.com/Niko1221/Strata.git tmp/strata-v0.1.44.1 && cd tmp/strata-v0.1.44.1  # measured commit 296b59d2; tmp/strata holds Setup 5's HEAD 209be8e6 clone
./setup.sh --yes --family qwen --model IQ3_S --gpu 1 --port 8012 --context 262144 \
  --data-dir /home/lab/.cache/strata-data --no-start
# serve: the generated script pins CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 on the engine
nohup setsid bash -c 'echo $$ > ../../logs/e33-strata-serve.pid; ./run-iq3_s.sh 2>&1 | tee -a ../../logs/e33-strata-serve.log' >/dev/null 2>&1 &
# wait for the model, up to 600 s (startup measured 155 s); stop at once if the server process has exited
n=0
until curl -sf http://127.0.0.1:8012/health | grep -q '"loaded": true'; do
  sleep 10; n=$((n + 10))
  kill -0 "$(cat ../../logs/e33-strata-serve.pid)" 2>/dev/null || { echo "server exited; see logs/e33-strata-serve.log"; break; }
  [ "$n" -lt 600 ] || { echo "not ready after 600 s"; break; }
done
# Claude Code on it, interactive or headless: the launcher from the my-gpu skill (r12)
~/.claude/skills/my-gpu/scripts/claude-qwen38.sh
~/.claude/skills/my-gpu/scripts/claude-qwen38.sh -p "<task>" --permission-mode bypassPermissions --max-turns 30
```

The engine arguments setup writes into `tmp/strata-v0.1.44.1/strata-iq3_s.json`:

```text
strata --pack iq3_s --native Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
  --ple-gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf --expert-profile data/expert-profile.bin
  --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp <data>/mtp/rt --max-context 262144 --kv int8
```

The Claude Code launcher, built by the general recipe [claude-code-launcher](../shared/claude-code-launcher.md) and kept in the my-gpu skill; this block rebuilds it. Strata ignores the model name; the served name `qwen38-flash-next` keeps the same script valid for vLLM ([Setup 3](#setup-3---vllm-0310-nvfp4-with-the-table-in-pinned-host-ram-pro-6000), `QWEN38_BASE_URL=http://127.0.0.1:8011`); 229,376 = the 262,144-token context minus 32,768 output tokens; `xhigh` is the highest effort the Qwen3.8 chat template accepts.

```bash
cat > ~/.claude/skills/my-gpu/scripts/claude-qwen38.sh <<'EOF'
#!/bin/sh
# claude-qwen38 - runs Claude Code against Qwen3.8-Flash-Next served on this workstation; arguments pass through
# Strata on 8012 (r13) by default; QWEN38_BASE_URL=http://127.0.0.1:8011 selects vLLM (r10)
unset ANTHROPIC_API_KEY CLAUDE_CODE_OAUTH_TOKEN

export ANTHROPIC_AUTH_TOKEN='local'
export ANTHROPIC_BASE_URL="${QWEN38_BASE_URL:-http://127.0.0.1:8012}"
export ANTHROPIC_MODEL='qwen38-flash-next[1m]'
export ANTHROPIC_DEFAULT_OPUS_MODEL='qwen38-flash-next[1m]'
export ANTHROPIC_DEFAULT_SONNET_MODEL='qwen38-flash-next[1m]'
export ANTHROPIC_DEFAULT_HAIKU_MODEL='qwen38-flash-next[1m]'
export CLAUDE_CODE_SUBAGENT_MODEL='qwen38-flash-next[1m]'
export CLAUDE_CODE_AUTO_COMPACT_WINDOW='229376'
export CLAUDE_CODE_EFFORT_LEVEL='xhigh'

exec claude "$@"
EOF
chmod 755 ~/.claude/skills/my-gpu/scripts/claude-qwen38.sh
```

### Measured

2026-10-16, round E33 (not yet registered in the ledger), raw data [`reports/results/e33/strata-bench-2026-10-16/`](../../../reports/results/e33/strata-bench-2026-10-16/README.md) and [`reports/results/e33/speed.jsonl`](../../../reports/results/e33/speed.jsonl); `tools/strata_bench.py` suite 1, 3 runs per test, medians with ranges, temperature 0, thinking off, speed only with no correctness check.

| Test | Prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s | Decode tok/s | First token, s |
|---|---:|---:|---:|---:|---|---|---|
| short chat | 46 (43-51) | 0 | 100 (100-100) | 9 | not measured | 187.1 (166.3-250.0) | 0.20 (0.19-0.22) |
| 4K prompt, fresh | 4,019 (4,019-4,019) | 0 | 24 cap | 3 | 4,700.0 (3,245.8-4,711.1) | not measured | 0.87 (0.87-1.25) |
| 16K prompt, fresh | 16,058 (16,058-16,058) | 0 | 24 cap | 3 | 5,871.5 (5,246.3-5,881.4) | not measured | 2.75 (2.75-3.08) |
| agent session, follow-up turns | 14,546 (14,535-14,548) at the last turn | 68.6% (68.5-68.7) | up to 64 | 3 | see below | 180.9 (134.2-252.3) | 0.86 (0.57-1.90) |

- Agent session cache - 68.6% (68.5-68.7) of prompt tokens reused over the follow-up turns; earlier-turn tokens read again per session 73 (3-74), the 13,729 (13,728-13,730) new file tokens read once; first turn (nothing cached) first token 0.53 s (0.49-0.54); whole suite 42 s
- Streamed answers - 2,048-token prose with reasoning off 178.5 and 183.4 tok/s, first token 0.38 s cold and 0.04 s with the prompt cached; with default reasoning 177.5 tok/s over 8,192 tokens, first answer token after 17.1 s of thinking; MTP drafts accepted 1,043 of 1,864 (56%) on the prose run
- Footprint - 58,456 MiB on the card: experts 46.84 GiB (24,576 of 24,576 slots, none served from RAM or CPU), MTP draft 1,098 MiB, KV cache int8 for 262,144 tokens; 27.0 GiB (29.0 GB; the engine reported 27,669 MiB) of VRAM still free; engine resident set 52-53 GB of host RAM with the expert arena pinned (`cudaHostRegister PORTABLE ok`)
- Startup - 155 s to `/health` reporting `loaded: true` (experts read at 1.52 GiB/s for 130 s); the engine compile took under 2 minutes; first install 71 minutes, almost all of it the download at about 23 MB/s
- Claude Code - with the launcher values above, Claude Code 2.1.301 finished the general launcher task (write `fib.py` and tests, run them, all pass) in 4 turns and 26.6 s; a one-word reply took 7.8 s; an earlier run with a plain launcher (no `[1m]`, effort or compact settings) took 4 turns and 40 s, in which the first request carried 73,006 prompt tokens (the user's `~/.claude` setup) and read them in 17.1 s (4,274 tok/s); the second carried 97,208 tokens and reused only 32,768 of them from the cache (13.9 s), cause not found; the third reused 97,263 of 97,304 (0.4 s)
- Anthropic API - `/v1/messages` returns `thinking` blocks with an empty `signature`, then text; a request with one tool returned a `tool_use` block with `stop_reason: tool_use`

### Traps

- Port 8012, not the default 8080 - Strata runs natively here, not in Docker, so it takes the next lab port after vLLM's 8011
- No Hugging Face token - `setup.py` downloads over one `urllib` connection with no `Authorization` header and never reads `HF_TOKEN`; a resumed download continues from its `.part` file and is checked against a pinned SHA-256
- WSL pinning warning is wrong on this host - setup prints "KV streaming off (the driver pins only about 1 GB of RAM)" for any WSL system; the engine then pinned its 46.84 GiB expert arena without failure; the only effect is that the KV cache stays in VRAM, which costs nothing on a 96 GB card
- Hugepages - the engine logs "MAP_HUGETLB unavailable (needed 23983 2 MiB pages, vm.nr_hugepages=0)" and skips transparent huge pages for the arena; loading and serving were not affected
- Thinking budget - a reply that hits `max_tokens` while still thinking has no answer; set `reasoning_budget_tokens` in the request or in `strata-iq3_s.json`
- `--open` - the generated run script opens a text-mode browser inside the server console; its control characters land in the serve log
- One request at a time - the default; `"parallel": N` in the config decodes N together at 10-25% lower speed per request (Strata's own figure, not measured here)

## Setup 2 - FreeToken nightly e0886ccfb, NVFP4 checkpoint, PRO 6000

Status: winner for multi-agent; the Star Colonel's recommendation for this model

### Serve

```bash
# FreeToken nightly: wheels built from commit e0886ccfb, installed into a python 3.12 venv
BASE=https://github.com/FlashML-org/FreeToken/releases/download/nightly
uv venv .venv --python 3.12
UV_TORCH_BACKEND=cu130 VIRTUAL_ENV=$PWD/.venv uv pip install \
  "freetoken[accel] @ $BASE/freetoken-0.1.2%2Bge0886ccfb-cp312-cp312-linux_x86_64.whl" \
  "freetoken_kernel_cache @ $BASE/freetoken_kernel_cache-0.1.2%2Bcu130.ge0886ccfb-py3-none-linux_x86_64.whl"

# serve on P6 (selected by UUID) with the r0 env exported for the JIT kernels
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
ft serve --model ~/.cache/huggingface/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4/snapshots/<revision> \
  --gpu GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5 --host 0.0.0.0 --port 8011 --served-model-name qwen38-flash-next \
  --moe-strategy offload --moe-cache-auto --kv-reserve-tokens 262144 --ple-backend disk \
  --max-seq-len-override 262144 --max-running-requests 4 --cache-type radix --enable-special-token-ckpt
```

The tested launcher is `tmp/freetoken/serve_ft.sh`; the install log is [`logs/e30-freetoken-install.log`](../../../logs/e30-freetoken-install.log). The r0 env is the toolchain env in [toolchain-env](../shared/toolchain-env.md).

### Measured

2026-09-15, E30-H110 to E30-H112; the FreeToken arm and the vLLM arm ran on P6 in one session.

- Load gate (E30-H110, Confirmed) - serving 121 s after launch with a warm page cache (weights 22 s, expert banks 53 s, KV sizing and CUDA graphs 23 s), 93.87 GiB free before load; the first request after startup took 114 s, with its prefill starting about 112 s after it was sent; later requests first token 1.2-2.1 s
- Footprint - 63.3 GiB of expert banks also held in host RAM (no pinned-memory error under WSL2 on this 503 GB host); KV cache 8.59 GiB = 363,712 tokens (1.39 full-window requests); 24 recurrent-state slots; 9.26 GiB VRAM free after CUDA graph capture for batch sizes 1, 2 and 4
- Cache geometry - `--moe-strategy fused` is refused for NVFP4 experts ("nvfp4 experts require --moe-strategy offload or cpu"); with `offload` and `--moe-cache-auto` the cache resolved to 24,576 slots = all 48 x 512 experts at 2,772,480 B each, so decode fetches no expert over PCIe
- Speed, bs=1 - decode 88.1 / 87.2 / 75.5 tok/s over three 4,096-token forced outputs at temperature 0 (median 87.2), first token 1.23-2.08 s for an 83-token prompt; the third run fell to 72.1 tok/s over its last 1,024 tokens when the card reached 91 C with the thermal slowdown active ([`DEF-ENV-12`](../../defects.md)); vLLM with MTP 3, measured immediately before on the same card: 95.4 / 96.5 / 95.5 tok/s, first token 0.23-0.28 s
- Agent trial (E30-H112, Confirmed) - the DeepSeek Harness goal-round trial passed with reward 1 and all five static checks in 94 steps and 110 tool calls in 1,283 s; context rose to 118,727 tokens, 98.4% of the 7.67 M prompt tokens (7,673,083) came from the radix cache, and no reply hit `max_tokens`; the same trial on the vLLM MTP 3 setup ([Setup 4](#setup-4---vllm-nightly-0281rc1dev284--pr-54129-nvfp4-with-the-table-on-nvme-pro-6000)) scored 0 and ended in a 65,536-token runaway reply; one trial per engine, so the pass does not separate the engine from sampling variance
- Decode by context length - from the server log during that trial: median 86.2 tok/s below 50,000 tokens of context, 48.2 at 50,000-100,000 and 57.4 above 100,000, with the card at 89 C mean and the thermal slowdown active in 57 of 90 samples
- Tool gate - the E30-H110 gate request returned content `ready`, `finish_reason` stop, 28 completion tokens (99 reasoning characters) in 113.99 s ([`qwen38-freetoken-h110-gate.json`](../../../reports/results/e30/qwen38-freetoken-h110-gate.json))

### Traps

- Why it is the recommendation - Qwen3.8 support is merged upstream (FreeToken PRs #257 and #311), where the vLLM setup depends on a vLLM PR applied to a nightly; the offload strategy holds all 24,576 routed experts in the GPU cache and reads the 47.7 GiB n-gram embedding table from the checkpoint files; the KV cache holds 1.24x as many tokens; bs=1 decode is 8.7% lower than vLLM with MTP 3 because FreeToken has no speculative decoding for this model yet
- Strategy flag - `--moe-strategy fused` is refused for NVFP4 experts ("nvfp4 experts require --moe-strategy offload or cpu"); use `offload` with `--moe-cache-auto`
- Free card required - launch only with P6 empty, as for vLLM; the measured start had 93.87 GiB free
- Nightly pin - the nightly release is a rolling tag; if the pinned wheels are no longer published, build from source at commit e0886ccfb
- Monitoring - `/metrics` returns 404; readiness is `/health` (`status` loading, then ok), counters are `/v1/stats` or `ft ctl --base-url http://127.0.0.1:8011 stats`, cache geometry is `ft ctl --base-url http://127.0.0.1:8011 cache`
- Sampling - `--sampling-defaults model` (the default) fills temperature 1.0, top_k 20 and top_p 0.95 from the checkpoint; requests honour `ignore_eos` and ignore `min_tokens`
- Tool calling and reasoning - `--tool-call-parser auto` selects `qwen3_coder` and `--reasoning-parser auto` selects `qwen3` for this model; a one-tool probe returned a structured `bash` call with finish_reason `tool_calls`; the chat template accepts reasoning effort `low`, `medium` and `xhigh` (default `xhigh`)

## Setup 3 - vLLM 0.31.0, NVFP4 with the table in pinned host RAM, PRO 6000

Status: recorded - the current vLLM command; one smoke run at 101.59 tok/s, not a benchmark

### Serve

```bash
# prerequisites: the r0 env (conda CUDA 13.2); checkpoint in ~/.cache/huggingface/hub (listed in NVME_PINNED)
export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
vllm serve RadixArk/Qwen3.8-Flash-Next-NVFP4 --revision 7b719225242aacd3dbd3f9407468c2ee9a9d2594 \
  --port 8011 --served-model-name qwen38-flash-next \
  --tensor-parallel-size 1 --max-model-len 262144 --gpu-memory-utilization 0.95 --max-num-seqs 4 \
  --enable-prefix-caching --no-enable-flashinfer-autotune --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"revision":"7b719225242aacd3dbd3f9407468c2ee9a9d2594"}' \
  --engram-config '{"cpu_offload": true}'
```

The launcher is `tmp/qwen38/serve_vllm_v031.sh`, installed by `tmp/qwen38/install_vllm_v031.sh` (`uv pip install "vllm==0.31.0" --torch-backend=auto`). vLLM 0.31.0 was released 2026-10-05; PR 54129 was closed unmerged on 2026-09-26, and 0.31.0 carries merged PR 54371 instead, which keeps the 47.68 GiB embedding table in pinned host RAM and lets the GPU read rows through UVA, so no patch is needed.

Claude Code on this server - the launcher from [Setup 1](#setup-1---strata-v01441-iq3_s-gguf-pro-6000); vLLM rejects any served name but `qwen38-flash-next`. The vLLM invocation from r10:

```bash
QWEN38_BASE_URL=http://127.0.0.1:8011 ~/.claude/skills/my-gpu/scripts/claude-qwen38.sh -p "<task>"
```

### Measured

2026-10-16, no ledger hypothesis, one smoke run and one footprint read.

- Footprint - 79.45 GiB weights on the card, KV cache 8.64 GiB = 298,985 tokens (1.14 full-window requests), 92,174 MiB used at ready; the embedding table is pinned in host RAM, engine process resident set 70.9 GB
- Speed, one smoke run - bs=1 decode 101.59 tok/s over a 2,048-token streamed output, first token 0.32 s; the whole output stayed inside the reasoning block and MTP mean acceptance length fell to 1.76-1.85 on it (2.44-3.03 on short requests), so this is one run, not a benchmark
- Startup - 884 s to `/health` 200 on the first start: weight load 349 s, FlashInfer fused-MoE JIT about 6 min, a sampling JIT about 75 s
- Claude Code - with an earlier plain launcher (no `[1m]`, compact or effort settings) Claude Code 2.1.301 completed a 6-turn task (write `fib.py` and tests, run them) in 22.9 s with every request answered 200; the launcher above has not yet run against vLLM

### Traps

- `--revision` is mandatory offline - a download by commit hash writes no `refs/main`, so `HF_HUB_OFFLINE=1` without `--revision` stops with `LocalEntryNotFoundError`; the MTP draft config does not inherit the target revision, hence `revision` inside `--speculative-config`
- `--engram-config` - `cpu_offload` already defaults to true when the model has PLE layers on CUDA; under WSL2 it requires `VLLM_WSL2_ENABLE_PIN_MEMORY=1` ("Engram CPU offload requires UVA support"); `VLLM_PLE_MMAP*` and `VLLM_PLE_CPU_OFFLOAD` do not exist in 0.31.0
- Anthropic Messages API - `POST /v1/messages` and `/v1/messages/count_tokens` are on by default; reasoning returns as `thinking` blocks, tool calls as `tool_use` blocks

## Setup 4 - vLLM nightly 0.28.1rc1.dev284 + PR 54129, NVFP4 with the table on NVMe, PRO 6000

Status: recorded - the E30 benchmark build; superseded as the current command by vLLM 0.31.0

### Serve

```bash
# prerequisites: the r0 env (conda CUDA 13.0) and vLLM nightly 0.28.1rc1.dev284 with PR 54129 applied
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
export VLLM_PLE_MMAP=1 VLLM_PLE_MMAP_READAHEAD=8192
vllm serve RadixArk/Qwen3.8-Flash-Next-NVFP4 --port 8011 --served-model-name qwen38-flash-next \
  --tensor-parallel-size 1 --max-model-len 262144 --gpu-memory-utilization 0.95 --max-num-seqs 4 \
  --enable-prefix-caching --no-enable-flashinfer-autotune --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

The tested launcher is `tmp/qwen38/serve_vllm.sh`, started with `GPU_UTIL=0.95 SPEC_CONFIG='{"method":"mtp","num_speculative_tokens":3}'`.

### Measured

2026-09-13 to 2026-09-15, E30-H107 to E30-H109 and the E30 agent trials; raw files under [`reports/results/e30/`](../../../reports/results/e30/).

| State | Weights resident | Embedding table | KV cache | bs=1 decode | First token |
|---|---|---|---|---|---|
| no MTP, utilization 0.93 | 74.35 GiB | 47.68 GiB on NVMe | 488,743 tokens (1.86 full-window requests) | 66.5 / 66.4 / 62.1 tok/s at short context | 0.20-0.22 s |
| MTP 3, utilization 0.95 | 79.43 GiB | 47.68 GiB on NVMe | 293,317 tokens (1.12 full-window requests) | 89.3 / 86.8 / 91.1 median 89.3 (1.34x no MTP) | 0.23-0.25 s |

- Card total - P6 read 89,782 MiB of 97,887 MiB with the no-MTP load (E30-H108)
- Load gate (E30-H107, Confirmed) - the engine loaded the checkpoint and returned a finite completion ("ready", 28 completion tokens, finish stop) on 2026-09-13
- MTP speed - three 1,024 / 4,096 / 4,096-token forced outputs at temperature 0: 89.3 / 86.8 / 91.1 tok/s, first token 0.23-0.25 s, for 5.08 GiB more weights; mean acceptance length 2.32-2.72 tokens per step, acceptance by draft position 0.66-0.79 / 0.43-0.57 / 0.23-0.41
- Without MTP - decode 66.5 tok/s at short context on an idle card, first token 0.2 s; a 16,384-token output averages 47.5 tok/s (54.8 in the first 1,024 tokens, about 46 from token 5,120 on); a 1,024-token re-check after idle gave 66.5 tok/s with the card at 82-87 C and 270-286 W of its 300 W limit
- Prefill - a 9,170-token prompt prefills in 7.97 s cold and 2.20 s with the prefix cached (without MTP)
- Startup - weight load 94-102 s from a warm page cache; engine init 459 s on the first start, including a ~6 min FlashInfer fused-MoE JIT cached under `~/.cache/flashinfer`, and 35 s on later starts
- Sampling - keep the checkpoint's `generation_config.json` defaults (temperature 1.0, top_p 0.95, top_k 20); two greedy (temperature 0) runs of a long code task never left the reasoning block (8,027 and 16,384 tokens, no answer)
- Host driver 616.92 or later - on driver 596.72 a prefix-cache hit on a cached recurrent (Mamba) state returned garbage from the first token for some prompt shapes: the 21,445-token, 4-tool agent request gave a bad cache fill 12 of 15 times (MTP acceptance under 0.10), fresh prefills were always clean, and every E30 agent trial on that driver ended in a reasoning loop with no tool call ([`DEF-ENV-11`](../../defects.md), replay in `notebooks/agentic-codegen/03-kj-e30-degeneration-replay.ipynb`); after the upgrade to 616.92 the same server command gave 0 bad fills in 18 and bs=1 MTP decode 98.2 / 84.2 / 71.0 tok/s (median 84.2, the third run with the card at 86 C), the same class as on 596.72
- Tool calling - the chat template emits `<tool_call><function=…>`; `qwen3_xml` is the parser the vLLM recipe page for this model uses, and `qwen3_coder` selects the same parser class in this nightly; exercised in the E30 agent benchmark, where an earlier trial received 53 responses carrying 78 tool calls and the recorded trial 60 responses, all parsed into structured `tool_calls`; 4 of the 60 carried arguments the harness could not use (no `commands` key once, `commands` as a string that is not valid JSON twice, a call to a nonexistent `write_file` tool once)

E30 agent benchmark trials on this setup, one trial each:

| Date and harness | Reward | Steps and time | Requests | Prompt tokens (cached) | Generated | Decode tok/s | Prefill tok/s | Ending |
|---|---|---:|---:|---|---:|---|---:|---|
| 2026-09-13, Meta-Harness, 60-turn limit | 0 | 60 turns, 514 s of the 2,700 s timeout | 60 | 1,597,263 (86%) | 31,493 | 75.8 | 6,587 | wrote 4 configuration files and no source; both turns that wrote `src/index.ts` were among the 4 with unusable arguments |
| 2026-09-13 23:41, Meta-Harness with `write_file`, no turn limit | 1 (5 of 5 checks, build ok) | 212 turns, 14,400 s timeout | 211 | 12,761,750 (94%) | 1,005,994 | 75-100 per request | 5,305 | Galata screenshot shows the widget has no `id`, so the extension does not work in use; 97 replies carried no tool call because the thinking block degenerated into repeated tokens, mostly past 58k tokens of context; 18 replies that never stopped took 195 of the 238 request-minutes (no `max_tokens` in the harness; the 900 s client timeout retried each up to five times) |
| 2026-09-14 21:47, DeepSeek Harness headless (driver 616.92) | 0 (3 of 5 checks, build failed on two uncompiled type errors, no CSS) | 44 coherent steps, 381 s | 45 | 1,895,395 (89%) | 26,797 | 85.3 | 6,478 | a reply at 62k tokens of context lost track of its tool results and carried no tool call (MTP acceptance 18-29% against 50-63% before) |
| 2026-09-14 21:56, Meta-Harness with `write_file` (driver 616.92) | 0 | correct extension built by step 144 of 228 in 40 minutes, no reward | 228 | 15,313,660 (95%) | 225,253 | 52.5 | 5,146 | never confirmed the two-step `task_complete`; a Ctrl-D at step 227 exited the shell before the verifier ran; past 99k tokens of context 62 replies carried no tool call and MTP acceptance fell to 0.34-0.40 |
| 2026-09-15 09:28, DeepSeek Harness goal rounds (driver 616.92) | 0 (build ok, no CSS) | 2,163 s; round 1 started the second turn without writing, then a 65,536-token `...` runaway stopped the goal driver on `max-tokens` | 21 | 1,711,095 (87%) | 161,334 | 86.5 | - | card throttled at 91 C; the runaway ran at MTP acceptance 1.00 |

- From 2026-09-14 the benchmark sends `max_tokens` 65,536 and `presence_penalty` 1.0 with every request; the chat template's reasoning effort is `xhigh` by default, the highest it accepts

### Traps

- Memory setting - MTP needs `--gpu-memory-utilization 0.95`; at 0.93 startup stops with "7.57 GiB KV cache is needed, which is larger than the available KV cache memory (6.58 GiB)"
- Free card required - the load needs ~90 GiB; under WSL2 another process's VRAM is evicted rather than refused, and the engine then fails its staging check at 0.0 GiB free (load took 1,142 s on a shared card) - launch only when `nvidia-smi -i 1` reads under 1 GiB used
- One card only - pipeline parallelism raises `NotImplementedError` whenever `ple_layer_ids` is set (`config.py:879`), so the model cannot be split across the PRO 6000 and PRO 4000
- Check the patch - GNU patch once rejected 4 hunks of PR 54129 without stopping; the table is then allocated densely in VRAM and the load fails with a 95.37 GiB OOM

## Setup 5 - Strata fresh clone 209be8e6, engine 0.1.73, IQ3_S GGUF, PRO 6000 - quality run

Status: recorded - the 2026-12-06 fixed-set quality run; it ran no speed test, so the speed figures stay with Setup 1.

### Serve

A fresh clone of `https://github.com/Niko1221/Strata.git` at HEAD `209be8e6` (committed 2026-12-05 22:12:29 +0100, newer than the v0.1.44.1 commit `296b59d2` that Setup 1 pins) uses the `terminal/` layout and reports engine 0.1.73. Install without starting the server, from the project root:

```bash
git clone https://github.com/Niko1221/Strata.git tmp/strata && cd tmp/strata
./setup.sh --yes --family qwen --model IQ3_S --gpu 1 --port 8012 --context 262144 \
  --data-dir /home/lab/.cache/strata-data --no-start
```

Then serve:

```bash
cd tmp/strata/terminal && setsid nohup bash run-iq3_s.sh > ../../../logs/qwen-quality-serve.log 2>&1 < /dev/null &
```

- Checkpoint: the ISTA-DASLab GSQ-RCO IQ3_S GGUF in two files, 83.6 GB of weights plus a 0.34 GB DFlash2 drafter and 2.5 GB of vision encoder and engine pack, about 86.4 GB under `/home/lab/.cache/strata-data`; IQ3_S is a 3.5-bit GGUF.
- Engine log at serve time: expert cache auto with all 24,576 of 24,576 routed experts resident in VRAM (46.84 GiB), the PLE table of 320,001,536 rows read from host RAM, max context 262,144, KV int8, vision on, DFlash2 drafter at spec 8 and draft confidence 0.55, no MTP layer loaded, 38,690 MiB of VRAM free with everything loaded.
- Served as `qwen3.8-flash-next-iq3_s` on `127.0.0.1:8012`; the runner requested the name `qwen38-flash-next`. `/health` reported `"loaded": true` about 93 s after launch.

### Measured

Measured 2026-12-06, 23:51:30 to 23:52:06 CET; report 28; `logs/quality-qwen38.csv`, `tmp/workflows/qwen-run/run.md` and `verify.md`.

| Build | Quantization | Overall | Arithmetic | Conversion | Code | Fact | Latency mean / max (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | Strata IQ3_S, 3.5 bpw | 60/60 = 100.0% | 24/24 | 12/12 | 12/12 | 12/12 | 0.60 / 1.31 |

- The same 60 items (q01-q60) that the DeepSeek builds ran in report 27, one request at a time, temperature 0, `max_tokens` 8192, stream false; the last `ANSWER:` line is compared exactly after strip and casefold.
- 60/60 equals each DeepSeek served build (WaveCut IQ1_M 1.75, converted ISTA 2.00 and WaveCut Coder IQ2_XXS) and the hosted reference, all 60/60 = 100.0%; the set is at its ceiling, so it shows no quality lead in either direction.
- The run took 36 s of wall time for 60 requests; latency mean 0.60 s, max 1.31 s at q38 (323 completion tokens).
- The probes `What is 2+2?` and `What is 1234*2?` returned 4 and 2468 before the run; an independent verify pass recomputed 60/60 from the CSV, re-scored five items by hand and matched every row's token counts to the engine log.

### Traps

- No speed test ran on this install: the 187.1 tok/s figure is the Setup 1 100-token short-chat median from 2026-10-16, not a 512-token reading and not this engine version.
- The serve log's short-answer `[strata] done:` rates time short replies to the whole second; they are not 512-token readings and no speed figure uses them.

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| Incremental 2 GiB CUDA allocations on P6 to a 92 GiB self-imposed cap | reached the 92.0 GiB cap without a single RuntimeError and read 93.9 GiB free after release; no foreign hold exists, usable P6 capacity is about 94 GiB | E30-H106 | Refuted |
| vLLM's load-time memory report against the 101.7 GiB file-byte prediction | 74.35 GiB weights against the 126.0 GiB +/-5% bar (-41%), because the PLE table left VRAM under PR 54129 mmap; KV 6.55 GiB per full-window request against 6.0 GiB +/-20% (+9%) | E30-H108 | Refuted |
| FreeToken without speculative decoding against vLLM nightly + PR 54129 with MTP 3 | 87.2 tok/s median against 95.5 tok/s (-8.7%), first token 1.23-2.08 s against the 1.0 s bar; the unthrottled windows peak at 88.8 tok/s | E30-H111 | Refuted |

## Under test

| Hypothesis | Lever | Control setup | Bar |
|---|---|---|---|
| E30-H109 ple-offload-engine-bakeoff | engine and offload mechanism: vLLM `VLLM_PLE_MMAP` from PR 54129 against llama.cpp `-lzm auto`, same model and single stream | the vLLM arm, Setup 4 without MTP: 66.5 tok/s bs=1 at the 262,144 window | Refuted unless the two engines differ by more than 15% in bs=1 decode tok/s at the native 262,144 window; inside 15% the stack-agnostic law holds and the merged llama.cpp engine wins on operability alone; the llama.cpp arm has not run |

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| llama.cpp `-lzm auto` on the NVFP4 checkpoint (arm 2 of the bakeoff) | arm never run | E30-H109 |
| MTP on outputs past 4,096 tokens; MTP with 1 or 2 draft tokens; MTP acceptance at the checkpoint sampling temperature | not measured | - |
| vLLM 0.31.0 agent benchmark trials, outputs past 2,048 tokens, prefill rates | not measured on 0.31.0 | - |
| FreeToken outputs past 4,096 tokens, long-prompt prefill, `--ple-backend pinned`, concurrency above 1 | not measured | - |
| Strata IQ3_S answer quality against the NVFP4 checkpoint | the IQ3_S build scored 60/60 on the fixed 60-item exact-answer set on 2026-12-06 (Setup 5); a head-to-head against the NVFP4 checkpoint was not run; Strata's authors state IQ3_S "matches the full model" | - |
| Strata agent benchmark trials, long interactive Claude Code sessions, the PRO 6000 + PRO 5000 layer split that `setup.sh --check` recommends, concurrency above 1 | not measured | - |
| Two-card serving of Qwen3.8 | vLLM pipeline parallelism raises `NotImplementedError` with `ple_layer_ids` (`config.py:879`); Strata's two-card split not measured | - |
| Public quality benchmarks for this checkpoint and the IQ3_S GGUF | no public benchmark ran locally; the fixed 60-item exact-answer set ran on IQ3_S at 60/60 (Setup 5); publisher figures not in the sources | - |

## Sources

- [`reports/results/e33/strata-bench-2026-10-16/README.md`](../../../reports/results/e33/strata-bench-2026-10-16/README.md), `results.json`, `reports/results/e33/speed.jsonl`, `smoke-chat.json`, `smoke-messages.json`, `smoke-tool.json` - round E33, 2026-10-16, not yet in the ledger
- [`reports/results/e30/qwen38-freetoken-h110-gate.json`](../../../reports/results/e30/qwen38-freetoken-h110-gate.json), [`qwen38-freetoken-bs1-decode-h111.json`](../../../reports/results/e30/qwen38-freetoken-bs1-decode-h111.json), [`qwen38-vllm-mtp3-bs1-decode-h111.json`](../../../reports/results/e30/qwen38-vllm-mtp3-bs1-decode-h111.json), [`agent-qwen38-freetoken-dsh-goal-run1.json`](../../../reports/results/e30/agent-qwen38-freetoken-dsh-goal-run1.json)
- [`reports/results/e30/qwen38-vllm-bs1-decode.json`](../../../reports/results/e30/qwen38-vllm-bs1-decode.json), [`qwen38-vllm-mtp3-bs1-decode-driver616.json`](../../../reports/results/e30/qwen38-vllm-mtp3-bs1-decode-driver616.json), [`agent-qwen38-mtp3-dsh-goal-run1.json`](../../../reports/results/e30/agent-qwen38-mtp3-dsh-goal-run1.json), [`agent-qwen38-mtp3-dsh-driver616-run1.json`](../../../reports/results/e30/agent-qwen38-mtp3-dsh-driver616-run1.json), `agent-qwen38-mtp3-metaharness*.json`
- [`logs/e30-freetoken-install.log`](../../../logs/e30-freetoken-install.log), `logs/e30-freetoken-serve.log`, `logs/e30-h111-bs1.log`, `logs/e30-h111-p6-thermal.log`, `logs/e30-h112-p6-thermal.log`, `logs/e30-agent-qwen38-freetoken-dsh-goal-run1.log`, `logs/e33-strata-serve.log`
- [`docs/experiments/quantized-inference-experiments.md`](../../experiments/quantized-inference-experiments.md) - E30-H106 to E30-H112
- [`docs/experiments/e30-agentic-codegen-benchmark-spec.md`](../../experiments/e30-agentic-codegen-benchmark-spec.md) - the E30 agent task and verifier
- [`references/papers/[paper digest] FreeToken.md`](../../../references/papers/%5Bpaper%20digest%5D%20FreeToken.md) - FreeToken design paper, arXiv 2608.16157
- Old recipes r10, r11 and r13 (snapshot `tmp/workflows/recipes-per-model/before/docs-recipes/`), absorbed here
- [`reports/research/deepseek-v41/28-qwen-2026-12-06.md`](../../../reports/research/deepseek-v41/28-qwen-2026-12-06.md) - the 2026-12-06 fixed-set comparison and the fresh-clone install (Setup 5)
- [`reports/research/deepseek-v41/27-quality-2026-12-06.md`](../../../reports/research/deepseek-v41/27-quality-2026-12-06.md) - the hosted 60/60 reference and the three local builds' fixed-set quality
- [`logs/quality-qwen38.csv`](../../../logs/quality-qwen38.csv), `tmp/workflows/qwen-run/run.md`, `verify.md` - the 2026-12-06 quality run
