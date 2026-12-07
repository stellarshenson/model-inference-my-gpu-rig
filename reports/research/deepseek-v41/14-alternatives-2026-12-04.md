# DeepSeek V4.1 Flash-1017 alternatives: capability, rig fit and ranked shortlist

2026-12-04. Question: is there an open-weight model with similar or better performance than DeepSeek V4.1 Flash-1017, but a better recipe and size for this workstation? Answer: no model is both comparable-or-better on the live index and better sized. Three candidates trade measured or estimated quality for a better recipe. The bar to beat is the current DeepSeek serve: 30.51 tok/s single-stream maximum (25.53 mean) and 109.8 tok/s aggregate at 32 requests, measured here on 2026-12-03.

Labels: **measured here** = this workstation, date given; **reported** = named third party on named hardware; **vendor** = model card or vendor run; **estimate** = arithmetic in the cited local report or workflow note. TB = Terminal-Bench; HLE = Humanity's Last Exam, and HLE-D its Diamond subset. AA = Artificial Analysis Intelligence Index v5.0.2, the version live on every AA page read on 2026-12-04. AA rebased the index at v5 on 2026-10-27; v4.3.2 scores are not comparable and appear only where a source still uses them.

This report applies the corrections in `tmp/workflows/deepseek-v41-alternatives/verify.md` to the capability and fit steps. The corrections that change a reading are the ERNIE rows, the live AA v5.0.2 pair, the Ergo FrontierCode value, the Hy4 Terminal-Bench 4.0 value, and the DeepSeek LMArena row.

Baseline: DeepSeek V4.1 Flash-1017, 763B total (model card; the named 552B backbone and 196B Engram sum to 748B, so they are not the whole model), 16B active in decode, MIT, released 2026-10-17. Served here with llama.cpp on the ISTA-DASLab IQ2_XS 2.25 bpw set with the IQ4_NL Engram as shard 6, `--n-cpu-moe 20`, `-t 16`, one RTX PRO 6000: 30.51 tok/s single-stream maximum / 25.53 mean, 109.8 tok/s aggregate at 32 requests (measured at the default 32 threads; the sweep was not repeated at `-t 16`), 265.82 GB download.

## Capability

### Artificial Analysis Intelligence Index v5.0.2

All values are AA-run (independent), Max effort unless noted. `n/p` = not published by AA.

| Model | Total / active params | AA II v5.0.2 | HLE | AA-LCR | SciCode | TB 4.0 | TB 4.1 | FrontierCode 2.0 | MMMU-Pro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Kimi K3.1 Pro | 2.8T / 104B | **47** | 52.5 | 86.3 | 60.8 | 67.2 | 68.2 | 25.5 | 84 |
| Amazon Ergo | 1.1T / 55B | **38** | n/p (HLE-D 20.5) | n/p | n/p | n/p (vendor 46.2) | 49.0 | 28.8 | n/p |
| Tencent Hy4 | 774B / 50.2B | **35** | n/p (HLE-D 32.7) | n/p | n/p | 37.4 (Vals 39.4) | 37.9 | 31.2 | n/p |
| DeepSeek V4.1 Flash-1017 (baseline) | 763B / 16B | **32** | 43.3 | 82.7 | 55.9 | 33.8 | 32.3 | 28.2 | 81 |
| GLM-5.3 (full) | 753B / 40B | **32** | 42.3 | 79.7 | 59.0 | 41.9 | 40.9 | 21.6 | n/p |
| MiniMax-M3.1-Flash | 428B / 23B | **29** | 48.0 | 79.7 | 53.4 | 25.8 | 25.8 | 20.8 | 79 |
| GLM-5.3-Flash | 321.3B / 16.74B | **28** | 39.9 | 80.0 | 51.6 | 32.8 | 32.8 | 17.2 | n/p (NVIDIA 76.9) |
| Qwen3.8-Flash-Next | 180B / 6B | **28** | 38.0 | 79.7 | 50.6 | 25.3 | 24.2 | 27.1 | 79 |
| Hy4 Flash | 220B / 12B | **24** | n/p (HLE-D 17.9) | n/p | n/p | 17.2 | 17.2 | 20.0 | n/p |
| Ling-3.2-air | 124B / 5.5B | **23** | n/p (HLE-D 10.6) | n/p | n/p | 26.8 | 27.3 | 8.1 | n/p |
| GPT-OSS-120B | 117B / 5.1B | **4** (High effort) | 19.6 | 52.0 | 34.0 | 0.0 | 0.0 | 0.0 | n/p |

Parameter notes: AA lists Qwen3.8-Flash-Next at 176B against the vendor's 180B, and GLM-5.3-Flash at 320B against the config's 321.3B. GLM-5.3-Flash active parameters are 16.74B without the embedding table, 17.38B with it, 17.94B with vision and 17.76B with the MTP layer; no combination gives the card's 18B exactly.

Sources for this table: AA model pages S1-S10, S12 and S13. The FrontierCode value for Ergo is 28.8 (verify correction V6); Hy4 Terminal-Bench 4.0 is published by AA at 37.4, with Vals at 39.4 (V7); GPT-OSS-120B's 4 is at High effort, not Max (V16).

No AA row exists for ERNIE 5.5 Flash Preview (the AA page 404s on 2026-12-04) or for Nemotron 3 Super on the live index. ERNIE's vendor runs are in the next table. Nemotron's AA reading is 12.8 on 2026-10-20, before the v5 rebase, so it is not placed on this table.

### Vendor and third-party per-benchmark evidence

The label in each cell names who ran it: AA (independent), NVIDIA, Vals AI, Red Hat, RadixArk, or vendor (the model card).

| Model | GPQA-Diamond | AIME | LiveCodeBench | DeepSWE 1.1 | Terminal-Bench 4.0 | LMArena text |
|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash-1017 | 92.77 (NVIDIA, GB300) | n/p | n/p | 77.0 (vendor, Mini-SWE-V2) | 42.3 (vendor, Claude Code) | no 1017 row; 1475 belongs to the 2026-09-10 checkpoint |
| Kimi K3.1 Pro | 94.2 (vendor) | n/p | n/p | 75.5 (vendor) | 65.7 (vendor) | K3 1488, #19 overall / #1 open; K3.1 1482-1488 on aggregators, first-open disputed |
| Amazon Ergo | n/p | n/p | n/p | 74.2 (vendor) | 46.2 (vendor) | Agent Arena 1108, #4 open; WebDev 1612, #12 open |
| Tencent Hy4 | n/p | n/p | n/p | n/p | 39.4 (Vals); 37.4 (AA) | n/p |
| GLM-5.3 | 91.7 (AA) | n/p | n/p | n/p | 41.9 (AA) | 1482, #26 overall / #2 open |
| GLM-5.3-Flash | 91.2 (AA); 92.17 (NVIDIA); 86.36 (Vals) | 86.67 AIME25 (Red Hat); 92.45 AIME26 (RadixArk) | 80.51 (Vals) | 63.4 (vendor) | 32.8 (AA); 84.3 Terminal-Bench 2.1 (vendor) | no text row; WebDev 1621-1623 |
| Qwen3.8-Flash-Next | 92.3 (AA); 91.7 (vendor) | n/p | 91.9 (vendor) | 58.7 (vendor) | 25.3 (AA); 86.1 Terminal-Bench 2.1 (AA) | no text row; WebDev 1625 |
| MiniMax-M3.1-Flash | n/p | n/p | n/p | 73.7 (vendor) | 38.1 (vendor) | #47 on the 2026-11-22 dataset |
| Ling-3.2-air | n/p | n/p | n/p | 42.48 (vendor) | 27 (vendor) | not measured |
| GPT-OSS-120B | 78.2 (AA) | 93.4 AIME25 (AA, 2025 harness) | 87.8 (AA, 2025 harness) | n/p | 26.2 Terminal-Bench 2.1 (AA) | 2025 model, not on the current board |
| ERNIE 5.5 Flash Preview | n/p | n/p | n/p | 71.2 (vendor) | 46.5 (vendor) | no AA row |

Reading notes:

- GPQA-Diamond separates the field by about 3 points across the five values that exist (DeepSeek 92.77, Kimi 94.2, GLM-5.3 91.7, GLM-5.3-Flash 91.2, Qwen 92.3). It is not a discriminator at this tier. MiniMax publishes no GPQA on its card or AA page; the 92.9 in an earlier draft was unsourced and is removed.
- AIME and LiveCodeBench are not comparable across the set. DeepSeek, Kimi K3.1 Pro, Ergo, Hy4, MiniMax, Ling and Qwen publish no AIME; DeepSeek, Ergo, Hy4, MiniMax and Ling publish no LiveCodeBench. The values that exist use different years (AIME 2025, AIME 2026) and harnesses.
- DeepSWE v1.1 is the closest shared agentic row, and every row is vendor-run with a different scaffold (DeepSeek Mini-SWE-V2, GLM mini-swe-agent at 400K context, Qwen mini-SWE-agent). Cross-vendor differences of 1-3 points are not meaningful.
- ERNIE's other vendor rows are HLE 46.4, AutomationBench 61.9, AA-LCR 79.0 and Terminal-Bench-Science 21.0. The launch was 2026-11-11; preview weights were promised under Apache 2.0 but were not available on that day, so this is not a runnable candidate on 2026-12-04.
- LMArena coverage is partial and third-party. The DeepSeek 1475 text-arena row is the 2026-09-10 checkpoint, not 1017; the 1017 has no row. K3.1 Pro was not listed on the 2026-11-06 board; later aggregators place it at 1482-1488, but first-open is disputed because K3 sits at 1487-1488 on several boards. Ergo's Agent Arena and WebDev figures come from Arena.ai, Alphasignal and LLM Benchmark, not from the AI Pro League article [S36], which reports LiveBench 63.1 and League Score 55.8 instead.
- Vendor harnesses are not controlled. DeepSeek's 42.3 Terminal-Bench 4.0 uses Claude Code, GLM's 84.3 is Terminal-Bench 2.1 in Claude Code, Qwen's coding rows use mini-SWE-agent, and Kimi, Ergo, MiniMax and Ling each use their own scaffold. Vendor rows are evidence of what the vendor measured, not a controlled comparison against the baseline.

### Comparable or better than the baseline

Verdict rule from the capability step: AA composite at or above the baseline's 32, or within 1 point while winning shared benchmarks.

| Candidate | Verdict | Evidence |
|---|---|---|
| Kimi K3.1 Pro, 47 | Better | HLE +9.2, AA-LCR +3.6, SciCode +4.9, TB 4.0 +33.4, TB 4.1 +35.9, MMMU-Pro +3; loses FrontierCode 2.0 by 2.7 and DeepSWE by 1.5 |
| Amazon Ergo, 38 | Better | TB 4.1 +16.7, TB-Science +6.6, FrontierCode 2.0 +0.6, AutomationBench 69-70 against 60.5; loses HLE-Diamond 20.5 against 25.3 and DeepSWE by 2.8 |
| Tencent Hy4, 35 | Better | HLE-Diamond 32.7 against 25.3, TB 4.1 +5.6, FrontierCode 2.0 +3.0; most shared benchmarks not published |
| GLM-5.3 full, 32 | Comparable, tied | TB 4.0 +8.1, TB 4.1 +8.6, SciCode +3.1; loses HLE by 1.0, AA-LCR by 3.0, FrontierCode 2.0 by 6.6 |
| ERNIE 5.5 Flash Preview | Not verifiable | No AA row; vendor Terminal-Bench 4.0 46.5 would beat the baseline, but the vendor set is not comparable and the weights are not confirmed |
| MiniMax-M3.1-Flash, 29 | Below | Wins HLE by 4.7; loses TB 4.0 by 8.0 and TB 4.1 by 6.5, SciCode by 2.5, FrontierCode by 7.4 |
| GLM-5.3-Flash, 28 | Below | No shared AA win; loses HLE by 3.4, AA-LCR by 2.7, SciCode by 4.3, FrontierCode by 11.0 |
| Qwen3.8-Flash-Next, 28 | Below | GPQA within noise; loses HLE by 5.3, AA-LCR by 3.0, SciCode by 5.3, TB 4.0 by 8.5 |
| Hy4 Flash, 24 | Below | Loses TB 4.0 by 16.6 and TB 4.1 by 15.1, FrontierCode by 8.2, HLE-Diamond by 7.4 |
| Ling-3.2-air, 23 | Below | Loses TB 4.0 by 7.0, FrontierCode by 20.1, HLE-Diamond by 14.7 |
| GPT-OSS-120B, 4 | Below | Every shared benchmark, by 22-34 points |

The four candidates at or above the baseline do not fit this rig: Kimi K3.1 Pro is about 700 GB at 2 bits, Ergo is 626 GB in its MXFP4 release, Hy4 is about 194 GB at 2 bits, and GLM-5.3 full is 642.7 GB in BF16 and about 188 GB at 2 bits. The pair budget is 165.3 GiB. The three models below are the best available trade-offs, not strict equals.

## Rig fit and recipes

Rig facts (measured): WSL2; RTX PRO 6000 Blackwell Max-Q 96 GB (97,887 MiB) at nvidia-smi index 1; RTX PRO 5000 72 GB (73,415 MiB) held by a foreign process; no GPU peer-to-peer under WSL2; 503.2 GiB host RAM; 2.5 TB NVMe. Pair budget when the PRO 5000 is free: 165.3 GiB.

Every two-card recipe below is a layer split, which needs no P2P. Tensor parallelism measured about 0.5x one card on this host (E23-H74/H75), so it is not used.

### Qwen3.8-Flash-Next

Model facts: 180B total (AA 176B), made of a 125B language model with 6B active, a 51B n-gram per-layer-embedding table and a 4B MTP head; Qwen Community License 1.0; native context 262,144 tokens.

| Path | Weights on disk | Fit | Engine | Speed, label | Download |
|---|---|---|---|---|---|
| Strata IQ3_S, primary | 83.6 GB main + 5.2 GB MTP | One 96 GB card: 58,456 MiB used at 262,144 tokens, 27.7 GB free | Strata v0.1.44.1 (commit `296b59d2`), sm_120 build | 187.1 tok/s median decode (166.3-250.0), 180.9 in the 5-turn agent session, first token 0.20 s - **measured here** 2026-10-16 | 88.8 GB |
| vLLM 0.31.0 NVFP4 + MTP 3 | 135.3 GB checkpoint; 79.45 GiB weights resident; PLE table in pinned host RAM | One card: 92,174 MiB at 0.95, KV for 298,985 tokens | vLLM 0.31.0, `VLLM_WSL2_ENABLE_PIN_MEMORY=1` | 101.59 tok/s one smoke run; 89.3 / 86.8 / 91.1 over 1,024 / 4,096 / 4,096-token outputs in the earlier nightly - **measured here** 2026-10-16 and E30 | 135.3 GB |
| FreeToken, every expert in the GPU cache | 135.3 GB; 63.3 GiB expert banks also in host RAM | One card: 24,576 of 24,576 expert slots, KV for 363,712 tokens | FreeToken nightly `e0886ccfb`, no patch | 87.2 tok/s median bs=1, first token 1.2-2.1 s - **measured here** 2026-09-15 | 135.3 GB |

Recipe that runs here today:

```bash
git clone https://github.com/Niko1221/Strata.git tmp/strata && cd tmp/strata
./setup.sh --yes --family qwen --model IQ3_S --gpu 1 --port 8012 --context 262144 \
  --data-dir /home/lab/.cache/strata-data --no-start
nohup setsid bash -c './run-iq3_s.sh 2>&1 | tee ../../logs/e33-strata-serve.log' >/dev/null 2>&1 &
until curl -sf http://127.0.0.1:8012/health | grep -q '"loaded": true'; do sleep 10; done
```

The engine arguments setup writes into `strata-iq3_s.json`:

```text
strata --pack iq3_s --native Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
  --ple-gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf --expert-profile data/expert-profile.bin
  --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp <data>/mtp/rt --max-context 262144 --kv int8
```

- Expected single stream: 187.1 tok/s median, 166.3-250.0 range, first token 0.20 s; 180.9 tok/s in the agent session; 178.5-183.4 tok/s on 2,048-token streamed prose
- Concurrency: one request at a time by default; `"parallel": N` in the config decodes N together at 10-25% lower speed per request (Strata's own figure, not measured here). No aggregate has been measured
- Startup: 155 s to `/health` `loaded: true`; first install 71 minutes, almost all download; engine compile under 2 minutes
- Anthropic API: Strata answers `/v1/messages`; the r12 launcher `claude-qwen38.sh` runs Claude Code on it
- Risks: quality is similar, not better, and only on the superseded index (see the shortlist); Strata concurrency above 1 is untested here; the IQ3_S quality claim against the full model is Strata's, not a task-level measurement here

### GLM-5.3-Flash

Model facts: 321.3B total (AA 320B), 16.74B active without the embedding table, 288 routed experts plus 1 shared with 8 routed per token, MIT license, 1,048,576-token context.

| Path | Weights on disk | Fit | Engine | Speed, label | Download |
|---|---|---|---|---|---|
| Maya-M, one card + host RAM | 116 GB (108 GiB), 2-bit-class experts | One 96 GB card plus about 20-30 GB of host RAM; 256K context | Project Maya v1.1.7, single GPU | 81.0 tok/s decode, 3,102 tok/s prefill at 256K - **reported** @yundddd on 1x RTX PRO 6000 96 GB, issue #172; OS not stated; Maya states "Not WSL2" | 116 GB |
| Maya-L, pair | 156.3 GB (145.6 GiB), 3-bit-class | 96+72 GB: 83.8 + 59.4 GiB of weights, 98.3% of experts in VRAM, 2.3 GiB RAM tier | Project Maya, `STRATA_GLM_SPLIT=auto` | 59.4 tok/s central (49.4-74.4) - **estimate**; 54.5 tok/s on 2x RTX 5880 Ada 45 GB - **reported** | 156.3 GB |
| llama.cpp UD-Q3_K_XL, pair | 147.5 GB (137.4 GiB) | 96+72 GB: `-sm layer -ts 59/41`, 80.6 + 56.8 GiB, 2.2 GiB spare | llama.cpp master after 2026-10-07 (PR #27773) + MTP PR #29928 | 53.3 tok/s central (45.0-65.3) - **estimate**; 24.8 on one card (20.0-32.5) | 147.5 GB |
| ExLlamaV3 EXL3 3.05 bpw, pair | 125.3 GB (116.7 GiB) | 96+72 GB: 68.5 + 48.2 GiB of weights, about 23 GiB spare | ExLlamaV3 1.4.5 or later + TabbyAPI | 64.1 tok/s central (58.0-71.7) - **estimate**; 36.7 one card | 125.3 GB |
| FreeToken NVFP4, one card | 197.9 GB (184.3 GiB) | One card: 159.5 GiB of expert banks pinned in host RAM, 41% of experts cached | FreeToken main, PR #332 | 35 tok/s with the auto cache - **reported** on an RTX PRO 6000; 22.0 estimate here | 197.9 GB |

Recipe that runs here today (needs the PRO 5000 freed):

```bash
CUDA_VISIBLE_DEVICES=0,1 /home/lab/src/llama.cpp/build/bin/llama-server \
  -m /home/lab/models/glm53-flash/UD-Q3_K_XL/GLM-5.3-Flash-UD-Q3_K_XL-00001-of-00004.gguf \
  -ngl 99 -sm layer -ts 59/41 -ub 512 -c 262144 -fa on --jinja \
  --spec-type draft-mtp -np 4 \
  --host 127.0.0.1 --port 8080 --alias glm-5.3-flash
```

- Expected single stream: 53.3 tok/s central, 45.0-65.3 range, on the pair; 34.1 tok/s if the PRO 6000 is again partly held; 24.8 tok/s on the PRO 6000 alone with CPU experts. All **estimates** from the local fit report, not measured
- Concurrency: `-np 4` slots suggested; no measured pair aggregate. MTP drafting (`--spec-type draft-mtp`) is merged in PR #29928; llama.cpp measured +57% on 5x MI50 with a fully resident split (reported)
- What must be downloaded: 147.5 GB UD-Q3_K_XL; the local llama.cpp build from 2026-12-03 already includes GLM support (merged 2026-09-30)
- Trap: `-ub 2048` hits open issue #28282 (illegal memory access on sm_120); `-ub 512` is the workaround
- Faster alternative, not runnable today: Project Maya with Maya-M on one card plus host RAM measured 81.0 tok/s (**reported**) on the same card model. Maya's README and SETUP state only "Not WSL2", with no stated reason; no WSL2 run is reported, so a WSL2 check is required before it can replace the llama.cpp recipe
- KTransformers path: about 306 GB of FP8 experts in host RAM, `--kt-method FP8`, `--kt-num-gpu-experts 0`, estimated 6.7 tok/s here and needing host-RAM approval above 256 GB; not a shortlist recipe
- Risks: the pair numbers are estimates, not measurements on this host; the only path with a measured one-card decode is Maya, which does not support WSL2; quality is split; the 3-bit Maya-L and UD-Q3_K_XL checkpoints carry measured loss (Maya-L KL 0.188 and 99.2% zero-shot retention; UD-Q3_K_XL mean KLD 0.160)

### MiniMax M3.1 Flash

Model facts: 428B total, 23B active per token, MiniMax Community License, 1M context, multimodal. The official checkpoint ships pre-quantized: NVFP4 routed experts and MXFP8 dense, 252.4 GB, plus a 2.3 GB DSpark drafter.

| Path | Weights on disk | Fit | Engine | Speed, label | Download |
|---|---|---|---|---|---|
| Maya-XS, one card + host RAM | 93.0 GB, IQ1_S experts | One 96 GB card plus host RAM; measured host had 253 GB RAM; 256K context | Project Maya v1.1.64, DSpark | 78.4 tok/s decode, 1,186 tok/s prefill at 256K - **reported** @Andrey0710 on 1x RTX PRO 6000 96 GB, Windows 11, issue #1005; Maya states "Not WSL2" | 93.0 GB |
| Maya-S, one card + host RAM | 122.4 GB, IQ2_XXS experts | One card plus host RAM; 256K context | Project Maya v1.1.43, DSpark | 48.6 tok/s decode, 757 tok/s prefill - **reported** on the same host, issue #738 | 122.4 GB |
| llama.cpp UD-Q2_K_XL, pair | 143.9 GB (134.0 GiB) | 96+72 GB: fits with about 31 GiB spare; 4-bit and 3-bit tiers do not fit | llama.cpp mainline, M3.1 support merged 2026-11-15 (PR #32301) | About 85 tok/s central (75-98) - **estimate**: 7.7 GB per token, split 59/41 over 1,792 + 1,344 GB/s, efficiency 0.365-0.48 | 143.9 GB |
| llama.cpp AD-IQ2_XXS, pair | 112.2 GB (104.5 GiB) | 96+72 GB: fits with about 61 GiB spare | llama.cpp mainline | About 110 tok/s central (96-126) - **estimate**, same arithmetic with the smaller byte count | 112.2 GB |
| Official NVFP4, pair | 252.4 GB (235.1 GiB) | Does not fit 165.3 GiB; needs 4x B300 per the official recipe | vLLM day-0 | 92.5 tok/s on the hosted AA API - **reported**; 418.9 tok/s/user on GB300 AgentX is vLLM's day-0 benchmark, not an AA or MiniMax figure | 252.4 GB |
| Any tier, one 96 GB card alone | Smallest is 104.5 GiB of weights | No full-resident tier fits 82-84 GiB usable; CPU expert offload is the only one-card path and is unmeasured | llama.cpp `--n-cpu-moe` | No measurement; not recommended | 104.5 GB+ |

Recipe that runs here today (needs the PRO 5000 freed):

```bash
CUDA_VISIBLE_DEVICES=0,1 /home/lab/src/llama.cpp/build/bin/llama-server \
  -m /home/lab/models/minimax-m31/UD-Q2_K_XL/MiniMax-M3.1-Flash-UD-Q2_K_XL-00001-of-00004.gguf \
  -ngl 99 -sm layer -ts 59/41 -fa on -c 32768 -np 1 --jinja \
  --host 127.0.0.1 --port 8080 --alias minimax-m3.1-flash
```

- Expected single stream: about 85 tok/s central, 75-98 range, on the pair at 2-bit. This is an **estimate**; the closest measured number is Maya-XS at 78.4 tok/s (**reported**) on one card plus 253 GB RAM
- Concurrency: `-np 1` on the sparse-attention path, so one request at a time. The `-fa on` and `-np 1` settings come from the local fit step; the M3.1 support PR text does not state them as requirements
- What must be downloaded: 143.9 GB UD-Q2_K_XL, or 112.2 GB AD-IQ2_XXS. The local llama.cpp build from 2026-12-03 includes M3.1 support
- Faster alternative, not runnable today: Maya-XS (**reported** 78.4 tok/s on one card plus host RAM) and Maya-S (48.6 tok/s), both stated "Not WSL2". Maya-S is the quality tier: 87.6% same-token agreement, NLL +0.8%; Maya-XS is 82.6% and NLL +5.0%
- Risks: 2-bit quality is the open question. Unsloth's 2-bit headline is 91.5% top-1 across its seven-domain panel; UD-Q2_K_XL itself scores 88.5% general chat and 95.7% math on that panel. AtomicChat reports 59.8% top-1 for AD-IQ2_XXS on a different protocol. Neither is a task-level SWE-bench or agent result. The amended rule ACC-DSV-11-SERVED-ANYBIT allows a 2-bit candidate only after a measured trial, and no such trial exists for this model
- No PRO 6000-class llama.cpp measurement exists; the 78.4 tok/s is a Maya number on Windows. License is the MiniMax Community License with attribution and revenue conditions, not MIT. AA-Omniscience is 16 with a 93% hallucination rate; do not use this model for factual work without a check

### Outside the shortlist

| Model | Parameters | Why it is not a shortlisted recipe |
|---|---|---|
| Nemotron 3 Super | 120B, 12B active, NVIDIA Open Model License | Excellent fit: NVFP4 80.4 GB, one 96 GB card, vLLM TP1 reported at 90.3-94.0 tok/s single request on an RTX 6000 96 GB; the 1,780 tok/s figure is combined prefill plus decode, not isolated prefill. Quality is far below DeepSeek: AA 12.8 on a 2026-10-20 reading, HLE 17.4-20.8 against 43.3, GPQA 79.4 against 90.9. A size and speed option, not a quality substitute |
| Kimi K3.1 Pro | 2.8T, 104B active | Better quality (AA 47) but about 700 GB at 2 bits; no fit on the pair or on one card plus this host's RAM |
| Amazon Ergo | 1.1T, 55B active | Better quality (AA 38) but 626 GB MXFP4 and 2.22 TB BF16; no fit |
| Tencent Hy4 (full) | 774B, 50.2B active | Better quality (AA 35) but about 194 GB at 2 bits; no fit. Hy4 Flash (220B/12B, AA 24) fits but is below the baseline |
| GLM-5.3 (full) | 753B, 40B active | Tied at AA 32 but the BF16 release is 642.7 GB and about 188 GB at 2 bits; no fit |
| ERNIE 5.5 Flash Preview | 280B, 14B active | No AA row; vendor rows look strong (Terminal-Bench 4.0 46.5, HLE 46.4, DeepSWE 71.2) but are not comparable; preview weights were not confirmed available, so it is not runnable |
| Mistral Large 4 | 1T, 49B active | About 250 GB is the 1-bit build (UD-IQ1_S 233.0 GB, UD-IQ1_M 259.6 GB); 2-bit builds are 298-381 GB; no fit |
| MiMo-V2.6-Pro | 1.02T, 42B active | Official checkpoint about 573.5 GB (614-618 GB is a Q4_K_M community quant); no fit |
| Hy4-Flash | 220B, 12B active | Size fits (Maya-XS 44.8 GB plus a 63.4 GB n-gram table on SSD) but quality is below: Vals 50.8 against 61.3 and Terminal-Bench 15.2 against 31.8 |
| Ling-3.2-air | 124B, 5.5B active, MIT | Size fits (36.9-59.2 GB) but AA v5.0.2 23 against 32; not comparable |
| Inkling 2 Small | 594B, about 17B active, Apache 2.0 | Vendor-reported AA 31 (30.6), within 1 point but vendor-run; checkpoint size range and local engine path are unverified |
| K2-Horizon 375B-A23B | 375B, 23B active | LLM Stats 37.6 against 49.7; not comparable |
| DeepSeek V4.1 Flash via Project Maya | 763B total | Same model, not an alternative: Maya-S 340 GB, Maya-XS 277 GB, 92.6% same-token agreement; no size or speed win over llama.cpp here |

Nemotron 3 Super's engine flags, **reported** and not tested here: vLLM 0.20.0, `--tensor-parallel-size 1 --attention-backend TRITON_ATTN --mamba-ssm-cache-dtype float16`.

## Ranked shortlist

Bar: 30.51 tok/s single stream and 109.8 tok/s aggregate at 32 requests, measured here 2026-12-03.

### 1. Qwen3.8-Flash-Next + Strata IQ3_S (one card; measured here) - kept out for now 2026-12-04

- Star Colonel's decision 2026-12-04: DeepSeek first; Qwen is not pursued in this campaign and the entry stays as the reference recipe
- Download 88.8 GB, one third of the DeepSeek set; one RTX PRO 6000; 262,144-token context; 58,456 MiB VRAM
- Next command: the Strata block above; the r12 launcher `claude-qwen38.sh` serves Claude Code over `/v1/messages`
- Expected gain: 6.1x single-stream decode (187.1 against 30.51), 5.9x in the 5-turn agent session (180.9 against 30.51), first token 0.20 s
- Quality cost: tied on the superseded AA v4.3.2 (39.8-40.0 against 39.5); behind on the live v5.0.2 (28 against 32) and on agentic coding (DeepSWE 58.7 against 77.0)
- Aggregate: not measured. The 109.8 bar stands until the same saturation sweep runs on this server; Strata's `"parallel": N` is the only concurrency control and is an engine figure

### 2. GLM-5.3-Flash + llama.cpp UD-Q3_K_XL on the 96+72 GB pair (estimate)

- Download 147.5 GB, 55% of the DeepSeek set; needs the PRO 5000 freed; 262,144-token context; `-sm layer -ts 59/41`
- Next command: the llama.cpp block above; keep `-ub 512` for sm_120 issue #28282
- Expected gain: 1.75x single-stream (53.3 central, 45.0-65.3, estimate); 0.81x on the PRO 6000 alone (24.8)
- Quality: split. Ahead on AA v4.3.2 (42 against 39); behind on live v5.0.2 (28 against 32), Vals (44.58 against 51.32) and the LLM Stats coding index (30.0 against 38.4)
- If a WSL2 check clears Project Maya, Maya-M measured 81.0 tok/s (**reported**) on one card plus host RAM at 116 GB; Maya's README and SETUP say only "Not WSL2", with no stated reason

### 3. MiniMax M3.1 Flash + llama.cpp UD-Q2_K_XL on the pair (estimate; 2-bit trial required) - ruled out 2026-12-04

- Ruled out by the Star Colonel on 2026-12-04: the 93% AA-Omniscience hallucination rate makes it unfit for serving; kept here as the record of why
- Download 143.9 GB, 54% of the DeepSeek set; needs the PRO 5000 freed; 32,768-token context per slot; one request at a time
- Next command: the llama.cpp block above
- Expected gain: about 2.8x single-stream (85 central, 75-98, estimate); AD-IQ2_XXS about 3.6x (110 central, 96-126, estimate)
- Quality: AA 29 against 32; the closest agentic profile in the set (DeepSWE 73.7 against 77.0 and Terminal-Bench 4.0 38.1 against 42.3, both vendor; HLE 48.0 against 43.3, AA), but AA-Omniscience 16 with a 93% hallucination rate
- Gate: run the measured task-level quality trial before adopting. Unsloth's UD-Q2_K_XL scores 88.5% general chat and 95.7% math; AtomicChat's AD-IQ2_XXS reports 59.8% top-1 on a different protocol

### What the bar does not yet cover

- No candidate has a measured aggregate at 32 requests. The 109.8 tok/s aggregate bar is unbeaten and untested for all three
- Only the Qwen one-card recipe runs on the rig as it stands; GLM needs the PRO 5000, and MiniMax is ruled out
- The Qwen and GLM quality numbers come from published full-precision checkpoints; their quantised checkpoints have publisher claims only (Strata IQ3_S "matches the full model"; UD-Q3_K_XL mean KLD 0.160; Maya-L KL 0.188), and no task-level quality check has run on this rig for any of them
- The DeepSeek baseline is itself served at 2.25 bpw, with a publisher recovery figure of 99.8% for IQ2_XS and no task-level check here. The capability gap between a quantised candidate and the quantised baseline can differ from the published gap in either direction

## Sources

Local, read 2026-12-04:

- `tmp/workflows/deepseek-v41-alternatives/capability.md`, `fit.md`, `verify.md` - the three workflow notes this report condenses
- `references/[research] DeepSeek V4.1 Flash.md` - baseline, engine matrix, campaign numbers
- `.claude/skills/my-gpu/references/recipes/r10-qwen38-flash-next-vllm.md`, `r11-qwen38-flash-next-freetoken.md`, `r13-qwen38-flash-next-strata.md` - Qwen3.8 measurements and commands
- `.claude/skills/my-gpu/references/recipes/r15-deepseek-v4-flash-ista225.md` - DeepSeek recipe and saturation data
- `reports/research/deepseek-v41/05-saturation-2026-12-03.md`, `07-strata-2026-12-03.md`, `08-thread-sweep-2026-12-03.md`, `09-ista225-2026-12-03.md` - campaign measurements
- `reports/research/deepseek-v41/refresh-2026-12-03/00-summary.md` - engine ranking and checkpoint facts
- `reports/research/glm-53-flash/02-model-facts-quality.md`, `02-deployment-recipes.md`, `03-fit-analysis.md` - GLM-5.3-Flash facts, checkpoints and estimates
- `docs/experiments/quantized-inference-experiments.md` - E18-H54, E23-H74/H75, E30 rounds
- `docs/acc-crit.md` - ACC-DSV-11-SERVED-ANYBIT

Web, read 2026-12-04; S-numbers follow `capability.md`:

1. [S1] Artificial Analysis, DeepSeek V4.1 Flash-1017 - https://artificialanalysis.ai/models/deepseek-v4-1-flash-1017
2. [S2] Artificial Analysis, Kimi K3.1 Pro - https://artificialanalysis.ai/models/kimi-k3-1-pro
3. [S3] Artificial Analysis, Kimi K3 - https://artificialanalysis.ai/models/kimi-k3
4. [S4] Artificial Analysis, Amazon Ergo - https://artificialanalysis.ai/models/amazon-ergo
5. [S5] Artificial Analysis, Tencent Hy4 - https://artificialanalysis.ai/models/tencent-hy4
6. [S6] Artificial Analysis, Tencent Hy4 Flash - https://artificialanalysis.ai/models/tencent-hy4-flash
7. [S7] Artificial Analysis, GLM-5.3 - https://artificialanalysis.ai/models/glm-5-3
8. [S8] Artificial Analysis, GLM-5.3-Flash - https://artificialanalysis.ai/models/glm-5-3-flash
9. [S9] Artificial Analysis, Qwen3.8-Flash-Next - https://artificialanalysis.ai/models/qwen3-8-flash-next
10. [S10] Artificial Analysis, MiniMax-M3.1-Flash - https://artificialanalysis.ai/models/minimax-m3-1-flash
11. [S12] Artificial Analysis, Ling-3.2-air - https://artificialanalysis.ai/models/ling-3-2-air
12. [S13] Artificial Analysis, GPT-OSS-120B - https://artificialanalysis.ai/models/gpt-oss-120b
13. [S14] Artificial Analysis, Intelligence Index v5 announcement - https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5
14. [S15] gpuwerk, open-weight model leaderboard, snapshot 2026-11-07 - https://gpuwerk.com/blog/open-weight-model-leaderboard/
15. [S16] Hugging Face, DeepSeek-V4.1-Flash-1017 model card - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017
16. [S17] Hugging Face, Kimi-K3.1-Pro model card - https://huggingface.co/moonshotai/Kimi-K3.1-Pro
17. [S18] Hugging Face, Amazon-FMR/Ergo model card - https://huggingface.co/Amazon-FMR/Ergo
18. [S19] Hugging Face, tencent/Hy4 model card - https://huggingface.co/tencent/Hy4
19. [S20] Hugging Face, zai-org/GLM-5.3-Flash model card - https://huggingface.co/zai-org/GLM-5.3-Flash
20. [S21] Hugging Face, Qwen/Qwen3.8-Flash-Next model card - https://huggingface.co/Qwen/Qwen3.8-Flash-Next
21. [S22] Hugging Face, MiniMaxAI/MiniMax-M3.1-Flash model card - https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash
22. [S23] Hugging Face, inclusionAI/Ling-3.2-air model card - https://huggingface.co/inclusionAI/Ling-3.2-air
23. [S24] Hugging Face, nvidia/DeepSeek-V4.1-Flash-1017-NVFP4 - https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4
24. [S25] Hugging Face, nvidia/GLM-5.3-Flash-NVFP4 - https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4
25. [S27] Hugging Face, RedHatAI/GLM-5.3-Flash-NVFP4 - https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4
26. [S28] Hugging Face, RadixArk/GLM-5.3-Flash-NVFP4 - https://huggingface.co/RadixArk/GLM-5.3-Flash-NVFP4
27. [S31] R&D World, Amazon Ergo AA coverage, 2026-12 - https://www.rdworldonline.com/amazon-ergo-open-weights-grok-4-7-artificial-analysis-cost-per-task/
28. [S32] OrcaRouter, ERNIE 5.5 Flash Preview snapshot, 2026-12-02 - https://www.orcarouter.ai/ko/blog/ernie-5-5-flash-preview-code-arena-1668
29. [S33] Hugging Face, tencent/Hy4-flash model card - https://huggingface.co/tencent/Hy4-flash
30. [S34] LMArena leaderboard dataset, 2026-11-22 snapshot - https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset
31. [S35] Epoch AI Capabilities Index, 2026-11-07 CSV, as summarised in [S15]
32. [S36] AI Pro League, Amazon Ergo Arena placements, December 2026 - https://aiproleague.com/articles/amazon-ergo-1-0-enters-the-league/
33. [S37] Ling-3.2-air vendor benchmark summary - https://ai-tldr.dev/models/ling-3-2-air/
34. Hugging Face, RadixArk/Qwen3.8-Flash-Next-NVFP4 - https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4
35. Hugging Face, ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF - https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF
36. Hugging Face, ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF - https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
37. Hugging Face, AtomicChat/MiniMax-M3.1-Flash-GGUF - https://huggingface.co/AtomicChat/MiniMax-M3.1-Flash-GGUF
38. Hugging Face, peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF - https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF
39. Unsloth, MiniMax M3.1 Flash docs - https://unsloth.ai/docs/models/minimax-m3.1-flash
40. llama.cpp PR #32301, MiniMax M3.1 support (merged 2026-11-15) - https://github.com/ggml-org/llama.cpp/pull/32301
41. Project Maya repository, README, SETUP and model list - https://github.com/mw00/project-maya
42. Nemotron 3 Super NVFP4 model card - https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4
43. Nemotron 3 Super on an RTX 6000 96 GB, vLLM 0.20.0 - http://harry.sufehmi.com/archives/2026-08-06-how-to-setup-nemotron-3-super-120b-vllm-as-local-llm-on-nvidia-rtx6000-96gb-vram/
44. Nemotron 3 Super deployment guide - https://www.thundercompute.com/blog/how-to-run-nemotron-3-super-120b
45. LLM Stats compare, DeepSeek V4.1 Flash against Nemotron 3 Super - https://llm-stats.com/models/compare/deepseek-v4.1-flash-vs-nemotron-3-super-120b-a12b
46. LLM Stats open-weight leaderboard - https://llm-stats.com/leaderboards/open-llm-leaderboard
47. OrcaRouter, MiniMax M3.1 Flash against DeepSeek V4.1 Flash - https://www.orcarouter.ai/de/blog/minimax-m3-1-flash-vs-deepseek-v4-1-flash
48. OrcaRouter, Hy4-Flash against DeepSeek V4.1 Flash - https://www.orcarouter.ai/th/blog/tencent-hy4-flash-vs-deepseek-v4-1-flash
49. Run MiniMax M3.1 Flash locally, memory and quant guide - https://www.runaihome.com/blog/minimax-m3-1-flash-local-ai-hardware-guide-2026/

<!-- complete -->
