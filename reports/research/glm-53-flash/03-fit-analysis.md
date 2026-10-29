# GLM-5.3-Flash - fit analysis

Research step 03 of the GLM-5.3-Flash workflow, dated 2026-10-16. It combines the rig survey of the DeepSeek V4.1 Flash study (`reports/research/deepseek-v41/01-rig-survey.md`), the five step-02 reports in this folder, the DeepSeek V4.1 Flash fit analysis with its three checks, and the measured recipes of this workstation (`docs/recipes/`, `docs/quantized-inference-sota.md`) into placements, decode estimates, a ranking and a shortlist. No engine was installed or started and no weights were downloaded. New local work: the per-token bytes of the two Qwen3.8-Flash-Next checkpoints that recipes r10, r11 and r13 measured, read from their file headers on the local disk; the GLM arithmetic in `logs/glm-53-flash-fit/fit-estimate.log`; a read of the local vLLM 0.31.0 and Strata sources; one read of two llama.cpp pull-request pages.

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published method), **estimate** (derived here; the arithmetic is shown or is in the log). Web sources were read on 2026-10-16, by this step where marked, otherwise by the step-02 agent whose report is named. All paths are relative to `/home/lab/workspace/learning/projects/gpu-benchmark`.

## Summary

With both the RTX PRO 6000 and the RTX PRO 5000, a 3-bit-class GLM-5.3-Flash checkpoint fits in VRAM: Maya-L (145.6 GiB) with 98% of its experts on the cards, unsloth UD-Q3_K_XL (137.4 GiB), turboderp EXL3 3.05 bpw (116.7 GiB) and GSQ-RCO 3.5-bit (127.7 GiB) entirely. Decode then reads only VRAM, 6.9-13.1 GB per token, and the single-user estimates are 43-74 tok/s. No checkpoint with 4-bit experts fits the pair (4-bit EXL3, Q4_K and NVFP4 files need 152-190 GiB). The checked DeepSeek V4.1 Flash estimates on this host are 18.9-23.3 tok/s, because its experts and Engram tables sit in host RAM.

| Rank | Engine + checkpoint | Cards | Decode, single user (estimate) | PRO 6000 alone | State |
|---|---|---|---|---|---|
| 1 | Project Maya + Maya-L | PRO 6000 + PRO 5000 layer split, MTP draft | 59.4 tok/s (49.4-74.4) | 37.1 | Released engine built for this model on sm_120; prints "Not WSL2" and continues; never run under WSL2 |
| 2 | ExLlamaV3 + turboderp EXL3 3.05 bpw | same split | 64.1 (58.0-71.7) | 36.7 | Released; efficiency taken from one 2.05 bpw run elsewhere; bytes per token estimated from the bit rate |
| 3 | llama.cpp master + unsloth UD-Q3_K_XL | same split, MTP draft | 53.3 (45.0-65.3) | 24.8 | Merged code including MTP (PR #29928, 2026-10-07); sm_120 defect #28282 has a workaround |
| 4 | ik_llama.cpp + UD-Q3_K_XL | same split, MTP draft | 53.3 (45.0-65.3) | 24.8 | Merged code; text only; two open GLM defects |
| 5 | llama.cpp at the publisher's commit + GSQ-RCO 3.5-bit | same split, no MTP | 49.4 (43.5-57.1) | 26.8 | Pinned older build with a patch; best-documented 3-bit quality loss |

- Ranks 1 and 2 differ by 7% in central estimate, so feasibility orders them: Maya installs with one setup script as Strata did on this host (r13) and serves the Anthropic Messages API that Claude Code needs (r12)
- If the Star Colonel does not confirm the PRO 5000 for GLM, the best single-card estimates are Maya-L 37.1 tok/s and ExLlamaV3 36.7, both with experts in host RAM; FreeToken with the RedHatAI NVFP4 checkpoint estimates 22.0 (measured 35 elsewhere)
- No ranked placement needs the host-RAM approval except KTransformers with the official FP8 checkpoint (328.4 GB): every other checkpoint is under 256 GB. Every pair placement needs the Star Colonel's confirmation for the PRO 5000 and keeps 48-62 GiB of model state on the display card while the server runs
- While another project holds 25.7 GiB on the PRO 6000, the order changes: ExLlamaV3 57.8, Maya-L 45.6, llama.cpp 34.1 tok/s
- Strata itself (r13) cannot load GLM-5.3-Flash: the local checkout refuses the `glm5next` architecture by name. Project Maya is the Strata-derived engine for this model. The r13 measurement (Qwen3.8 at 187.1 tok/s with MTP) supplies this report's high efficiency factor, 0.532 of the published bandwidth
- Against DeepSeek V4.1 Flash: the best GLM estimate is 59.4 tok/s against 23.3 checked (2.5x); with the DeepSeek study's own tier method the GLM figure is 43.8 (1.9x). Independent benchmarks split: Artificial Analysis Index 42 against 39, Vals Index 44.58 against 51.32. GLM's fast placements serve 3-bit checkpoints with measured quality loss; DeepSeek's FreeToken placement serves official weights
- Two corrections to step 02: vLLM 0.31.0 does gate pipeline parallelism off for this checkpoint's architecture (checked in the local source), and llama.cpp master does serve the GLM MTP draft (PR #29928 merged 2026-10-07, read on GitHub)

## Inputs

### Bytes read per decoded token

Per-token bytes come from the tensor tables of each file, which step 02 read by HTTP range request (`logs/glm-53-flash-hfapi/headers/`). Routed bytes per token = 8/288 of the routed-expert bytes, because every one of the 42 MoE layers reads 8 of its 288 experts. Non-expert bytes = all tensors of the attention (KDA and DSA), dense MLP, shared expert, router, mHC and norm groups plus the output head; the embedding row, the MTP layer and the vision tower are left out. Command: `python3 -I logs/glm-53-flash-fit/fit_estimate.py logs/glm-53-flash-hfapi/headers` (output `logs/glm-53-flash-fit/fit-estimate.log`). All rows are estimates built from measured header bytes, except the EXL3 rows, which are built from the bit rate and the parameter counts of the model-facts report.

| Checkpoint | File (GiB) | Routed experts (GiB) | Routed per token (GB) | Non-expert per token (GB) | Total per token (GB) |
|---|---:|---:|---:|---:|---:|
| `peasantsmith` Maya-L (IQ3_S gate/up, IQ4_XS down, Q5_K down in 8 layers, Q6_K rest) | 145.57 | 134.23 | 4.003 | 7.128 | 11.132 |
| `unsloth` UD-Q3_K_XL (IQ3_XXS gate/up, IQ4_XS down, Q6_K edge layers, Q8_0 rest) | 137.39 | 125.17 | 3.733 | 8.966 | 12.700 |
| `unsloth` UD-IQ4_XS | 146.04 | 133.82 | 3.991 | 8.966 | 12.958 |
| `pfeifferj` GSQ-RCO 3.5-bit (Q3_K containers, Q8_0 rest, no MTP) | 127.65 | 118.07 | 3.522 | 9.611 | 13.132 |
| `bartowski` Q3_K_M | 144.36 | 130.99 | 3.907 | 9.461 | 13.368 |
| `ggml-org` Q4_K (+ 4.61 GiB MTP sidecar) | 168.91 | 159.47 | 4.756 | 9.461 | 14.217 |
| `RedHatAI` NVFP4 (attention, shared expert, dense MLP BF16) | 184.24 | 159.47 | 4.756 | 16.580 | 21.336 |
| same, with FreeToken's FP8 attention and MLP options | 184.24 | 159.47 | 4.756 | 9.010 | 13.766 |
| `turboderp` EXL3 3.05 bpw (every linear at 3.05, head 6 bpw) | 116.7 | 108.1 | 3.224 | 3.664 | 6.887 |
| `turboderp` EXL3 4.05 bpw | 153.8 | 143.5 | 4.281 | 4.599 | 8.880 |
| Official FP8 (model-facts report, L5) | 305.78 | 283.57 | 8.458 | 13.957 | 22.415 |
| Maya-M, 2-bit class, excluded; used only to derive an efficiency | 108.03 | 97.56 | 2.910 | 7.128 | 10.038 |
| turboderp EXL3 2.05 bpw, 2-bit class, excluded; same use | - | - | 2.167 | 2.728 | 4.895 |

- Every GGUF quantises the 34 KDA layers (Q8_0 in the unsloth, bartowski, ggml-org and pfeifferj files, Q6_K in Maya-L); RedHatAI NVFP4 keeps their 9.37 GB in BF16. This answers the model-facts open question: a 4-bit GGUF token reads 13.0-14.2 GB, the RedHatAI NVFP4 token 21.3 GB
- In the GGUFs, 64-73% of the bytes per token are non-expert weights. Expert size moves the total less than the attention format does
- EXL3 check: the same arithmetic predicts 124.2-124.9 GB for the 3.05 bpw branch against 125.3 GB listed (within 1%)

### Efficiency factors measured on this workstation

Efficiency e = measured tokens per second × bytes per token / 1,792 GB/s (the PRO 6000's published bandwidth). Each figure covers the whole token, so it already contains attention arithmetic, kernel launches and synchronisation of the reference run. The Qwen3.8 bytes per token were read from the local file headers: `python3 -I logs/glm-53-flash-fit/qwen38_local_bytes.py /home/lab/.cache/strata-data/models/IQ3_S <RadixArk NVFP4 snapshot> <config.json>` (output `logs/glm-53-flash-fit/qwen38-local-bytes.log`): IQ3_S 0.982 GB routed (10 of 512 experts × 48 layers) + 4.111 GB non-expert; NVFP4 1.327 + 8.545 GB.

| Run | Engine | Model, card | Bytes per token | Measured tok/s | Effective GB/s | e |
|---|---|---|---:|---:|---:|---:|
| E24-H81 | llama.cpp | gpt-oss-120b MXFP4, PRO 6000 | 2.7 GB (estimate in the E24 log) | 242.19 | 654 | 0.365 |
| E22-H73 | llama.cpp | Qwen2.5-72B Q4_K_M dense, PRO 6000 | about 41 GB (E22 log) | 28.5 | 1,169 | 0.652 |
| E23-H77 | llama.cpp layer split | Mistral-Large Q6_K dense, 73 layers on PRO 6000 + 15 on PRO 4000 | 83.5 + 17.1 GB | 11.205 (mean of 11.24, 11.17) | - | 0.808 (72.1 ms at published bandwidth against 89.2 ms measured) |
| r13 / E33 | Strata, MTP 4-token draft | Qwen3.8-Flash-Next IQ3_S, PRO 6000 | 5.093 GB (local header) | 187.1 | 953 | 0.532 apparent |
| r11 / E30-H111 | FreeToken, every expert in the GPU cache | Qwen3.8 NVFP4, PRO 6000 | 9.872 GB (local header) | 87.2 | 861 | 0.480 |
| r10 / E30-H107 | vLLM, no MTP | same | 9.872 GB | 66.5 | 656 | 0.366 |
| r10 / E30-H108 | vLLM, MTP 3 | same | 9.872 GB | 89.3 | 882 | 0.492 apparent |

Sources: `docs/experiments/quantized-inference-experiments.md` (summary table lines 105, 109, 113; E23-H77 at lines 1379-1395; E24-H81 at lines 1442-1460), `docs/recipes/r10-qwen38-flash-next-vllm.md`, `r11-qwen38-flash-next-freetoken.md`, `r13-qwen38-flash-next-strata.md`, `docs/quantized-inference-sota.md` line 109.

How the factors are applied:

- **Low set** - e = 0.365 for every GPU engine, with no speculative-decoding gain counted. Two unrelated runs agree on it: gpt-oss-120b in llama.cpp and Qwen3.8 in vLLM without MTP (0.365-0.366). Exceptions: ExLlamaV3 0.256 (its own GLM run, below) and SGLang-based KTransformers 0.256 (0.70 × vLLM; the SOTA document measured SGLang at 0.70x vLLM bs=1 on this host)
- **High set** - e = 0.532 for engines that serve GLM's MTP draft (Maya on two GPUs, llama.cpp after PR #29928, ik_llama.cpp after PR #2548); 0.492 for vLLM with MTP; 0.480 for engines without speculative decoding on GLM (FreeToken, Maya on one GPU, the GSQ-RCO build, fastllm). Qwen3.8 is the closest measured model: 3 linear-attention layers per full-attention layer, hyper-connection tensors, 512 small experts and one MTP head
- The dense factors 0.652-0.808 are not applied directly. A byte-weighted mix for UD-Q3_K_XL (8.966 GB at the dense 0.808, 3.733 GB at 0.30, the gpt-oss expert efficiency back-solved from E24-H81) gives 0.54, inside the band (estimate)
- No separate non-bandwidth time is added. The DeepSeek study added 12 ms (low) and 3 ms (high) on top of 654 and 1,150 GB/s; that method is repeated in the comparison section so that the two models can be compared on equal terms

Cross-checks from GLM runs on other hardware (`fit-estimate.log`):

| Run | Measured | Bytes per token | e | Reading |
|---|---|---:|---:|---|
| Maya-M (2-bit), 1x RTX PRO 6000 Workstation Edition at 500 W, no drafting | 81.0 tok/s (@yundddd, Maya issue #172) | 10.038 GB | 0.454 | inside the no-spec band 0.365-0.480 |
| Maya-L, 2x RTX 5880 Ada (960 GB/s each, third-party specification), MTP active, part of the experts in RAM | 54.5 tok/s (@vjsyong, Maya README) | 11.132 GB | 0.632 apparent | above the 0.532 high factor; the Maya estimate below may be low |
| ExLlamaV3 1.5.0, EXL3 2.05 bpw (2-bit), 1x RTX PRO 6000 (edition not stated) | 93.65 tok/s (turboderp, release notes) | 4.895 GB | 0.256 | used as ExLlamaV3's low factor |
| llama.cpp after PR #29928, UD-IQ3_XXS fully in VRAM on 5x MI50 32 GB | 11.7 → 18.41 tok/s with `--spec-type draft-mtp` n-max 2, mean accepted length 2.31 (amaze28) | - | - | MTP gain +57% on a fully resident layer split; not counted in the high set |
| llama.cpp master, 3.20-bpw 2-bit-class GLM file fully in VRAM on 6x RTX 3090 at 200 W, no MTP | 37.25 tok/s at empty context, 30.8 at 8,192 (36.1 with the sparse-attention commit) | not read | - | the only fully resident llama.cpp GLM figure found |

Sources: Maya issue #172 and README, `turboderp-org/exllamav3` releases (hybrid and deployment reports); llama.cpp PR #29928 comments (read by this step, `logs/glm-53-flash-fit/pr-29928.html`).

### Other parameters

| Parameter | Value | Source |
|---|---|---|
| Usable VRAM for weights, llama.cpp family, fastllm, ExLlamaV3 | PRO 6000 82.0 GiB (95.59 × 0.90 − 3 GiB compute buffers − 1 GiB KV), 56.3 while another project holds 25.72 GiB; PRO 5000 57.6 (71.69 × 0.90 − 2.9 display reserve and in-use − 4); PRO 4000 17.5 if freed | rig survey; 90% rule of E24-H83 and r6; reserves as in the DeepSeek fit |
| Same, Maya | PRO 6000 83.8 (58.1 held); PRO 5000 59.4; PRO 4000 19.3. Reserve 2.2 GiB per card: KV window and state, scratch, Maya's 700 MiB default | Maya-M log of issue #172 (hybrid report) |
| Layer-split hand-off | 32 KiB per token per card boundary (4 mHC streams × 4,096 × 2 B); 0.15 ms per token charged (2 × the 74 µs floor) | model-facts report; E23-H74 |
| CPU expert rate, llama.cpp family | 50 / 86 GB/s | E24-H83 on this host; midagedev's ik_llama.cpp run elsewhere (DeepSeek check of rank 4) |
| CPU expert rate, KTransformers FP8 kernel | 50 / 112 GB/s | DeepSeek fit tiers (112 = 0.75 × 149.6 GB/s measured host read) |
| Miss path for FreeToken and Maya's RAM tier | 82.8 / 122.4 GB/s | DeepSeek check of rank 3 |
| Zero-copy reads of pinned host memory | PRO 6000 43.1-50.1 GB/s; PRO 5000 11-22 GB/s | measured on this host by the DeepSeek check of rank 2 |
| TP2 all-reduce | 6.7 / 5.9 ms per token (90 calls) | E23-H74, E23-H75 via the DeepSeek check of rank 2 |
| Expert hit share | low = cached fraction; high = cached fraction + 0.30-0.35, capped at 0.95 (1.0 when 97% or more is cached) | Maya-M reached 98% hits with 87% cached (#172); DeepSeek check of rank 3 practice |
| Central figure | 2,000 / (T_low + T_high) in ms | DeepSeek fit convention |

### Corrections to step-02 statements

| Step-02 statement | Finding | Source |
|---|---|---|
| Deployment report: local vLLM 0.31.0 declares `SupportsPP` for glm5next, so r7's uneven PP-2 pattern would apply | Only `Glm5NextForCausalLM` (line 935) declares it. The checkpoint's architecture `Glm5NextForConditionalGeneration` (line 1030) does not; line 1119 states that "pipeline parallelism is gated off", and `config/model.py` lines 1515-1519 raise "Pipeline parallelism is not supported for this model". The datacenter report is right | `grep -n -E "class Glm5Next\|SupportsPP\|PP is gated" tmp/qwen38/.venv/lib/python3.12/site-packages/vllm/models/glm5next/common/model.py`; `sed -n 1030,1036p` and `sed -n 1116,1124p` on that file |
| Checkpoints and deployment reports: llama.cpp MTP is PR #27917 (open); MTP is merged in ik_llama.cpp only | PR #29928 "feat: add GLM5Next MTP, optimize" (pwilkin) was merged into master on 2026-10-07 and adds `--spec-type draft-mtp`; #27917 is still open. The hybrid report is right | https://github.com/ggml-org/llama.cpp/pull/29928 and https://github.com/ggml-org/llama.cpp/pull/27917, read by this step with `curl -sL` (the GitHub API was rate-limited) |
| Model-facts open question: do 4-bit checkpoints quantise the BF16 KDA projections | GGUFs do; RedHatAI NVFP4 does not (table above) | header dumps |
| Deployment report: Maya-L on the pair 64-89 tok/s | 49.4-74.4 here: this report uses this workstation's factors (0.365-0.532) instead of 0.443-0.621 from runs elsewhere, and the header byte count 11.13 GB instead of 10.93 GB | this report |

Strata, re-checked by this step: `git -C tmp/strata log -1` → `296b59d2` (2026-10-14); `grep -n glm5next tmp/strata/tests/core/gguf_geometry_test.cpp` → lines 251-253 test that a `glm5next` file is refused with "architecture is 'glm5next', this engine requires 'qwen4exp'"; `grep -rli glm tmp/strata/src tmp/strata/include | wc -l` → 0.

## Engine and checkpoint combinations

| ID | Engine | Checkpoint | Cards | State on sm_120 under WSL2 | Source |
|---|---|---|---|---|---|
| A | Project Maya v1.1.x (`mw00/project-maya`, MIT, created 2026-10-06) | Maya-L, 145.57 GiB | PRO 6000 + PRO 5000 layer split (`STRATA_GLM_SPLIT=auto`); MTP draft pipelined across the two cards | Close: built for arch 120 and measured on an RTX PRO 6000 (Linux in Docker); setup prints that WSL2 is not supported and continues on the CUDA path; its reason ("WSL2's driver pins only about 1 GB") is contradicted on this host (46.84 GiB pinned by Strata); no WSL2 report | hybrid [15]-[22]; deployment W30-W34 |
| D | ExLlamaV3 1.4.5 or later (1.5.x, 1.6.2), served by TabbyAPI | turboderp EXL3 3.05 bpw, 116.7 GiB | pair, autosplit by layer | Close: GLM support released; 2.05 bpw measured on an RTX PRO 6000; split defect #333 (false P2P report) fixed in `dev`, off with `EXLLAMA_NO_P2P_COPY=1`; no WSL2 report; on this host exllamav3 0.0.43 lacked a flash-attn wheel (E18-H54) | hybrid [52]-[56]; deployment W35-W36; experiments log line 1031 |
| B | llama.cpp master after 2026-10-07 (PR #27773 + PR #29928) | UD-Q3_K_XL, 137.39 GiB (shards updated 2026-10-05) | pair, `-sm layer -ts 59/41` | Close: merged; open sm_120 defect #28282 (illegal memory access at `-ub 2048`, `-ub 512` works); the local clone `4fc4ec5` predates support and must be rebuilt (r9) | hybrid [43]-[47]; deployment W16-W21 |
| C | ik_llama.cpp main (PR #2376, MTP PR #2548) | UD-Q3_K_XL | pair | Close: merged; text only; #2684 (VRAM grows per request) and #2648 (possible MLA numerics problem) open; #1909 (WSL2 abort on driver 610.x) not reported for 616.92; local clone predates support | hybrid [48]-[50]; DeepSeek check of rank 4 [W10] |
| Bg | llama.cpp at `de25343` with the publisher's `native-f32-mmf.patch` | GSQ-RCO 3.5-bit, 127.65 GiB | pair | Close with effort: a pinned build from before PR #29928, so no MTP; the publisher's command uses `-fa off` | deployment W14 |
| Bq | llama.cpp master | bartowski Q3_K_M, 144.36 GiB (MTP Q4_0 inside) | pair, 3.6% of experts on the CPU | Close; release b11279 named on the card (claimed) | checkpoints [30] |
| Bi | llama.cpp master | UD-IQ4_XS, 146.04 GiB | pair, 4.8% of experts on the CPU | Close | checkpoints [28] |
| B4 | llama.cpp master | ggml-org Q4_K, 168.91 GiB + MTP Q4_0 sidecar 4.61 GiB | pair, 21% of experts on the CPU | Close | checkpoints [31] |
| H | fastllm (`ztxz16/fastllm`, mainline) | UD-Q3_K_XL (GGUF `glm5next`) | pair, `--device cudapp=2` layer pipeline | Far: no GLM decode measurement published anywhere; WSL2 not stated | hybrid [57]-[59] |
| E | FreeToken `main` (PR #332, 2026-09-01) | RedHatAI NVFP4, 184.24 GiB | PRO 6000 alone (one GPU per process) | Close: 35 tok/s measured on an RTX PRO 6000 (OS not stated); FreeToken ran Qwen3.8 on this card under WSL2 (r11); needs 159.5 GiB pinned, 63.3 GiB proven here | hybrid [36]-[41]; deployment W42-W44 |
| G | vLLM 0.31.0 or main, `--cpu-offload-gb` with `--offload-backend uva` | RedHatAI NVFP4 | TP2 on the pair, or TP1 on the PRO 6000 | Far: TP2 ran at about 0.5x one card here (E24-H85); pipeline parallelism gated off; FlashInfer 0.7.0 accepts no MTP draft token on sm_120 (#59724) | datacenter [5]-[26] |
| F | KTransformers 0.7.2 + SGLang-KT | official FP8, 305.78 GiB | PRO 6000 alone, every routed expert on the CPU | Far: wheels for Python 3.11/3.12 only (host Python 3.14.8); kt-kernel README lists SM 80-90, the tutorial SM120; a 2x RTX PRO 6000 Max-Q host with 256 GB failed with OOM (#2183); needs the host-RAM approval | hybrid [24]-[35] |

Excluded:

| Engine or checkpoint | Reason | Source |
|---|---|---|
| Upstream Strata (r13 engine) | No GLM code; refuses `glm5next` by name since 2026-10-13; owner: GLM "not planned"; draft PRs #1420 and #1476 reject WSL | local commands above; hybrid [4][7][8] |
| LightTransport Strata fork `glm53f`, PolyStrata | Only 2-bit-class (Q23, GSQ-RCO 3.0-bit) or expert-pruned weights | hybrid [61][62]; checkpoints [36][37] |
| SGLang community images (ormandj, 0xSero, HelixML), vLLM forks (local-inference-lab, samuelcardillo, 1austinanderson) | TP2 or TP4 on two to four 96 GB cards (192-384 GB of VRAM); one requires P2P; this container's Docker socket proxy breaks `docker run` (DeepSeek check of rank 2) | datacenter [59]-[64]; deployment W37-W41 |
| SGLang upstream | No native sm_120 path for the NoPE sparse attention (#38430 open) | datacenter [43]-[50] |
| TensorRT-LLM | sm_120 not documented; v1.4.0rc0 lists MLA crashes on SM120; the import deadlocks in `MPI_Init` under Docker/WSL2 on this host | datacenter [54]-[56]; SOTA FAQ |
| LvLLM | Tensor parallel only (about 0.5x one card here); RAM need not stated | hybrid [60] |
| Expert-pruned checkpoints (autotrust E192/E224, REAP, MEP50) | Different weights; `autotrust` E192 would fit SGLang PP2, which has no sm_120 path | checkpoints; datacenter |
| 2-bit-class checkpoints | Excluded by the Star Colonel: Maya-S, Maya-S24, Maya-M, unsloth UD-Q2_K_XL and below, EXL3 2.05-2.60 bpw, GSQ-RCO 3.0-bit, LightTransport Q23, ggml-org Q2_K | checkpoints, 2-bit list |
| DGX Spark, Apple MLX and AMD gfx950 formats | Other hardware | checkpoints |

## Placements

Main configuration: the PRO 6000 and the PRO 5000, both free of other projects' memory. Values in brackets apply while another project holds 25.72 GiB on the PRO 6000 (survey, 18:53). Sizes in GiB unless stated. The storage rule of `docs/quantized-inference-sota.md` (Setup) keeps a model under 256 GB in host RAM (tmpfs when the engine memory-maps files) and makes an SSD copy only when the engine must read the files from disk; weights are archived on the NAS share and never read from it during inference.

| ID | PRO 6000 | PRO 5000 | Host RAM | Disk | All in VRAM | Host-RAM approval | Context capacity | Startup (estimate) |
|---|---|---|---|---|---|---|---|---|
| A Maya-L | 83.8 weights (6.6 non-expert and MTP, about 77.2 experts) + 2.2 reserve = 86.0 (90%) | 59.4 weights + 2.2 + 2.9 display = 64.5 (90%) | RAM tier 2.3 of experts [28.0], pinned; KV streaming keeps the DSA latent in pinned RAM, 2.8 at 262,144 tokens, 11.0 at 1,048,576; checkpoint copy 156.3 GB. Maya's default RAM tier pins all free RAM except about 6 GB, so `STRATA_GLM_RAM_GB` must cap it | 156.3 GB (Maya reads its SSD tier from the file) | 98.3% of experts [79.1%]; 100% with Maya's own sizing (no 90% rule) | Not required (156.3 GB) | 262,144 measured on one card with KV streaming (#172); setup documents 8,192-131,072; 1,048,576 not reported | 145.6 GiB at 1.52 GiB/s (Strata's read rate here, r13) = 96 s + about 25 s; first install: compile plus 156.3 GB download (1.9 h at the 23 MB/s Strata's downloader reached here) |
| D EXL3 3.05 | 68.5 weights + cache and buffers | 48.2 weights + cache, buffers, display | Checkpoint copy 125.3 GB | 125.3 GB | Yes, about 23 spare [97.4% of experts; 2.8 to the CPU with `cpu_moe_offload_layers`] | Not required | 256K costs about 4-6 at one-card 2.05 bpw (maintainer figures, v1.4.8, FP16 or K6/V6 cache); the spare holds 1,048,576 with a quantized cache (estimate) | 30-38 s to read 125.3 GB at 3.3-4.2 GB/s; venv and wheel build unmeasured |
| B / C UD-Q3_K_XL | 80.6 weights + 4 = 84.6 (88.5%) | 56.8 + 4 + 2.9 = 63.7 (88.9%) | Checkpoint 147.5 GB, memory-mapped from tmpfs; no CPU experts [23.5 of experts on the CPU, read from the mapping] | 147.5 GB | Yes, 2.2 spare [81.3% of experts] | Not required | KV f16 about 11.3-12 KB per token: 262,144 = 2.8-2.9, inside the 2 KV + 2.2 spare; 1,048,576 needs 11-12 (f16) or about half with q8_0, which moves 4-10 of experts to the CPU | Build of master for sm_120 (r9, minutes); 35-45 s to read 147.5 GB cold from disk, less from tmpfs |
| Bg GSQ-RCO | 75.0 + 4 | 52.7 + 4 + 2.9 | Checkpoint 137.1 GB | 137.1 GB | Yes, 12 spare [no: 13.7 of experts to the CPU] | Not required | Publisher's command: `-c 16384 -np 4 --kv-unified`; the spare holds more | As B, with a build at the pinned commit |
| Bq / Bi | 82.0 + 4 | 57.6 + 4 + 2.9 | 4.7 / 6.4 of experts on the CPU, from the mapping | 155.0 / 156.8 GB | 96.4% / 95.2% of experts | Not required | As B | As B |
| B4 Q4_K | 82.0 + 4 | 57.6 + 4 + 2.9 | 33.9 of experts on the CPU (1.010 GB per token) | 181.4 GB + 4.9 GB sidecar | 78.8% of experts | Not required | As B | As B |
| E FreeToken | 16.62 resident non-expert + about 2.4 KV and state + 65.5 expert slots (41.0% of 159.47) = 0.9 × 93.86 free | idle | 159.5 pinned expert banks + process; within FreeToken's WSL2 budget of 40% of RAM (201.28), above the 63.3 proven | 197.9 GB | No | Not required (197.9 GB) | KV in FP8 about 6-7.6 KB per token: 262,144 = 1.5-1.9; each GiB of KV costs a GiB of slots | 159.5 GiB of banks at 1.19-2.0 GiB/s (r11 rate) = 80-134 s + about 45 s + registration of 159.5 GiB pinned (unmeasured) |
| G vLLM TP2 | rank of 61.6: 9.0 non-expert + about 10 KV and graphs + 42.6 experts | same rank size | 74.2 pinned (experts read through UVA) | 197.9 GB | No (53.5% of experts) | Not required | `fp8_ds_mla` 7,579 B per token: 262,144 = 1.85 | First boot about 6 min of kernel compilation for an NVFP4 MoE (SOTA FAQ) + 47-60 s to read 197.9 GB |
| F KTransformers | non-expert 15.5 + KV + graphs inside `--mem-fraction-static 0.65` | idle | about 306 of FP8 experts; tutorial: "reserve at least 350 GB" | 328.4 GB | No | **Required**: 328.4 GB checkpoint above 256 GB | 501,025 validated in the tutorial (claimed) | 78-100 s to read 328 GB from disk + engine start (unmeasured) |

Placements on the PRO 6000 alone (the comparison):

| ID | PRO 6000 | Host RAM | Decode, central (range) | Host-RAM approval |
|---|---|---|---|---|
| A6 Maya-L | 83.8: 11.35 non-expert and MTP + 72.5 experts (54.0%); no MTP draft on one GPU | 61.7 RAM tier, pinned (above the 46.84 proven) [87.5] | 37.1 (27.4-57.4) [29.7] | Not required |
| D6 EXL3 3.05 | 67.9% of experts | 34.7 of experts on the CPU (ExLlamaV3 1.5.0 added a zero-copy pinned arena for CPU offload, stated as Linux only) | 36.7 (29.9-47.7) | Not required |
| Bg6 GSQ-RCO | 61.4% of experts | 45.6 on the CPU, mapped | 26.8 (22.1-33.9) | Not required |
| B6 UD-Q3_K_XL | 69.8 of 125.17 experts (55.8%) | 55.4 on the CPU, mapped | 24.8 (20.0-32.5) | Not required |
| E FreeToken | as above | as above | 22.0 (16.1-35.0) | Not required |
| B4-6 Q4_K | 42.6% of experts | 91.5 on the CPU | 17.3 (13.9-22.8) | Not required |
| G6 vLLM TP1 | 36.4% of experts | 101.4 pinned | 11.2 (10.2-12.3) | Not required |
| F KTransformers | as above | as above | 6.7 (5.0-10.3) | Required |

## Decode estimates

Each time adds the bytes of each tier divided by that tier's rate. VRAM rate = published bandwidth × e. For a layer split, bytes divide between the cards in the ratio of the weights they hold. All values are estimates; the term-by-term output is in `logs/glm-53-flash-fit/fit-estimate.log`.

| ID | Low set arithmetic (ms) | Low | High set arithmetic (ms) | High | Central |
|---|---|---:|---|---:|---:|
| A Maya-L pair | GPU 7.128 + 0.983 × 4.003 = 11.063 GB split 0.585 / 0.415: 6.474/1,792 + 4.589/1,344 = 7.027 at full bandwidth; ÷ 0.365 = 19.25 + hop 0.15 + RAM-tier misses 0.068 GB / 82.8 = 0.82 → 20.24 | 49.4 | 11.131 GB → 7.070; ÷ 0.532 = 13.29 + 0.15 → 13.45 | 74.4 | 59.4 |
| A' 25.72 GiB held | hit 0.791, RAM tier 28.0 GiB, split 0.494 / 0.506: 10.295 GB → 6.713 ÷ 0.365 = 18.39 + 0.15 + misses 0.836 GB / 82.8 = 10.10 → 28.65 | 34.9 | hit 0.95: 10.931 GB → 7.128 ÷ 0.532 = 13.40 + 0.15 + 0.200/122.4 = 1.64 → 15.19 | 65.8 | 45.6 |
| D EXL3 3.05 pair | 6.887 GB split 0.587 / 0.413: 4.045/1,792 + 2.842/1,344 = 4.372; ÷ 0.256 = 17.08 + 0.15 → 17.24 | 58.0 | 2.05 bpw time per token (10.68) held constant, i.e. compute-bound, × (0.587 + 0.413 × 188/110 SMs) = 13.80 + 0.15 → 13.95 | 71.7 | 64.1 |
| D' 25.72 GiB held | 2.6% of experts on the CPU: 0.082 GB / 50 adds 1.64 → 19.14 | 52.2 | → 15.44 | 64.8 | 57.8 |
| B UD-Q3_K_XL pair | 12.700 GB split 0.587 / 0.413: 7.460/1,792 + 5.240/1,344 = 8.062; ÷ 0.365 = 22.09 + 0.15 → 22.24 | 45.0 | ÷ 0.532 = 15.15 + 0.15 → 15.31 | 65.3 | 53.3 |
| B' 25.72 GiB held | CPU experts 0.700 GB: 7.83 ÷ 0.365 = 21.45 + 0.15 + 0.700/50 = 14.00 → 35.59 | 28.1 | 14.72 + 0.15 + 0.700/86 = 8.14 → 23.00 | 43.5 | 34.1 |
| C ik_llama.cpp | as B | 45.0 | as B | 65.3 | 53.3 |
| Bg GSQ-RCO pair | 13.132 GB → 8.336; ÷ 0.365 + 0.15 → 22.99 | 43.5 | ÷ 0.480 (no MTP in this build) + 0.15 → 17.50 | 57.1 | 49.4 |
| H fastllm | as B (factors borrowed from llama.cpp; no fastllm measurement) | 45.0 | ÷ 0.480 → 16.93 | 59.1 | 51.1 |
| Bq bartowski Q3_K_M | GPU 8.40 ÷ 0.365 + 0.15 + CPU 0.140/50 = 2.80 → 25.97 | 38.5 | 15.79 + 0.15 + 1.63 → 17.57 | 56.9 | 45.9 |
| Bi UD-IQ4_XS | GPU 8.10 ÷ 0.365 + 0.15 + CPU 0.190/50 = 3.80 → 26.17 | 38.2 | → 17.61 | 56.8 | 45.7 |
| B4 Q4_K pair | GPU 8.38 ÷ 0.365 = 22.96 + 0.15 + CPU 1.010/50 = 20.20 → 43.32 | 23.1 | 15.75 + 0.15 + 1.010/86 = 11.74 → 27.66 | 36.2 | 28.2 |
| E FreeToken | (16.580 + 0.410 × 4.756)/654 = 28.33 + misses 0.590 × 4.756/82.8 = 33.89 → 62.21 | 16.1 | 16.580/860 = 19.28 + max(hits 0.76 × 4.756/860 = 4.20, misses 0.24 × 4.756/122.4 = 9.33) → 28.57 | 35.0 | 22.0 |
| E' 25.72 GiB held | slots 26.5% → 69.49 | 14.4 | hit 0.615 → 34.21 | 29.2 | 19.3 |
| Ef FreeToken, FP8 attention and MLP | 9.010 GB non-expert, slots 45.5% → 48.41 | 20.7 | → 18.06 | 55.4 | 30.1 |
| G vLLM TP2 | per rank 9.56 GB / (1,344 × 0.366) = 19.4 + UVA 1.107 GB / 11 = 100.6 + all-reduce 6.7 → 126.7 | 7.9 | 9.56 / (1,344 × 0.492) = 14.5 + 1.107/22 = 50.3 + 5.9 → 70.7 | 14.1 | 10.1 |
| F KTransformers | 13.957 / (1,792 × 0.256) = 30.4 + 8.458/50 = 169.2 → 199.5 | 5.0 | 13.957 / (1,792 × 0.366) = 21.3 + 8.458/112 = 75.5 → 96.8 | 10.3 | 6.7 |

- Layer split alone costs little: 0.15 ms of hand-off against 13-22 ms per token, as E23-H77 showed for a dense model at 0.808 of the published bandwidth
- The pair raises the central estimate over the PRO 6000 alone by 60% for Maya-L (59.4 against 37.1), 75% for ExLlamaV3 (64.1 against 36.7), 115% for llama.cpp UD-Q3_K_XL (53.3 against 24.8); the DeepSeek study found 30-45% for its layer-split layouts
- On one card GLM-5.3-Flash is bound by host RAM: 32-46% of the 3-bit experts (35-62 GiB) do not fit beside the 9-12 GiB of non-expert weights
- MTP is counted only through the 0.532 factor. llama.cpp's measured +57% on a fully resident split (5x MI50) would put the high value of B near 93 tok/s if it held here; that gain is not in the table

### Comparison with measured numbers

| ID | Measured | Hardware and conditions | Measured by | Estimate here | Reading |
|---|---|---|---|---|---|
| A | 54.5 tok/s, Maya-L, MTP, about 40% of experts in RAM | 2x RTX 5880 Ada 45 GB, Xeon Gold 5420+, 393 GB | @vjsyong | 49.4-74.4 | That pair's summed read time per token is 11.6 ms against 7.07 ms here; at its apparent efficiency (0.632) this pair would give 88 tok/s. The high value may be low |
| A6 | 81.0 tok/s, Maya-M (2-bit, excluded), no drafting, 98% expert hits | 1x RTX PRO 6000 WS at 500 W, 61 GB RAM | @yundddd | 27.4-57.4 for Maya-L | Its efficiency (0.454) sits in the band used here; Maya-L on one card keeps only 54% of experts in VRAM |
| D | 93.65 tok/s, 2.05 bpw (excluded) | 1x RTX PRO 6000 | turboderp | 58.0-71.7 for 3.05 bpw on the pair | 3.05 bpw does not fit one card |
| E | 35 tok/s with the auto-sized cache; 23 with a 32 GB cache | 1x RTX PRO 6000 96 GB, host and OS not stated | FreeToken PR #332 authors | 16.1-35.0 | The measurement sits at the top of the range, as FreeToken's did in the DeepSeek study |
| F | 15.5 tok/s stock; 25.2-29.9 with the reporter's changes | RTX PRO 6000 WS + 2x EPYC 9754, STREAM 685 GB/s | facedsid (HF discussion #40) | 5.0-10.3 | Back-solved, that CPU path reached 28-36% of its STREAM rate; at the same fraction this host gives 4.3-5.6 tok/s, so the low end is the likelier |
| G | about 65 tok/s, TP2 NVFP4, nothing offloaded | RTX PRO 6000 Max-Q + RTX PRO 6000 WS, native Linux | teslaxwayne (vLLM #53963) | 7.9-14.1 with 46% of experts read over PCIe | Not comparable: 192 GB of VRAM there |

### Sensitivities

| Condition | Effect on A (Maya-L pair) | Source |
|---|---|---|
| Another project's render shares the PRO 5000 (device reads fell to 0.55x in the DeepSeek check of rank 2) | 59.4 → 43.5 (36.7-53.4) | `fit-estimate.log` |
| Thermal slowdown of the Max-Q, 0.82x on its half (88.1 → 72.1 tok/s at 91 °C, DEF-ENV-12) | 59.4 → 54.5 | r11; `docs/defects.md` |
| Another project holds 25.72 GiB on the PRO 6000 | 59.4 → 45.6; D 64.1 → 57.8; B 53.3 → 34.1; E 22.0 → 19.3 | table above |
| Maya sizes its pool from free VRAM minus 700 MiB instead of the 90% rule | all experts in VRAM; under 2% faster | arithmetic |
| turboderp's RTX PRO 6000 (edition not stated) ran at a higher power limit than the 300 W Max-Q, and decode is compute-bound | the high value of D falls; not quantified | open |

## Ranking

Sorted by the central estimate in the main configuration (the pair where the engine uses both cards, otherwise the PRO 6000 alone). Entries whose central estimates differ by less than 10% are ordered by feasibility: merged code, sm_120 kernel support, effort. Quality loss orders what remains.

| Rank | ID | Central (range) [25.72 GiB held] | PRO 6000 alone | Merged code | sm_120 kernels | Effort | Quality against the official checkpoint |
|---|---|---|---:|---|---|---|---|
| 1 | A Maya + Maya-L | 59.4 (49.4-74.4) [45.6] | 37.1 | Released MIT engine, own repository created 2026-10-06 | Built for arch 120; measured on an RTX PRO 6000 | Low to medium: one setup script, as Strata in r13; cap the RAM tier; 156.3 GB download | KL 0.188, same top token 90.0%, zero-shot accuracy 99.2% of FP8 (Maya maintainer; 7,672 positions, 400 questions per task) |
| 2 | D ExLlamaV3 + EXL3 3.05 bpw | 64.1 (58.0-71.7) [57.8] | 36.7 | Released (1.4.5 or later) | 2.05 bpw measured on an RTX PRO 6000 | Medium: new venv, flash-attn question from E18-H54, TabbyAPI; Anthropic API not checked | Not measured for all-linear 3.05 bpw; on the registry panel the experts-only 3-bpw packs score 0.0505 and the all-linear 4.05 bpw 0.0255 (floor 0.0115-0.0127) |
| 3 | B llama.cpp + UD-Q3_K_XL | 53.3 (45.0-65.3) [34.1] | 24.8 | Merged (#27773, #29928) | #28282 at `-ub 2048`, `-ub 512` works | Medium: rebuild master (r9); 147.5 GB download | Mean KLD 0.160, top-1 86.25% (unsloth, protocol not published) |
| 4 | C ik_llama.cpp + UD-Q3_K_XL | 53.3 (45.0-65.3) [34.1] | 24.8 | Merged (#2376, #2548) | Text only; #2648, #2684 open | Medium | as B |
| 5 | Bg llama.cpp at `de25343` + GSQ-RCO 3.5-bit | 49.4 (43.5-57.1) | 26.8 | Pinned commit plus patch; no MTP | as B | Medium | KL 0.071 (approximate) and perplexity +4.49% against Q8_0; MMLU-Pro 60.55% against 61.95% (publisher) |
| 6 | H fastllm + UD-Q3_K_XL | 51.1 (45.0-59.1), borrowed factors | - | In mainline | Sparse prefill built for sm_120a; no GLM decode number anywhere | Medium to high | as B |
| 7 | Bi llama.cpp + UD-IQ4_XS | 45.7 (38.2-56.8) | - | Merged | as B | Medium | Mean KLD 0.117, top-1 88.18% (unsloth); KLD 0.1174 for AesSedai's IQ4_XS (wikitext-2) |
| 8 | Bq llama.cpp + bartowski Q3_K_M | 45.9 (38.5-56.9) | - | Merged | as B | Medium | None published |
| 9 | B4 llama.cpp + ggml-org Q4_K | 28.2 (23.1-36.2) | 17.3 | Merged | as B | Medium | None published; Q4 class 0.049-0.050 (unsloth UD-Q4_K_XL; AesSedai Q4_K_M, wikitext-2) |
| 10 | E FreeToken + RedHatAI NVFP4 | 22.0 (16.1-35.0) [19.3]; 30.1 with FP8 attention options | single card | Merged (#332) | Measured on an RTX PRO 6000 | Low, but 159.5 GiB pinned is unproven | NVIDIA's NVFP4 (same expert format): −0.76 to +1.48 points against BF16 on six benchmarks (GB200); FP8 attention options untested |
| 11 | G vLLM TP2 + NVFP4, UVA offload | 10.1 (7.9-14.1) | 11.2 | Merged | FlashInfer 0.7.1 or newer needed for MTP | High | as E |
| 12 | F KTransformers + official FP8 | 6.7 (5.0-10.3) | single card | Released | SM120 in the tutorial, not in the wheel README | High; host-RAM approval | None in the weights |

- Ranks 1 and 2 (59.4 and 64.1) differ by 7%: Maya ranks first on effort and on its built-in Anthropic API; ExLlamaV3 keeps more of its speed when the other project occupies the PRO 6000
- Ranks 3-6 differ by less than 10%: llama.cpp master ranks before ik_llama.cpp because both are merged, llama.cpp also serves vision, and ik_llama.cpp has an open WSL2 abort report on driver 610.x (#1909); the pinned GSQ-RCO build ranks before fastllm (known engine, published recipe); fastllm is last (no GLM decode measurement)
- Ranks 7 and 8 tie on speed and feasibility; UD-IQ4_XS has a published quality figure and Q3_K_M has none

## What the RTX PRO 4000 adds if freed

| ID | Change with the PRO 4000 (24 GB, 672 GB/s published, 17.5-19.3 GiB usable) | Central, tok/s |
|---|---|---|
| A Maya-L, PRO 6000 free | None: experts are already in VRAM; a third card adds a slower layer share | 59.4 (unchanged or lower) |
| A Maya-L, 25.72 GiB held | Experts in VRAM 79.1% → 93.5%; the slower third card offsets the fewer misses | 45.6 → 46.0 |
| B llama.cpp UD-Q3_K_XL, 25.72 GiB held | CPU experts 23.5 → 6.0 GiB | 34.1 → 39.9 (+17%) |
| Bi UD-IQ4_XS | Fully resident; no speed gain; lower measured loss than UD-Q3_K_XL (KLD 0.117 against 0.160) | 45.7 → 45.5 |
| B4 Q4_K | CPU experts 33.9 → 16.4 GiB | 28.2 → 32.2 (+14%) |
| D ExLlamaV3 | 4.05 bpw (153.8 GiB) fits on three cards: registry KL 0.0255 instead of an unmeasured 3.05 bpw loss | 45.8 (39.0-55.4) against 64.1 for 3.05 bpw |
| E FreeToken, F KTransformers, G vLLM | None: one GPU per process, or equal TP shards that a 24 GB rank would cap | unchanged |

## Strata and the workstation recipes

The relayed request asked to check Strata and the other recipes. Each recipe either supplies an efficiency factor above or maps to a GLM path.

| Recipe | Measured here | What it gives GLM-5.3-Flash |
|---|---|---|
| r13 Strata, Qwen3.8 IQ3_S, PRO 6000 | 187.1 tok/s with the MTP draft, 46.84 GiB pinned under WSL2 | Strata cannot load GLM (refuses `glm5next`, no GLM source). The high factor 0.532 comes from this run. Project Maya ("built on Strata ... rewritten for GLM-5.3-Flash") is the GLM path with the same design; its setup maps one to one: `--family qwen --model IQ3_S` → `--model Maya-L`, `--gpu 1` → `--gpus <PRO 6000>,<PRO 5000>`, `--context` → `--context`, MTP draft by default. Strata's pinning of 46.84 GiB disproves the 1 GB WSL2 claim that Maya repeats |
| r11 FreeToken, Qwen3.8 NVFP4 | 87.2 tok/s, every expert in the GPU cache; 63.3 GiB of banks in host RAM | Factor 0.480. The same `ft serve` flags serve RedHatAI NVFP4, but 41% of GLM's experts fit the cache and 159.5 GiB must be pinned (rank 10) |
| r10 vLLM 0.31.0, Qwen3.8 NVFP4 | 66.5 tok/s without MTP, 89.3 with MTP 3 (1.34x) | Factors 0.366 and 0.492. The local vLLM 0.31.0 registers GLM but gates pipeline parallelism off; no vLLM-format checkpoint fits 165 GiB without pruning (rank 11) |
| r7 dual-card capacity | Mistral-Large layer split at 0.808 of the published bandwidth; TP and EP at about 0.5x | The layer split is the pattern of ranks 1-6; r7's rule against TP and EP without P2P removes every TP2 recipe found for GLM |
| r6 gpt-oss-120b | 242 tok/s (e 0.365); the 90% VRAM rule | Low factor; the 90% rule sizes every placement |
| r8 speculative decoding | A trained head pays (EAGLE-3 2.11x) | GLM's MTP layer is a trained head: Maya on two GPUs, llama.cpp `--spec-type draft-mtp`, ik_llama.cpp `mtp:n_max=3` |
| r9, r5 llama.cpp build and server | Source build for sm_120 with a conda toolchain | The local clone (`4fc4ec5`, 2026-07-01) predates GLM support; rebuild master after 2026-10-07 with the same recipe |
| r12 Claude Code launcher | Launcher per model, effort set to the template's highest level | GLM's levels are `low`, `high`, `max` (default `max`), not Qwen's `xhigh`; Maya serves `/v1/messages`; for llama-server and TabbyAPI the Anthropic endpoint is not checked |

## Shortlist

### 1. Project Maya + Maya-L across the PRO 6000 and the PRO 5000 (A)

- **Placement** - PRO 6000 83.8 GiB of weights, PRO 5000 59.4 GiB, both at the 90% limit; 98.3% of the 134.2 GiB of experts in VRAM, 2.3 GiB in a pinned RAM tier; KV-streaming latent 2.8 GiB pinned at 262,144 tokens; checkpoint 156.3 GB on SSD or in host RAM; no host-RAM approval; the PRO 5000 needs the Star Colonel's confirmation and holds about 61 GiB while the server runs
- **Estimate** - 59.4 tok/s central (49.4-74.4); 45.6 while another project holds 25.72 GiB on the PRO 6000; 37.1 on the PRO 6000 alone; 43.5 while a render shares the PRO 5000
- **Blockers** - no Maya run under WSL2 exists, and setup warns that WSL2 is unsupported; the default RAM tier pins all free RAM except about 6 GB (about 430 GiB here) unless `STRATA_GLM_RAM_GB` caps it; the layout needs the PRO 6000 free; Maya's repository is 10 days old; the display card carries a resident server
- **Claims to verify**
  - Maya's CUDA engine builds for arch 120 and serves under WSL2 after its warning; issue #147 reports a page-lock cap near 90 GB per process on native Windows, and whether WSL2 shares that cap is unknown
  - `STRATA_GLM_SPLIT=auto` with `--gpus` follows `CUDA_DEVICE_ORDER=PCI_BUS_ID` indices and puts 98% or more of the experts on a 96 GB + 72 GB pair with a 2 GiB display reserve
  - MTP drafting pipelined over two cards reaches at least Strata's apparent efficiency (0.532) on this pair; GLM's measured acceptance length elsewhere is 2.23 (4 draft tokens) and 2.31 (llama.cpp, n-max 2), against about 2.04 tokens per step in r13 (estimate from 1,043 of 1,864 drafts accepted over 2,048 tokens)
  - The layer-split hand-off without P2P costs no more than 0.15 ms per token
  - Maya-L's KL 0.188 and 99.2% zero-shot accuracy (maintainer's own protocol) hold in an independent check, for example `llama-perplexity --kl-divergence` against an official-precision reference
  - `/v1/messages` works with the r12 launcher at effort `max`, and Maya's "Off" thinking level behaves with a template that always opens a thinking block

### 2. ExLlamaV3 + turboderp EXL3 3.05 bpw across both cards (D)

- **Placement** - 68.5 GiB of weights on the PRO 6000, 48.2 GiB on the PRO 5000, about 23 GiB spare for cache and buffers; checkpoint 125.3 GB; no host-RAM approval; PRO 5000 confirmation needed
- **Estimate** - 64.1 tok/s central (58.0-71.7); 57.8 while the other project holds 25.72 GiB (2.6% of experts on the CPU); 36.7 on the PRO 6000 alone
- **Blockers** - the efficiency rests on one 2.05 bpw run on an RTX PRO 6000 of unstated edition; bytes per token are estimated from the bit rate, not read from headers; no WSL2 report; on this host exllamav3 0.0.43 needed a flash-attn wheel that did not exist (E18-H54); quality at 3.05 bpw with attention quantized is not measured; no MTP draft
- **Claims to verify**
  - ExLlamaV3 1.5.x or 1.6.2 installs with torch 2.14.1 and CUDA 13 under WSL2 and runs GLM without a flash-attn build
  - The 3.05 bpw branch reads about 6.9 GB per token (header read of the EXL3 shards)
  - Decode time per token at 3.05 bpw lies between bandwidth scaling (0.256) and the 2.05 bpw time (compute-bound), and the 300 W Max-Q does not fall below the low value
  - Autosplit over a 96 GB and a 72 GB card without P2P returns correct tensors (issue #333; `EXLLAMA_NO_P2P_COPY=1`)
  - KL of the all-linear 3.05 bpw pack on the registry panel lies near the 3-bpw class (0.0505) and not far above it
  - TabbyAPI, or a proxy, serves the Anthropic Messages API for Claude Code

### 3. llama.cpp master + unsloth UD-Q3_K_XL across both cards (B)

- **Placement** - 80.6 GiB on the PRO 6000, 56.8 GiB on the PRO 5000 (`-sm layer -ts 59/41`, MTP layer included), 2.2 GiB spare; checkpoint 147.5 GB memory-mapped from host RAM; no host-RAM approval; PRO 5000 confirmation needed
- **Estimate** - 53.3 tok/s central (45.0-65.3); 34.1 while the other project holds 25.72 GiB (23.5 GiB of experts on the CPU); 24.8 on the PRO 6000 alone
- **Blockers** - local build predates support; #28282 (illegal memory access at `-ub 2048` on sm_120, `-ub 512` avoids it) and #29950 (compute buffer growth at large `-ub`); context above about 370K tokens at f16 pushes experts to the CPU; quality figure from an unpublished protocol
- **Claims to verify**
  - A master build after 2026-10-07 for sm_120 (r9 recipe) loads the 2026-10-05 unsloth shards and keeps GLM output correct with GPU-resident experts on sm_120 (#28282 was reported with a pre-merge build)
  - 137.4 GiB plus 3 GiB compute buffers per card at `-ub 512` stays under 90% fill on both cards
  - Decode efficiency is at least 0.365 without MTP; `--spec-type draft-mtp` raises it (measured +57% on 5x MI50)
  - KV per token for GLM in llama.cpp is about 11-12 KB at f16 (latent plus indexer key), so 262,144 tokens fit in the 4.2 GiB left
  - Mean KLD 0.160 (unsloth) holds on a published protocol
  - llama-server's Anthropic endpoint works with the r12 launcher

### 4. ik_llama.cpp + UD-Q3_K_XL across both cards (C)

- **Placement** - as entry 3
- **Estimate** - 53.3 tok/s central (45.0-65.3); 34.1 with 25.72 GiB held; 24.8 on the PRO 6000 alone
- **Blockers** - text only (the vision PR was closed); #2684 VRAM growth of 2.8-7.3 MiB per request in llama-server; #2648 possible numerical problem in the non-TP MLA path; #1909 (abort under WSL2 on driver 610.x) not reported for 616.92; local clone predates support
- **Claims to verify**
  - A current build for sm_120 (`-DCMAKE_CUDA_ARCHITECTURES=120`) runs GLM with `--dsa` and `-sm layer` and matches a CPU-only perplexity on the same file
  - `--spec-type mtp:n_max=3` gains on a fully resident split; +19.97% was measured with experts on the CPU
  - #2684 VRAM growth stays inside the 2.2 GiB spare over a long agent session, or `-cuda graphs=0` contains it
  - Driver 616.92 does not reproduce #1909

### 5. llama.cpp at `de25343` + GSQ-RCO 3.5-bit across both cards (Bg)

- **Placement** - 75.0 GiB on the PRO 6000, 52.7 GiB on the PRO 5000, 12 GiB spare; checkpoint 137.1 GB; no host-RAM approval; PRO 5000 confirmation needed
- **Estimate** - 49.4 tok/s central (43.5-57.1), no MTP; 26.8 on the PRO 6000 alone; with 25.72 GiB held, 13.7 GiB of experts go to the CPU
- **Blockers** - a pinned build from before PR #29928 with the publisher's patch, so no MTP; published command runs `-fa off`; the publisher ran it on a "three-gpu" host of unstated type
- **Claims to verify**
  - `de25343` with `native-f32-mmf.patch` builds for sm_120 with this host's toolchain (r9)
  - `NVIDIA_TF32_OVERRIDE=0 GGML_CUDA_MMF_F32_DISABLE=1` and `-fa off` do not cut decode below the low value
  - The publisher's MMLU-Pro −1.40 points and perplexity +4.49% against Q8_0 hold against the official checkpoint, not only against a Q8_0 conversion
  - The file loads in current master, which would add MTP

## GLM-5.3-Flash against DeepSeek V4.1 Flash on this workstation

| Item | GLM-5.3-Flash | DeepSeek V4.1 Flash |
|---|---|---|
| Best decode estimate | 59.4 tok/s (49.4-74.4), Maya + Maya-L on the pair; step-03 estimate, not yet checked adversarially. llama.cpp + UD-Q3_K_XL 53.3 (45.0-65.3) | 23.3 (15.2-50.6), vLLM + EXL3 3.0 bpw TP2, after its check; ik_llama.cpp Q3_K_M 22.5 (17.0-33.2); FreeToken 18.9 (13.1-33.9) |
| Same, with the DeepSeek study's tiers (654/1,150 GB/s and 12/3 ms) | Maya-L 43.8; llama.cpp 40.0; FreeToken 19.8 | 23.3 / 22.5 / 18.9 |
| Best on the PRO 6000 alone | Maya-L 37.1; ExLlamaV3 36.7; FreeToken 22.0 | FreeToken 18.9; ik_llama.cpp Q3_K_M 17.2 |
| Bytes per token, best placement | 11.13 GB, all from VRAM | 11.0-11.7 GB; 15-25% of the 3.19 GB of expert bytes cross PCIe from pinned host RAM, and TP2 adds 5.9-6.7 ms of all-reduce |
| Checkpoint precision in the best placement | 3-bit class (Maya-L) | EXL3 3.0 bpw experts; FreeToken serves official MXFP4 experts |
| Quality loss of that checkpoint | KL 0.188 against FP8 (Maya's protocol); Maya-L is not on the registry panel, where 3-bpw EXL3 packs score 0.0505 | KL 0.0545 for EXL3 3.0 bpw (AtomicChat protocol); none for FreeToken |
| Quality on shared independent benchmarks | Artificial Analysis Index 42 against 39; Vals Index 44.58 against 51.32 (rank 41 against 26 of 49); NVIDIA's six benchmarks: GLM ahead on GPQA Diamond, SciCode, MMMU Pro, Terminal-Bench 2.1 by 0.98-2.83 points, behind on AA-LCR (−7.56) and IFBench (−15.37) | |
| Vendor-reported rows both cards share | every one favours DeepSeek, by 0.9-10.8 points, with different harnesses | |
| Output tokens per Artificial Analysis task | 69k | 89k |
| Time to generate that output at the central estimate | 19.4 min (Maya pair), 21.6 (llama.cpp pair), 52.2 (FreeToken) | 63.7 (vLLM + EXL3), 65.9 (ik_llama.cpp), 78.5 (FreeToken) |
| Host RAM needed | Maya pair: 2.3 GiB pinned RAM tier + 2.8-11.0 GiB KV streaming + the 156.3 GB checkpoint copy; llama.cpp pair: the 147.5 GB checkpoint copy only | 187 GiB (ik_llama.cpp mmap) to 274-288 GiB (vLLM + EXL3, 206-222 pinned); FreeToken about 275 GiB, 195 pinned |
| Approvals needed | PRO 5000 for GLM (Star Colonel's confirmation), with about 61 GiB resident on the display card; no host-RAM approval (checkpoints under 256 GB), except KTransformers | Host-RAM approval for every placement (checkpoints above 256 GB); PRO 5000 approved on 2026-10-16 |
| Effort | Maya: setup script, RAM-tier cap, 156.3 GB download; llama.cpp: rebuild master, 147.5 GB download | vLLM + EXL3: native venv with six patches and two host-pointer fixes (high); ik_llama.cpp: 347 GB download, unmerged #2519 fix (medium); FreeToken: one launch, about 195 GiB pinned (low) |
| Main risk | WSL2 behaviour of a 10-day-old engine; 3-bit quality loss | WSL2 pinned-memory ceiling (195-222 GiB needed, 46.84 proven); #2519 correctness |
| Thinking | Cannot be disabled; `reasoning_effort` `low`, `high`, `max` (default `max`) | not compared in this report |

Sources: DeepSeek figures from `reports/research/deepseek-v41/03-fit-analysis.md` and `04-verify-rank{2,3,4}.md`; quality rows from `02-model-facts-quality.md` (Artificial Analysis, Vals AI and NVIDIA pages, read 2026-10-16); task times are estimates in `fit-estimate.log`.

## Open questions

1. Does Project Maya serve under WSL2, and with which pinned RAM-tier size? Check: `./setup.sh --check` and one launch with `STRATA_GLM_RAM_GB=8` on the pair, after the Star Colonel confirms the PRO 5000
2. ExLlamaV3's decode time at 3.05 bpw on the Max-Q. Check: header read of the EXL3 shards, then one `exllamav3` decode run if the install works
3. The WSL2 pinned-memory ceiling above 63.3 GiB; it decides the single-card layouts (Maya 61.7 GiB, FreeToken 159.5 GiB, vLLM 74-101 GiB). Check: `cudaHostAlloc` in 256 MiB chunks until refusal (FreeToken PR #233 method)
4. Whether the other project's 25.72 GiB on the PRO 6000 and the render on the PRO 5000 recur; they cost Maya 23-27% of its central estimate
5. Quality of the 3-bit checkpoints on one protocol: the registry panel covers only EXL3/TR3 and official FP8; Maya-L, UD-Q3_K_XL and GSQ-RCO each report on their own protocol
6. Whether llama-server and TabbyAPI serve the Anthropic Messages API for the r12 launcher

## Sources

Web sources, all read on 2026-10-16:

- llama.cpp PR #29928, GLM5Next MTP (merge date, `--spec-type draft-mtp`, 5x MI50 and 6x RTX 3090 measurements) - https://github.com/ggml-org/llama.cpp/pull/29928, read by this step (`curl -sL`, saved as `logs/glm-53-flash-fit/pr-29928.html`)
- llama.cpp PR #27917 (open) - https://github.com/ggml-org/llama.cpp/pull/27917, read by this step (`pr-27917.html`)
- Project Maya README, `docs/SETTINGS.md`, `maya.py`, issue #172 (RTX PRO 6000 Maya-M 81.0 tok/s), issue #147 (Windows page-lock cap), `bench/results/MAYA-L.md` - https://github.com/mw00/project-maya (hybrid report [15]-[22])
- Maya GGUF file listing - https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF (hybrid [23], deployment W34)
- ExLlamaV3 releases (1.5.0: 93.65 tok/s at 2.05 bpw on an RTX PRO 6000; 1.5.1; 1.6.2) - https://github.com/turboderp-org/exllamav3/releases (deployment W36); issues #333, #327, #348 (hybrid [53]-[55])
- turboderp EXL3 branches - https://huggingface.co/turboderp/GLM-5.3-Flash-exl3 (hybrid [56], deployment W35)
- unsloth GGUF and KLD table - https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF, https://unsloth.ai/docs/models/glm-5.3-flash (checkpoints [28][29])
- GSQ-RCO GGUF and runtime recipe - https://huggingface.co/pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF (checkpoints [34], deployment W14)
- bartowski, ggml-org, AesSedai GGUFs - https://huggingface.co/bartowski/GLM-5.3-Flash-BF16-GGUF, https://huggingface.co/ggml-org/GLM-5.3-Flash-GGUF, https://huggingface.co/AesSedai/GLM-5.3-Flash-GGUF (checkpoints [30]-[32])
- Quant fidelity registry, revision 394b6475 - https://huggingface.co/datasets/malaiwah/quant-fidelity-registry (checkpoints [21])
- llama.cpp PR #27773 and issues #28282, #29950 - https://github.com/ggml-org/llama.cpp/pull/27773, https://github.com/ggml-org/llama.cpp/issues/28282, https://github.com/ggml-org/llama.cpp/issues/29950 (hybrid [43][45], deployment W18-W19)
- ik_llama.cpp PR #2376, PR #2548, issue #2684 - https://github.com/ikawrakow/ik_llama.cpp/pull/2376, https://github.com/ikawrakow/ik_llama.cpp/pull/2548, https://github.com/ikawrakow/ik_llama.cpp/issues/2684 (hybrid [48]-[50], deployment W22-W24)
- fastllm GLM guide - https://github.com/ztxz16/fastllm/blob/master/docs/glm5.md (hybrid [58])
- FreeToken PR #332 and model list - https://github.com/FlashML-org/FreeToken/pull/332, https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/models.md (hybrid [36][38])
- RedHatAI NVFP4 - https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4; NVIDIA NVFP4 - https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4 (checkpoints [3][5])
- KTransformers tutorial and issue #2183 - https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/kt-kernel/GLM-5.3-Flash-Tutorial.md, https://github.com/kvcache-ai/ktransformers/issues/2183; HF discussion #40 - https://huggingface.co/zai-org/GLM-5.3-Flash/discussions/40 (hybrid [24][26], deployment W8, W46)
- vLLM issues #53963 and #59724, recipe - https://github.com/vllm-project/vllm/issues/53963, https://github.com/vllm-project/vllm/issues/59724, https://recipes.vllm.ai/zai-org/GLM-5.3-Flash (datacenter [5][22][26])
- Artificial Analysis comparison - https://artificialanalysis.ai/models/comparisons/deepseek-v4-1-flash-vs-glm-5-3-flash; Vals AI - https://www.vals.ai/models/zai_glm-5.3-flash, https://www.vals.ai/models/deepseek_deepseek-v4.1-flash (model facts [W9]-[W11])
- RTX 5880 Ada bandwidth (third-party specification) - https://getdeploying.com/gpus/nvidia-rtx-5880-ada (deployment W53)

Local sources:

- L1. `reports/research/deepseek-v41/01-rig-survey.md` - VRAM totals, PCIe and host RAM rates, disk rate, 46.84 GiB pinned
- L2. `reports/research/glm-53-flash/02-model-facts-quality.md`, `02-checkpoints-quality.md`, `02-hybrid-local-engines.md`, `02-datacenter-engines.md`, `02-deployment-recipes.md` - step-02 findings; source codes in brackets refer to their lists
- L3. `reports/research/deepseek-v41/03-fit-analysis.md`, `04-verify-rank2.md`, `04-verify-rank3.md`, `04-verify-rank4.md` - DeepSeek estimates, tiers, zero-copy rates, FreeToken pin budget, CPU rates
- L4. `docs/recipes/r6-moe-120b.md`, `r7-dual-card-capacity.md`, `r8-speculative-decoding.md`, `r10-qwen38-flash-next-vllm.md`, `r11-qwen38-flash-next-freetoken.md`, `r13-qwen38-flash-next-strata.md`; `docs/quantized-inference-sota.md` (storage rule, SGLang 0.70x, JIT time); `docs/experiments/quantized-inference-experiments.md` lines 105-117, 1031, 1379-1395, 1442-1460
- L5. `logs/glm-53-flash-hfapi/headers/gguf__*.txt` and `RedHatAI_GLM-5.3-Flash-NVFP4.groups.json` - header group totals written by step 02
- L6. `python3 -I logs/glm-53-flash-fit/qwen38_local_bytes.py /home/lab/.cache/strata-data/models/IQ3_S /home/lab/.cache/huggingface/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4/snapshots/7b719225242aacd3dbd3f9407468c2ee9a9d2594 <same>/config.json | tee logs/glm-53-flash-fit/qwen38-local-bytes.log` - Qwen3.8 bytes per token from local headers (no tensor data read)
- L7. `python3 -I logs/glm-53-flash-fit/fit_estimate.py logs/glm-53-flash-hfapi/headers | tee logs/glm-53-flash-fit/fit-estimate.log` - every estimate in this report
- L8. `grep -n -E "class Glm5Next|SupportsPP|PP is gated|make_empty_intermediate_tensors" tmp/qwen38/.venv/lib/python3.12/site-packages/vllm/models/glm5next/common/model.py`; `grep -n -E "pipeline_parallel_size > 1|Pipeline parallelism is not supported" .../vllm/config/model.py`; `grep -m1 '^Version' .../vllm-*.dist-info/METADATA` → 0.31.0
- L9. `git -C tmp/strata log -1 --format='%h %cd %s' --date=iso`; `grep -n -i glm tmp/strata/tests/core/gguf_geometry_test.cpp`; `grep -rli glm tmp/strata/src tmp/strata/include | wc -l`

<!-- complete -->
