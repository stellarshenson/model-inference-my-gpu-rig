# GLM-5.3-Flash - hybrid GPU and host-RAM engines

Researched 2026-10-16 for one or two workstation GPUs plus host RAM. Every web source in the Sources list was read on 2026-10-16. Local facts carry the command that produced them (codes L1-L12). Engine and sm_120 findings from the DeepSeek V4.1 Flash study (`reports/research/deepseek-v41/02-hybrid-engines.md`) are reused where they apply and are not repeated.

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published log or method), **estimate** (derived in this report; the derivation is shown).

## Summary

- **Strata (upstream) does not run GLM-5.3-Flash and has no plan for it.** Its setup offers the families `qwen`, `swift`, `coder`, `unsloth`, `nvfp4` and `qwen36` [L7], and since 2026-10-13 the engine refuses a GGUF whose architecture is `glm5next` by name [L8]. The owner wrote on 2026-10-01 that "Other MoE architectures (DeepSeek, GLM) aren't planned" [4]. Two draft PRs that port GLM from Project Maya (#1420, #1476) are open, untested on CUDA hardware, and reject WSL [7][8]. Feature request #2067 (2026-10-12) has no owner reply [11]
- **Project Maya is the Strata-derived engine built for GLM-5.3-Flash only** (MIT, repository created 2026-10-06, v1.1.x) [15]. It keeps the most-used experts in VRAM, the next ones in pinned RAM and the rest on the SSD, splits layers over 1-16 GPUs of unequal size with no P2P, drafts with the MTP block on two or more GPUs, and serves the OpenAI and Anthropic APIs [15][16]. It has the most published measurements of any engine, among them 81.0 tok/s decode on one RTX PRO 6000 Blackwell Workstation Edition (measured by @yundddd, with the 2-bit Maya-M) [21]. Its inputs that are not 2-bit are Maya-L (156.32 GB, IQ3_S/IQ4_XS experts) and turboderp's EXL3 3.05/4.05 bpw [15][19][23]
- **Maya prints a warning on WSL2 and continues on the CUDA path**; it refuses WSL2 only on its AMD HIP path [18]. Its stated reason, "WSL2's driver pins only about 1 GB of RAM", is contradicted on this host, where Strata pinned 46.84 GiB in one allocation and FreeToken held 63.3 GiB of pinned expert banks [L11]. Native Windows caps page-locked memory near 90 GB per process (Maya #147, measured on driver 617.14) [22]; whether WSL2 has the same cap is not known
- **KTransformers merged native FP8 support on 2026-08-26** (PR #2173): every routed expert stays FP8 in host RAM and runs on the AVX-512 FP8 CPU kernel; SM120 is listed; at least 350 GB of available RAM is required [24][25]. This host meets the RAM (440 GiB available [L2]) and instruction-set requirements [L1]. With every expert on the CPU, host RAM bandwidth bounds decode at about 12.9 tok/s here (estimate below)
- **FreeToken `main` serves GLM-5.3-Flash since PR #332 (2026-09-01)** from the RedHatAI NVFP4 checkpoint on one GPU: 35 tok/s measured by the PR authors on an RTX PRO 6000 Blackwell; it pins about 160 GiB of expert banks (192 GB RAM recommended) [36][38]. That pinned size is above anything proven under WSL2 on this host [L11]
- **llama.cpp and ik_llama.cpp both have GLM-5.3-Flash on `master`/`main`:** llama.cpp PR #27773 (2026-09-30) and MTP PR #29928 (2026-10-07); ik_llama.cpp PR #2376 (2026-09-14), with MTP (#2548) and vision (#2640) after it [43][44][48][50]. One sm_120 defect is open in llama.cpp: #28282, an illegal memory access in long prefill at `-ub 2048`, avoided with `-ub 512` [45]. The local clones in `vendor/` predate both merges [L10]
- **ExLlamaV3 runs GLM-5.3-Flash since v1.4.5** with CPU MoE offload and layer split; tensor parallel was not implemented for this architecture at v1.4.6 (2026-09-04); quantized KV cache arrived in v1.4.8 [53][54][56]. fastllm and LvLLM also list GLM-5.3-Flash [57][58][60]
- **For the PRO 6000 + PRO 5000 pair**, the engines with a layer split that needs no P2P are Maya, llama.cpp / ik_llama.cpp (`-sm layer -ts`), ExLlamaV3 (autosplit) and fastllm (`--device cudapp=2`). KTransformers and LvLLM split across cards with tensor parallel, which ran at about 0.5x one card on this host (rounds E23/E24). FreeToken uses one GPU
- **Estimate:** the pair holds all 144.1 GB of Maya-L's routed experts in about 155 GB of expert pool, and GPU-side memory reads then bound decode near 63 tok/s without drafting. The PRO 6000 alone holds about 59% of them and needs a pinned RAM tier of about 58.6 GB under WSL2. For comparison, the checked DeepSeek V4.1 Flash estimates on this host were 18.9-23.3 tok/s

## GLM-5.3-Flash facts that set placement

| Property | Value | Source |
|---|---|---|
| Architecture | `Glm5NextForConditionalGeneration`; `model_type` `glm5_next` (text `glm5_next_text`) | [1] |
| Parameters | 321,323,031,390: F8_E4M3 314,396,639,232, BF16 6,926,096,640, F32 295,518; the card states "320B total parameters and just 18B active" | [2][3] |
| Repository | created 2026-08-25, MIT, not gated, 74 files, 328,366,173,639 bytes, revision `46a050bec1` | [3]; L12 |
| Layers | 45: 34 KDA linear-attention layers and 11 DSA layers (layers 3, 7, ..., 43) | [1] |
| DSA layers | NoPE MLA (`qk_rope_head_dim` 0), `kv_lora_rank` 512, 64 heads; indexer 32 heads × 128, `index_topk` 2048, `index_kpool` 4, tail always selected | [1] |
| KDA layers | 64 heads × 128, short convolution 4, gate lower bound -5 | [1] |
| MLP | layers 0-2 dense (intermediate 12,288); 42 MoE layers, 288 routed + 1 shared expert, top-8, sigmoid router, `routed_scaling_factor` 2.5, `swiglu_limit` 10 | [1] |
| Residual | mHC hyper-connections, 4 streams (`hc_mult` 4), 20 Sinkhorn iterations | [1] |
| Draft head | 1 NextN (MTP) layer | [1] |
| Context | `max_position_embeddings` 1,048,576 | [1] |
| Vision | 24-layer ViT, hidden 1,024 | [1] |
| Weight format | FP8 E4M3, block 128 × 128 | [1] |

Derived from `config.json` (estimate):

| Quantity | Value | Derivation |
|---|---|---|
| One routed expert | 25,165,824 parameters | 3 × 4,096 × 2,048 |
| Routed experts in the trunk | 12,096 = 304.4B parameters; 311.7B with the MTP layer | 42 × 288; 43 × 288 |
| Routed parameters per token | 8.456B | 8 × 42 × 25,165,824 |
| Routed bytes per token | FP8 8.46 GB; NVFP4 4.76 GB; Maya-L 4.00 GB | 1 B, 0.5625 B (4.5 bpw) and 11.915 MB average per expert |
| Maya-L routed experts | 144.1 GB (11.665 MB per expert; 12.976 MB in the 8 layers with Q5_K down) | IQ3_S 3.4375 bpw gate/up, IQ4_XS 4.25 bpw down [19]; a Maya log reports "12096 experts (144.1 GB)" for Maya-L [22] |
| Hidden state that crosses a layer split | 32 KiB per token | 4 mHC streams × 4,096 × 2 B |
| MLA latent cache | 11,264 B per token in bf16; 11.8 GB at 1,048,576 tokens | 11 layers × 512 × 2 B |
| KDA recurrent state | 142.6 MB per sequence if held in fp32 | 34 × 64 × 128 × 128 × 4 B |

The third-party starting points (about 18B active, 45 layers, 8 of 288 routed experts, `glm5_next`, hybrid sparse and linear attention, a vision path) agree with the config and the card. The context in the config is 1,048,576 tokens; no 256k figure appears in it.

## Workstation facts used

| Fact | Value | Source (command) |
|---|---|---|
| CPU instruction sets | `avx512f`, `avx512bw`, `avx512_bf16`, `avx512vbmi` on all 64 threads; no `amx_tile` | L1: `grep -o -w -E 'avx512_bf16\|avx512vbmi\|avx512bw\|avx512f\|amx_tile' /proc/cpuinfo \| sort \| uniq -c` (2026-10-16) |
| Host RAM | 503 GiB total, 440 GiB available | L2: `free -g` (2026-10-16, about 22:40) |
| GPUs now | index 0 PRO 4000: 20,490 MiB in use (other project); index 1 PRO 6000: 97,887 MiB, 0 MiB in use; index 2 PRO 5000: 73,415 MiB, 5,931 MiB in use | L3: `nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader` |
| System software | glibc 2.39; system Python 3.14.8 (KTransformers wheels are cp311/cp312 only [32]) | L4: `ldd --version`; `python3 --version` |
| Cache disk | Hyper-V virtual disk, 1.3 TB free; 3.3-4.2 GB/s sequential (rig survey) | L5: `df -h /home/lab/.cache`; `01-rig-survey.md` |
| Host RAM read, PCIe | 136-150 GB/s at 32 threads; pinned copies 56.7 GB/s (PRO 6000), 28.8 GB/s (PRO 5000), 71.7-73.2 GB/s both | `01-rig-survey.md` (measured by the rig-survey agent) |
| Pinned memory proven under WSL2 | 46.84 GiB in one allocation (Strata, `cudaHostRegister PORTABLE ok`); 63.3 GiB of FreeToken expert banks; ceiling never probed | L11: `docs/recipes/r13-qwen38-flash-next-strata.md` (Footprint line); `docs/recipes/r11-qwen38-flash-next-freetoken.md` line 27 |
| Card to card | `can_device_access_peer` False both ways for PRO 4000 + PRO 6000; NCCL via shared memory, 25.8 GB/s, 74 us floor; the PRO 6000 + PRO 5000 pair was not tested | `docs/experiments/quantized-inference-experiments.md` line 1346 (round E23-H74) |
| Local Strata checkout | `296b59d2` (2026-10-14 01:51 +0200), the same commit as the remote `main` head on 2026-10-16 | L6: `git -C tmp/strata log -1 --format='%h %cd %s'`; `curl -s 'https://api.github.com/repos/Niko1221/Strata/commits?per_page=3'` |
| Local llama.cpp clones | `vendor/llama.cpp` 4fc4ec5 (2026-07-01), `vendor/ik_llama.cpp` 84f7631 (2026-07-02); no `glm5next` code in either | L10: `git -C vendor/<repo> log -1 --format='%h %cd' --date=short`; `grep -rl -i glm5next vendor/<repo>/src` (no output) |

## Engine status

| Engine | GLM-5.3-Flash status on 2026-10-16 | Checkpoint formats | sm_120 evidence for GLM | WSL2 statement |
|---|---|---|---|---|
| Strata (Niko1221) | Not supported; not planned (owner, 2026-10-01); draft PRs #1420/#1476 open, CUDA build untested | - | - | PRs #1420/#1476 reject WSL [7][8] |
| Project Maya (mw00) | Supported; the engine exists for this model only; v1.1.13 named in the newest README row | Maya GGUF quants (S, S24, M, L), turboderp EXL3 3.05/4.05 bpw (experimental) | Built for arch 120 and measured on RTX PRO 6000 WS, RTX 5090, RTX PRO 4000 Blackwell [15][21] | "Not WSL2"; setup warns and continues on CUDA [15][17][18] |
| KTransformers (kt-kernel + SGLang-KT) | Merged, PR #2173 (2026-08-26); official tutorial; ktransformers 0.7.2 (2026-10-15) | Official FP8 (no conversion); an AWQ-W4A16 config with `RAWINT4` exists [28] | Tutorial lists SM89 and SM120; PR measured on 4x RTX 5090; the kt-kernel README lists the wheel for SM 80/86/89/90 only [24][25][31] | No statement found |
| FreeToken | Merged, PR #332 (2026-09-01); image input PR #479 | RedHatAI NVFP4 (compressed-tensors), LibertAIDAI NVFP4 (ModelOpt); GGUF PR #721 open | Measured on RTX PRO 6000 Blackwell [38]; OOM on 16 GB RTX 5070 Ti (#611) [40] | `--moe-cpu-layers auto` exists for Windows/WSL pinned-memory caps [37] |
| llama.cpp | Merged, PR #27773 (2026-09-30, `649dcb103`); MTP PR #29928 (2026-10-07); `-sm tensor` PR #30499 open | GGUF (`glm5next`): Unsloth UD-IQ1_S to UD-Q6_K_XL, others | Issue #28282 open on 2x RTX PRO 5000 + RTX 5090 [45] | No statement found |
| ik_llama.cpp | Merged, PR #2376 (2026-09-14, `42a9a2f`); MTP and vision PRs closed after it | GGUF (`glm5next`) | PR author tested on an RTX PRO 6000 (the page does not name sm_120) [48] | No statement found |
| ExLlamaV3 | Supported since v1.4.5 (`Glm5NextForConditionalGeneration`, multimodal) | EXL3 2.05-4.05 bpw (turboderp), 4.0 bpw (JANGQ-AI), others | Issue #333 on 2x RTX PRO 6000 Max-Q (sm_120), fixed by a P2P check in `dev` [53] | No statement found |
| fastllm | In the mainline model list | ModelOpt NVFP4, GGUF `glm5next` (incl. Unsloth UD-IQ2_XXS) | FlashInfer sparse prefill compiled as `sm_120a`; runtime validated on RTX 5090 [58] | No statement found; a Windows + NVIDIA install row exists [57] |
| LvLLM (vLLM + lk_moe) | Listed; SM120 "fixed", spec decoding "MTP" | Not stated | Claimed: 2x RTX 5060 Ti TP2 [60] | None in the README |
| PolyStrata (VecSzn) | Second engine `strata-poly` beside Strata; page reachable on 2026-10-16 | GSQ-RCO 3.0-bit (114 GB), UD-IQ2_XXS, REAP50-Q3_K_M | Claimed on RTX 5090 [61] | No statement found |
| Strata-GLM53F (lighttransport) | Fork branch `glm53f`, binary `strata-glm-decode` | Own Q23 (2/3-bit) repacks incl. expert-pruned; UD-Q2_K_XL | Not mentioned [62] | Not mentioned |

## Placement per engine

| Engine | Routed experts | Attention, shared expert, dense layers | KV cache and KDA state | Disk | Host RAM needed |
|---|---|---|---|---|---|
| Project Maya | Three tiers: VRAM pool sized from free VRAM (`--expert-cache auto`), pinned RAM tier sized from free RAM (all but about 6 GB), the rest read from the SSD with O_DIRECT; tiers adapt as experts are used; a CPU lane computes some RAM-tier experts, the rest go over PCIe, split by a start-up measurement or `--calibrate` [15][16] | GPU (dense weights 6.86 GB for Maya-M at Q6_K) [21] | GPU; `--kv-streaming on` by default keeps each DSA layer's latent cache in pinned RAM with a 32,768-position window in VRAM [16] | Yes, expert tier of last resort | 32 GB minimum (claimed); more RAM keeps more experts off the SSD [15] |
| KTransformers | All in host RAM as FP8, computed by kt-kernel; `--kt-num-gpu-experts N` keeps N per layer on the GPU, but Layerwise Prefill (default in the tutorial) normalises that to 0 for GLM; prefill above `--kt-gpu-prefill-token-threshold` streams experts to the GPU layer by layer [24] | GPU (SGLang-KT), CUDA graph decode | GPU | No | About 306 GiB of weights; "reserve at least 350 GB" [24][26] |
| FreeToken | Host RAM in pinned NVFP4 banks (about 160 GiB); GPU LRU slot cache from leftover VRAM; misses split between PCIe fetch and CPU (`--moe-strategy hybrid`) [37][38] | GPU; optional resident FP8 attention/MLP (`FREETOKEN_GLM5_ATTN_FP8`, `FREETOKEN_GLM5_MLP_FP8`) [38] | GPU; KDA state snapshots every 64 tokens for the prefix cache [38] | No (an NVMe tier is PR #337, open [41]) | 192 GB recommended [38] |
| llama.cpp | `-ot` patterns or `--n-cpu-moe`/`-cmoe` put chosen expert tensors on the CPU; the rest stay on the GPU | GPU with `-ngl` | GPU; indexer cache stores key and gate per token [43] | Through the file mapping when `mmap` is on | The GGUF's size less what sits in VRAM |
| ik_llama.cpp | `-ot exps=CPU` with chosen layers on the GPU (e.g. `-ot "blk.(44\|45).ffn*.*exps=CUDA0"`) [48][49] | GPU | GPU; f16 or q8_0 KV; `--dsa` enables sparse attention [48] | Through the file mapping | As llama.cpp |
| ExLlamaV3 | CPU MoE offload of chosen layers (`cpu_moe_offload_layers`), AVX2/AVX-512 CPU kernels [52][53] | GPU | GPU; FP16, or quantized since v1.4.8 [54] | No | Not stated |
| fastllm | `--moe_device cpu\|cuda\|numa\|disk` or a per-device layer count map; optional per-card expert cache `--moe_cuda_cache` [57][58] | GPU | GPU, paged | `disk` is a `--moe_device` value [57] | Not stated |
| PolyStrata | Hottest experts on the GPU (about 2,470 on a 32 GB card), the rest in RAM, the GGUF read in place from the SSD [61] | GPU | Not stated | Yes | 96 GB beside a 32 GB card for the 3.0-bit file (claimed) [61] |

## Two cards: PRO 6000 + PRO 5000

| Engine | Multi-GPU mode | Unequal cards | Cross-card traffic per decode token | Status for this pair under WSL2 |
|---|---|---|---|---|
| Project Maya | Layer split; `STRATA_GLM_SPLIT=auto` searches placements on 2-4 GPUs by free VRAM; on two GPUs the MTP draft runs pipelined (one half drafts while the other finishes the token) [16] | Yes; measured on RTX 3090 + RTX 3060 (33.7 tok/s, Maya-M) [15] | One 32 KiB hidden state per boundary (estimate); `STRATA_GLM_DUAL_PREFILL` peer copies need NVLink and stay off without P2P [16] | Unmeasured; setup warns about WSL2 [18] |
| llama.cpp | `-sm layer -ts`; `-sm tensor` for GLM is PR #30499 (open) [46] | Yes (`-ts`) | One hidden state per boundary | Unmeasured; `-ub 2048` defect #28282 reported on a 3-card sm_120 host [45] |
| ik_llama.cpp | `-sm layer`, `--fit` [48] | Yes | One hidden state | Unmeasured |
| ExLlamaV3 | Layer split (autosplit); tensor parallel `NotImplementedError` for this architecture at v1.4.6 [53] | Yes | One hidden state | Issue #333 (false P2P report returns zero tensors) is fixed in `dev` and set off by `EXLLAMA_NO_P2P_COPY=1`; on this host torch reports no P2P (E23), so the false-positive path should not occur (inference, untested on the PRO 5000) |
| fastllm | `--device cudapp=2` layer pipeline; `--moe_device '{"cuda:0":7,"cuda:1":4,"numa":34}'` places MoE layers per card; `--tp 0,1` with per-card expert cache [58] | Yes (per-card counts) | Layer pipeline: one hidden state; TP: all-reduce | Unmeasured |
| KTransformers | `--tp-size 2` [24][26] | Not stated | All-reduce per layer; at the 74 us WSL2 floor about 90 all-reduces cost about 6.7 ms per token (estimate: 2 per layer × 45 layers) | TP ran at about 0.5x one card on this host (E23/E24); a 2x RTX PRO 6000 Max-Q host with 256 GB RAM failed with OOM because the whole FP8 model must sit in RAM [26] |
| LvLLM | TP2/TP4, mixed architectures [60] | Yes (mixed TP4) | All-reduce | Tensor parallel; same E23/E24 limit |
| FreeToken | None upstream (`--gpu` selects one device); TP PR #507 open [37][41] | - | - | PRO 5000 unused |

## sm_120 and WSL2 notes

| Engine | Item | State | Source |
|---|---|---|---|
| Project Maya | Setup on WSL2: CUDA path prints "this is WSL2, which Maya does not support: WSL2's driver pins only about 1 GB of RAM for the GPU, and Maya's RAM tier pins tens of GB. Use a native Linux install." and continues; HIP path fails on WSL | `maya.py` lines 865-867 and 637-638 | [18] |
| Project Maya | Native Windows: `cudaHostAlloc` and `cudaHostRegister` both stop near 90 GB per process (RTX 5090, driver 617.14, 192 GB RAM); memory locked by the OS alone gives an illegal memory access because the GPU reads the RAM tier directly; owner: "The cap is the driver's" | Open; serving above the cap through the CPU lane is planned | [22] |
| Project Maya | Blackwell needs CUDA 12.8 or newer; the engine builds with `archs [120]` | Measured on RTX PRO 6000 WS under Linux in Docker | [15][21] |
| Strata (Qwen engine, reference) | Strata's setup prints the same 1 GB WSL pinning warning; on this host the engine pinned 46.84 GiB without failure | Measured by this project (round E33) | L11 |
| FreeToken | `--moe-cpu-layers auto` "is for Windows/WSL only, where CUDA pinned memory is capped"; PR #233 (WSL pin probe) was open on 2026-10-16 | Applies to GLM's 160 GiB of banks | [37]; DeepSeek report |
| FreeToken | RTX 5070 Ti 16 GB: OOM while loading GLM's GPU-resident part; RTX 5090 32 GB: "cache budget too small: minimum plan ... needs 8261206016 B > budget 6944361021 B" | Open, no maintainer reply; does not bind a 96 GB card | [39][40] |
| llama.cpp | #28282: illegal memory access in long prefill at `-ub 2048`, built from PR #27754; `-ub 512` avoids it; on `master` (5e03bdd87) 2x RTX 5090 with all experts on the CPU completed 32K and 190K prefills at `-ub 2048`; GPU-resident experts not retested | Open | [45] |
| ik_llama.cpp | #2684: VRAM grows 3.5-6.6 MiB per request in `llama-server` (A100, not sm_120); `-cuda graphs=0` reduces it to 2.8 MiB | Open | [49] |
| ik_llama.cpp | #2519 (sm_120, MXFP4 routed experts, from the DeepSeek study): GLM GGUFs use K and IQ formats, not MXFP4, so this path is likely not exercised (inference, untested) | Open | DeepSeek report |
| ExLlamaV3 | #333: on a Linux 2x RTX PRO 6000 Max-Q host, torch reported P2P and `tensor.to('cuda:1')` returned zeros, so a layer split decoded gibberish | Fixed in `dev` (2026-09-05); `EXLLAMA_NO_P2P_COPY=1` | [53] |
| KTransformers | PyPI kt-kernel wheels: cp311/cp312, manylinux_2_35 (this host: glibc 2.39, Python 3.14.8 → needs a 3.11/3.12 environment); FP8 method needs AVX512F + BW + BF16 + VBMI (present here); no AMX needed | - | [31][32]; L1, L4 |
| fastllm | FlashInfer `GLM53_NOPE` sparse prefill compiled for `sm_120a` with CUDA ≥ 12.9; FP8 sparse attention differs from BF16 by 18.9%/24.6% relative L2 on 16K/32K first-step logits | Documented | [58] |

## Measured and claimed numbers

Numbers on 2-bit or expert-pruned checkpoints are marked; they show engine behaviour only and are not candidates for this workstation.

| Engine | Hardware | Checkpoint | Decode tok/s | Prefill tok/s | Label | Source |
|---|---|---|---|---|---|---|
| Project Maya v1.1.7 | 1x RTX PRO 6000 Blackwell WS 96 GB (500 W limit), Ryzen 7 9800X3D, 61 GB RAM, Linux in Docker | Maya-M (2-bit), 262,144 context | 81.0 (two runs 80.7 / 81.0; 3 × 256 tokens, greedy); VRAM hit 98%; no drafting | 2,355 (2K), 3,102 (8K) | measured by @yundddd | [21] |
| Project Maya v1.1.4 | 2x RTX 5880 Ada 45 GB, Xeon Gold 5420+, 393 GB RAM | Maya-L, 256K context | 54.5 | 1,401 (8K) | measured by @vjsyong | [15] |
| Project Maya v1.1.3 | 4x Tesla V100 32 GB, 24 cores, 100 GiB RAM limit | Maya-L, 32K context | 48.3 (after `--calibrate`) | 499 | measured by @areslp | [15] |
| Project Maya v1.1.4 | 2x RTX 3090 24 GB (250 W), EPYC 7452, 256 GB RAM | Maya-L, 128K context | 30.2 | 801 | measured by @orochifj | [15] |
| Project Maya v1.1.7 | 1x RTX 3090 Ti 24 GB (a VM), EPYC 7302P, 240 GB RAM | Maya-L, 32K context | 18.2 (tuned) | 791 | measured by @Jw88888 | [15] |
| Project Maya v1.0.24 | 1x RTX 4090 24 GB, Ryzen 9 9950X3D, 192 GB DDR5, Windows 11 | Maya-L, 128K context | 16.4 | 1,371 | measured by @npc97 | [15] |
| Project Maya v1.1.3 | 1x RTX 5090 32 GB, 192 GB RAM, Windows 11 (pin cap near 90 GB) | Maya-L, 128K context | 3.06 (12.9 disk reads per token) | not reported | measured by @gmanzienko | [22] |
| KTransformers PR #2173 | 4x RTX 5090, TP4, 64 CPU threads, 0 GPU experts, CPU not stated | Official FP8 | 14.12-16.97 (250-token target) | 131.5 (493 tokens) → 1,152.9 (16,350 tokens) | measured by yyj6666667 (KT member) | [25] |
| KTransformers 0.7.0.post1 + patches | 2x L40S 48 GB (sm_89), TP2, EPYC 9845 (AVX-512, no AMX), 768 GB DDR5-5200 | Official FP8, `--kt-max-deferred-experts-per-token 4` | 18.3 (15.6 without deferral); later update 44.2, and 35.8 with the second GPU idle | 936 steady at 68K; later 1,640 at 16K | measured by goldvet | [35] |
| KTransformers community tree + prefill lend | 2x RTX 5070 Ti 16 GB (sm_120), dual EPYC 7452 | NVFP4 experts | 18.3 → 20.0 | 163 → 327 (38K), 155 → 292 (114K) | measured by 05yuki | [30][34] |
| FreeToken PR #332 | 1x RTX PRO 6000 Blackwell 96 GB, host not stated | RedHatAI NVFP4 | 35 (bs 1, 512 steps, AIME25); 23 with the cache capped at 32 GB | not reported | measured by the PR authors | [38] |
| llama.cpp PR #27773 branch | 1x RTX 4090 24 GB, 128 GB DDR5 | IQ3_S (avar6) | about 9 at start, about 6 near 128K | about 300 (256K context, `-ub 2048`) | measured by Sciguy429 | [43] |
| ik_llama.cpp | 1x A100 40 GB, EPYC 7713P, 512 GB DDR4-3200 | UD-Q4_K_XL, experts of blocks 42-45 on GPU, MTP `n_max=1` | 18.4-18.7 | not reported | measured by cfsilva76 | [49] |
| ik_llama.cpp PR #2376 | 3x RTX 3090, DDR4 | UD-IQ3_XXS | 14.6 | 65.8 (9.5K prompt) | measured by devMiikaK | [48] |
| ik_llama.cpp PR #2376 | 2x RTX 3090 + RTX A4000, 192 GB DDR5 | UD-IQ4_XS, `-ncmoe 28`, 16K | about 8 | about 100 | measured by Nexesenex | [48] |
| ik_llama.cpp PR #2376 | 1x RTX 3090, EPYC Milan 8-channel DDR4-3200 | UD-IQ4_XS | 6.1 | 95.8 (69K prompt) | measured by maximus2600 | [48] |
| ExLlamaV3 v1.4.6 / v1.4.8 | 6x RTX 3090, Ryzen 9 9950X, 128 GB | 6.05 bpw, CPU MoE split, 1M context | 11.3 / 10 | 29.2 / 6.8-7 | measured by Applegrcoug | [55] |
| fastllm | 8x RTX 5090, `cudapp=8` | NVFP4 experts, MTP off | not reported | 2,683.4 (16,384 tokens), 2,642.1 (32,768) | measured by the fastllm authors (2026-10-03) | [59] |
| LvLLM | 2x RTX 5060 Ti TP2 (sm_120); 2x RTX 3090 TP2; mixed TP4 | not stated | 20.8; 22-23; 22.4 | not reported | claimed (README) | [60] |
| PolyStrata | 1x RTX 5090 32 GB, Xeon Platinum 8470Q, 120 GB RAM | GSQ-RCO 3.0-bit (114 GB) | 59-66 | 820 (29K prompt) | claimed (project page) | [61] |
| Strata PR #1315 (closed) | 2x RTX 3060 12 GB + 2x RTX 5060 8 GB, 2x Xeon E5-2680 v4 (AVX2) | UD-IQ4_XS, 16K | 4.5 one card; 6.7 → 9.6 with the VRAM tier on four cards | 19.3 (one 3060) to 65.7 (four cards, 5,304 tokens) | measured by gopinath87607 | [6] |
| Strata-GLM53F | 2x Tesla V100 32 GB, 2x Xeon Gold 6240, 160 GB | UD-Q2_K_XL (2-bit) | 29 | 790 (16K) | claimed (branch README) | [62] |

## Strata

- Model families in the local checkout (= remote head): `FAMILIES` holds `qwen`, `swift`, `coder`, `unsloth`, `nvfp4`; `OWN_PATH_FAMILIES` holds `qwen36`; `--family` accepts exactly these [L7]
- `tests/core/gguf_geometry_test.cpp` lines 251-254 check that a file with `general.architecture = glm5next` is refused with "architecture is 'glm5next', this engine requires 'qwen4exp'" (commit 51329cff, 2026-10-13) [L8]; the only GLM text in the checkout outside `third_party` is this fixture [L9]
- Owner statements: #310 (2026-10-01) "Other MoE architectures (DeepSeek, GLM) aren't planned: the kernels and the pack format are built around this model"; #479 (2026-10-02) DeepSeek "not on the roadmap now; fine-tunes of the same model come first" [4][5]. Issue #1501 (request for GLM-5.3-Flash or DeepSeek V4 Flash) was closed on 2026-10-13 by the owner's sweep of issues older than three days, with no statement on GLM [10]. No other owner statement on GLM appears in the issue search [14]
- PR #1315 (glm5-next port, opened 2026-10-07): closed unmerged on 2026-10-12 by its author, who moved to Project Maya because it "has better prefill version and bit more support" [6]. It documents the model's router (sigmoid, bias for selection only, weights normalised by sum then × 2.5) and a 4.5 tok/s single-card decode bounded by about 7.5 GiB of dense reads per token at UD-IQ4_XS
- PR #1770 ("strata-glm" engine): closed 32 seconds after opening, unmerged [9]
- PRs #1420 and #1476 (apr3ndi5, drafts): port Maya's GLM engine behind `STRATA_ENABLE_GLM=ON` and `--glm-pack`, with VRAM/RAM/SSD tiers, two-GPU split and MTP; validated only with mock servers and CPU fixtures on Windows; "WSL, AMD/HIP and Intel remain rejected" [7][8]
- Issue #2067 (open): asks for GLM in mainline; a 2026-10-14 comment offers to merge the GLM engines of PolyStrata and Strata-GLM53F; no owner reply as of 2026-10-16 [11]. Issues #2186 and #1907 ask for a README pointer to forks that run other models; no reply [12][13]
- Conclusion for this workstation: the Strata recipe r13 does not extend to GLM-5.3-Flash; the GLM path that shares Strata's design is Project Maya

## Project Maya

- Repository: github.com/mw00/project-maya, MIT, created 2026-10-06, last push 2026-10-16 (commit 3650d0da); "Built on Strata ... rewritten for GLM-5.3-Flash", with ggml for quant formats and CPU dot products, exllamav3 for EXL3, beellama.cpp for the DFlash2 drafter [15]
- Models: Maya-S 96.47 GB and Maya-S24 94.70 GB (IQ2_XXS class, 2-bit), Maya-M 116.00 GB (IQ2_S gate/up, IQ3_XXS down: 2-bit class), Maya-L 156.32 GB (IQ3_S gate/up, IQ4_XS down, Q5_K down in the first and last four MoE layers, Q6_K attention, shared experts and dense layers), plus the vision encoder 1.14 GB [15][19][20][23]
- Quality claims by the Maya authors against the FP8 model: Maya-L 99.2% of zero-shot accuracy, KL 0.188, same top token 90.0%; Maya-M 97.9%, KL 0.291-0.329 [19][20]
- Placement: see the table above. The RAM tier must be driver page-locked memory, because the GPU reads it directly; memory locked only by the OS caused illegal memory accesses on Windows [22]
- Drafting: one GPU decodes without drafting (except Ryzen AI Max APUs); two or more GPUs draft with the MTP block, pipelined across the halves of the split; DFlash2 is optional and licensed CC BY-NC-ND 4.0 [15][16][21]
- Concurrency: `--parallel` up to 8 requests [15]
- Requirements: Linux x86-64 (AVX2 best), CUDA 12.x or 13 (Blackwell needs 12.8+), g++, Python 3.10+; "Not WSL2" [15]
- Single PRO 6000 reference (Maya-M, 2-bit): 8.77 GB of VRAM before the expert pool (dense 6.86 GB, state/KV 0.92 GB at 262,144 tokens with KV streaming), expert pool 85.51 GB with 10,567 of 12,096 experts, RAM tier 21.36 GB pinned, tiers warm in 17 s at 6.20 GB/s [21]

## KTransformers

- PR #2173 (merged 2026-08-26) and the tutorial: reads the official FP8 weights, "approximately 306 GiB", "Reserve at least 350 GB of available system memory"; AVX-512 FP8 CPU expert kernel; heterogeneous CPU-GPU experts; Layerwise Prefill; up to 1M context (examples validated at 501,025 tokens); text, images and one video per request; tool calling [24][25]
- Single-GPU launch: `--tp-size 1 --kt-method FP8 --kt-cpuinfer 64 --kt-threadpool-count 2 --kt-num-gpu-experts 0 --kt-gpu-prefill-token-threshold 2048 --chunked-prefill-size 2048 --cuda-graph-bs 1 2 4 --tool-call-parser glm47 --reasoning-parser glm45` [24]
- Platform of the v0.7.0.post4 release: "Linux x86_64, glibc 2.35+, Python 3.11 or 3.12, CUDA 12.8, Torch 2.9.1" [33]; this host's torch 2.14.1+cu130 stack would need a separate environment
- Install: `pip install "ktransformers[sglang]"` in a clean environment; early wheels were cp312 only and a stale FlashInfer JIT cache from another environment broke sampling (#2178, fixed 2026-08-29) [27]. Current: ktransformers 0.7.2 (2026-10-15), kt-kernel 0.7.2 (2026-10-14), wheels cp311 and cp312 [32]
- Supported GPUs: tutorial "SM89 and SM120"; PR "SM86, SM89 and SM120"; kt-kernel README "SM 80, 86, 89, 90" for the wheel [24][25][31]. A100 support for GLM is an open question (#2208) [28]
- RTX PRO 6000 report (#2183): 2x RTX PRO 6000 Max-Q (sm_120) with 256 GB RAM failed with OOM; maintainer: the runtime places the whole model in RAM, so 350 GB is needed [26]
- Open work relevant here: #2227 / kt-prefill-lend (GPU borrows decode-weight VRAM during prefill; GLM 163 → 327 tok/s at 38K on 2x 5070 Ti) [30][34]; #2244 (streamed FP8 GPU prefill for AVX2 hosts, full GLM-5.3 not Flash) [29]
- No WSL2 documentation or report was found

## FreeToken

- Checkpoint: RedHatAI/GLM-5.3-Flash-NVFP4, 197.88 GB [36][42]; L12
- PR #332 (merged 2026-09-01, `a2538a4`): 34 KDA + 11 DSA layers, mHC, k-pool indexer, clamped SwiGLU; hybrid CPU/GPU MoE with auto-sized expert cache; about 160 GiB of pinned NVFP4 banks, 192 GB recommended; CUDA graphs for decode; hybrid radix prefix cache with KDA snapshots every 64 tokens [38]
- Image input: PR #479; the ViT tower is streamed from pinned host banks under `--mm-encoder-weights host` [36]
- Open: GGUF serving PR #721 (2026-10-16), tensor-parallel PR #507, NVMe expert tier PR #337 [41]
- Under WSL2 on this host: 160 GiB of pinned banks exceeds the proven 63.3 GiB; if pinning fails, `--moe-cpu-layers auto` moves whole MoE layers to CPU decode [37]; L11

## llama.cpp

- PR #27773 (timkhronos; merged 2026-09-30): text and vision (`glm5v` encoder); KDA from the Kimi-K3 implementation, NoPE MLA, DSA k-pool indexer with the tail kept, mHC from DeepSeek V4, MoE with SwiGLU clamp; precision-sensitive tensors (about 1 GB) kept unquantized; MTP removed from the first PR [43]
- MTP: PR #29928 "feat: add GLM5Next MTP, optimize" merged 2026-10-07; PR #27917 still open [44][47]
- Open GLM issues besides #28282: #29950 (more VRAM after a commit in #27773), #30204 (mmproj with `draft-mtp` fails), #30093 (`draft-dflash` assert), #29010 (CPU-only output of '@' tokens) [47]
- Unsloth's guide still names the `unslothai/llama.cpp` fork, branch `glm5next/upstream`, and lists UD-Q3_K_XL 147.54 GB, UD-IQ4_XS 156.82 GB, UD-Q4_K_XL 199.71 GB, UD-Q5_K_XL 240.31 GB, UD-Q6_K_XL 291.83 GB [51]
- A claim in Strata #2067 (2026-10-12) that "mainline llama.cpp still has glm5next only in an unmerged PR" is wrong: #27773 merged on 2026-09-30 [11][44]

## ik_llama.cpp

- PR #2376 (merged 2026-09-14): KDA via `delta_net::build_layer_attn_kda`, NoPE absorbed MLA with `ggml_flash_attn_ext`, DSA k-pool indexer behind `--dsa`, mHC; CPU and CUDA builds; tested with `-ot exps=CPU`, `-sm layer`, `--fit`, f16 and q8_0 KV; wikitext perplexity 2.0428 (n_ctx 2048) by the author on dual EPYC + RTX PRO 6000 [48]
- Later: MTP PR #2548 and vision PR #2640 closed; issue #2684's reporter runs `--spec-type mtp:n_max=1` and `--mmproj` on `main` [49][50]
- Open: #2684 (VRAM growth per request), #2648 (possible numerical problem in the non-tensor-parallel MLA path) [49][50]

## ExLlamaV3 / TabbyAPI

- README lists "GLM 5.3-Flash" (`Glm5NextForConditionalGeneration`, multimodal) and CPU offloading with AVX2 and AVX-512 [52]
- turboderp/GLM-5.3-Flash-exl3: 2.05, 3.05, 4.05 bpw and self-calibrated 2.10, 2.60, 3.10 bpw; "Requires ExLlamaV3 v1.4.5" [56]; Maya lists 3.05 bpw at 125.3 GB and 4.05 bpw at 165.2 GB [15]
- Cache: v1.4.6 asserted "sparse DSA over a quantized MLA cache is not supported yet"; quantized cache since v1.4.8 (2026-09-07) [54]. Maintainer VRAM figures for 2.05 bpw on one GPU without offload at 256K: 87.7 GiB (v1.4.6, FP16 cache), 83.9 GiB (v1.4.8, FP16), 82.3 GiB (v1.4.8, K6/V6) [55]
- TabbyAPI-specific GLM notes were not checked

## fastllm

- GLM-5.3-Flash KDA, paged cache and NUMA decode pipelining are selected from the model architecture; ModelOpt NVFP4 experts use compact storage on single-device CUDA, `cudapp` and NUMA back ends [58]
- GGUF `glm5next` (Unsloth four-shard files) with the built-in NextN draft layer; `--mtp 3 --speculative_algorithm mtp` under TP [58]
- Example two-card placement: `--device cudapp=2 --moe_device '{"cuda:0":7,"cuda:1":4,"numa":34}'`; a 6-layers-per-card variant reached 23.48 / 23.22 GiB peak VRAM on two 24 GiB cards in a short test [58]
- No GLM decode measurement is published [59]

## Other projects

| Project | What it is | Relevance to this workstation | Source |
|---|---|---|---|
| PolyStrata (VecSzn) | Strata fork with a second engine (`strata-poly`) for Qwen3.6, Gemma 4, GLM-5.3-Flash and others; reads GGUF in place; layer split on Linux; a 2026-10-14 comment said the repository had disappeared on 2026-10-13, but the page was reachable and populated on 2026-10-16 | Single maintainer, availability unstable; GSQ-RCO 3.0-bit is its only GLM file that is neither 2-bit nor expert-pruned | [11][61] |
| Strata-GLM53F (lighttransport, branch `glm53f`) | GLM-only engine with CUDA, HIP and an experimental Vulkan runner; own Q23 repacks and expert pruning (REAP-224, REAP-50) | Its checkpoints are 2/3-bit mixes or expert-pruned; server path described as experimental, greedy only, no tool calls (claimed in #2067) | [11][62] |
| LvLLM | vLLM + `lk_moe`; GLM-5.3-Flash with MTP; TP2/TP4 scripts | Tensor parallel only; host RAM need for GLM not stated | [60] |
| vLLM, SGLang, TokenSpeed | Listed on the model card | GPU engines; covered by the datacenter-engine report | [2] |

## Placement arithmetic for this host (estimate)

Expert pool sizes start from the measured Maya-M log on a 96 GB RTX PRO 6000 Workstation Edition: 94.97 GB visible, 8.77 GB before the pool, 85.51 GB pool [21]. Maya-L's dense and attention weights use the same Q6_K format as Maya-M's [19][20], so the same pre-pool figure is assumed.

| Configuration | Expert pool | Share of Maya-L's 144.1 GB of routed experts in VRAM | Pinned RAM tier for the rest | Derivation |
|---|---|---|---|---|
| PRO 6000 alone, free | about 85.5 GB | about 59% | about 58.6 GB | 144.1 − 85.5 |
| PRO 6000 alone, 26 GiB held by another project | about 57.6 GB | about 40% | about 86.5 GB | 85.5 − 27.9 GB |
| PRO 6000 + PRO 5000 | about 89.0 + 65.6 = 154.6 GB | 100%, about 10 GB spare | none for routed experts | PRO 6000: 94.97 − 3.77 (55% of the 6.86 GB dense) − 1.0 (context, MTP, scratch, activations) − 0.5 (state/KV share) − 0.7 (Maya's default reserve); PRO 5000: 76.98 − 6.2 (in use now [L3]) − 3.09 (45% of dense) − 1.0 − 0.5 − 0.7 |

Expert-path ceilings from memory bandwidth when every routed expert is computed from host RAM (VRAM hit rate 0). CPU bandwidth 109 GB/s = 0.75 × 145 GB/s measured read; hybrid 146 GB/s = 0.88 × (109 + 56.7) GB/s; both factors are from the DeepSeek study. Attention, dense layers and GPU time are excluded.

| Expert format | Routed bytes per token | CPU only | CPU + PCIe hybrid |
|---|---|---|---|
| FP8 (KTransformers) | 8.46 GB | 12.9 tok/s | 17.3 tok/s |
| NVFP4 (FreeToken, fastllm) | 4.76 GB | 22.9 tok/s | 30.7 tok/s |
| Maya-L | 4.00 GB | 27.2 tok/s | 36.5 tok/s |

- KTransformers single-GPU (`--kt-num-gpu-experts 0`): the FP8 row applies, so decode stays at or below about 13 tok/s here, before any deferral of experts
- Maya-L on the pair: GPU-side bytes per token are 6.86 GB dense + 4.00 GB routed = 10.86 GB. The Maya-M run read 9.77 GB per token in 12.35 ms, which is 0.79 TB/s effective (44% of 1,792 GB/s). With a 55/45 split, 5.97 GB at 0.79 TB/s plus 4.89 GB at 0.59 TB/s (scaled by 1,344/1,792) gives 15.9 ms, or about 63 tok/s without drafting. The Maya-M run was on a 500 W card; the Max-Q card here is limited to 300 W, and its effective bandwidth was not measured
- Maya-L on the PRO 6000 alone: if the VRAM hit rate h is 0.75-0.85, GPU time is 12.5-13.0 ms and the misses ((1 − h) × 4.00 GB at 146 GB/s) add 4.1-6.8 ms if they do not overlap, giving about 52-58 tok/s. This holds only if a 58.6 GB RAM tier pins under WSL2; experts that do not fit are read from the virtual disk at 3.3-4.2 GB/s
- Layer-split traffic: 32 KiB per token per hop through host memory, one or two hops per token, about 75-160 us at the measured 74 us floor, about 1% of a 16 ms token or less

## Claims checked

| Claim | Finding | Source |
|---|---|---|
| Strata owner on DeepSeek, 2026-10-02: "not on the roadmap now" | Confirmed (#479); the GLM statement is earlier, #310 on 2026-10-01 | [4][5] |
| Strata #2067: llama.cpp `glm5next` only in an unmerged PR | Wrong: PR #27773 merged 2026-09-30 | [44] |
| Maya: "WSL2's driver pins only about 1 GB of RAM" | Contradicted on this host (46.84 GiB and 63.3 GiB pinned) | L11 |
| PolyStrata disappeared around 2026-10-13 | The page returned HTTP 200 with content on 2026-10-16 | [61] |
| KTransformers wheel GPU support | Tutorial says SM120; kt-kernel README says SM 80-90 only; the PR was measured on RTX 5090 (sm_120) | [24][25][31] |

## Open questions

1. WSL2 pinned-memory ceiling on this host above 63.3 GiB; Maya-L on the PRO 6000 alone needs about 58.6 GB, FreeToken about 160 GiB
2. Whether Maya's CUDA engine runs under WSL2 after the warning (no report exists), and whether its RAM tier allocation falls back cleanly when pinning fails
3. Whether the Windows WDDM page-lock cap near 90 GB per process (Maya #147) also applies to CUDA under WSL2
4. Effective memory bandwidth of the 300 W PRO 6000 Max-Q during MoE decode, against the 500 W Workstation Edition in the Maya and FreeToken measurements
5. Whether `can_device_access_peer` is also False for the PRO 6000 + PRO 5000 pair (tested only with the PRO 4000)
6. Whether llama.cpp #28282 still occurs on `master` with GPU-resident experts on sm_120
7. VRAM hit rate of Maya-L when 59% of its experts fit in VRAM; the only measured point is 98% at 87% coverage for Maya-M
8. KTransformers kt-kernel wheel status for sm_120 (README and tutorial disagree)

## Sources

All read on 2026-10-16. Read in full: `config.json`, the model card, the KTransformers GLM tutorial, Project Maya's README, `docs/SETTINGS.md` (searched), `docs/WINDOWS.md`, `bench/results/MAYA-L.md`, `bench/results/MAYA-M.md`, `maya.py` (searched), FreeToken `docs/models.md` and `docs/cli.md` (searched), fastllm `docs/glm5.md`, `docs/glm5_en.md` and `docs/benchmarks/glm5.md`, and the GitHub API JSON of Strata #310, #479, #1315, #1420, #1476, #1501, #1770, #2067, #2186, #1907, KTransformers #2173, #2183, #2227, #2244 and Maya #147, #172. Other GitHub and web pages were read through WebFetch summaries.

1. GLM-5.3-Flash `config.json` - https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json
2. GLM-5.3-Flash model card - https://huggingface.co/zai-org/GLM-5.3-Flash
3. Hugging Face API, GLM-5.3-Flash - https://huggingface.co/api/models/zai-org/GLM-5.3-Flash
4. Strata issue #310 - https://github.com/Niko1221/Strata/issues/310
5. Strata issue #479 - https://github.com/Niko1221/Strata/issues/479
6. Strata PR #1315 - https://github.com/Niko1221/Strata/pull/1315
7. Strata PR #1420 - https://github.com/Niko1221/Strata/pull/1420
8. Strata PR #1476 - https://github.com/Niko1221/Strata/pull/1476
9. Strata PR #1770 - https://github.com/Niko1221/Strata/pull/1770
10. Strata issue #1501 - https://github.com/Niko1221/Strata/issues/1501
11. Strata issue #2067 - https://github.com/Niko1221/Strata/issues/2067
12. Strata issue #2186 - https://github.com/Niko1221/Strata/issues/2186
13. Strata issue #1907 - https://github.com/Niko1221/Strata/issues/1907
14. Strata issue search (GLM, glm5, DeepSeek, Maya, PolyStrata) - https://api.github.com/search/issues?q=repo:Niko1221/Strata+GLM
15. Project Maya README - https://github.com/mw00/project-maya
16. Project Maya `docs/SETTINGS.md` - https://github.com/mw00/project-maya/blob/main/docs/SETTINGS.md
17. Project Maya `docs/WINDOWS.md` - https://github.com/mw00/project-maya/blob/main/docs/WINDOWS.md
18. Project Maya `maya.py` - https://github.com/mw00/project-maya/blob/main/maya.py
19. Project Maya `bench/results/MAYA-L.md` - https://github.com/mw00/project-maya/blob/main/bench/results/MAYA-L.md
20. Project Maya `bench/results/MAYA-M.md` - https://github.com/mw00/project-maya/blob/main/bench/results/MAYA-M.md
21. Project Maya issue #172, RTX PRO 6000 speed report - https://github.com/mw00/project-maya/issues/172
22. Project Maya issue #147, Windows page-locking cap - https://github.com/mw00/project-maya/issues/147
23. Maya GGUF repository (file sizes via API) - https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF
24. KTransformers GLM-5.3-Flash tutorial - https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/kt-kernel/GLM-5.3-Flash-Tutorial.md
25. KTransformers PR #2173 - https://github.com/kvcache-ai/ktransformers/pull/2173
26. KTransformers issue #2183 - https://github.com/kvcache-ai/ktransformers/issues/2183
27. KTransformers issue #2178 - https://github.com/kvcache-ai/ktransformers/issues/2178
28. KTransformers issue #2208 - https://github.com/kvcache-ai/ktransformers/issues/2208
29. KTransformers issue #2244 - https://github.com/kvcache-ai/ktransformers/issues/2244
30. KTransformers issue #2227 - https://github.com/kvcache-ai/ktransformers/issues/2227
31. kt-kernel README - https://github.com/kvcache-ai/ktransformers/tree/main/kt-kernel
32. PyPI ktransformers and kt-kernel - https://pypi.org/pypi/ktransformers/json, https://pypi.org/pypi/kt-kernel/json
33. KTransformers releases - https://github.com/kvcache-ai/ktransformers/releases
34. 05yuki kt-prefill-lend - https://github.com/05yuki/kt-prefill-lend
35. GLM-5.3-Flash discussion #38 (2x L40S, KTransformers) - https://huggingface.co/zai-org/GLM-5.3-Flash/discussions/38
36. FreeToken `docs/models.md` - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/models.md
37. FreeToken `docs/cli.md` - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/cli.md
38. FreeToken PR #332 - https://github.com/FlashML-org/FreeToken/pull/332
39. FreeToken issue #397 - https://github.com/FlashML-org/FreeToken/issues/397
40. FreeToken issue #611 - https://github.com/FlashML-org/FreeToken/issues/611
41. FreeToken GLM issue and PR search - https://api.github.com/search/issues?q=repo:FlashML-org/FreeToken+GLM-5.3
42. RedHatAI GLM-5.3-Flash-NVFP4 (file sizes via API) - https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4
43. llama.cpp PR #27773 - https://github.com/ggml-org/llama.cpp/pull/27773
44. llama.cpp PRs #27773 and #29928 merge state (API) - https://api.github.com/repos/ggml-org/llama.cpp/pulls/27773, https://api.github.com/repos/ggml-org/llama.cpp/pulls/29928
45. llama.cpp issue #28282 - https://github.com/ggml-org/llama.cpp/issues/28282
46. llama.cpp PR #30499 - https://github.com/ggml-org/llama.cpp/pull/30499
47. llama.cpp GLM issue and PR search - https://api.github.com/search/issues?q=repo:ggml-org/llama.cpp+glm5next
48. ik_llama.cpp PR #2376 - https://github.com/ikawrakow/ik_llama.cpp/pull/2376
49. ik_llama.cpp issue #2684 - https://github.com/ikawrakow/ik_llama.cpp/issues/2684
50. ik_llama.cpp GLM issue and PR search - https://api.github.com/search/issues?q=repo:ikawrakow/ik_llama.cpp+glm5next
51. Unsloth GLM-5.3-Flash guide - https://unsloth.ai/docs/models/glm-5.3-flash
52. ExLlamaV3 README - https://github.com/turboderp-org/exllamav3
53. ExLlamaV3 issue #333 - https://github.com/turboderp-org/exllamav3/issues/333
54. ExLlamaV3 issue #327 - https://github.com/turboderp-org/exllamav3/issues/327
55. ExLlamaV3 issue #348 - https://github.com/turboderp-org/exllamav3/issues/348
56. turboderp GLM-5.3-Flash-exl3 - https://huggingface.co/turboderp/GLM-5.3-Flash-exl3
57. fastllm README - https://github.com/ztxz16/fastllm
58. fastllm GLM-5 / GLM-5.3-Flash guide - https://github.com/ztxz16/fastllm/blob/master/docs/glm5.md
59. fastllm GLM benchmark - https://github.com/ztxz16/fastllm/blob/master/docs/benchmarks/glm5.md
60. LvLLM README - https://github.com/guqiong96/Lvllm
61. PolyStrata - https://github.com/VecSzn/PolyStrata
62. Strata-GLM53F - https://github.com/lighttransport/Strata/tree/glm53f

Local commands:

- L1: `grep -o -w -E 'avx512_bf16|avx512vbmi|avx512bw|avx512f|amx_tile' /proc/cpuinfo | sort | uniq -c`
- L2: `free -g`
- L3: `nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader`
- L4: `ldd --version | head -1`; `python3 --version`
- L5: `df -h /home/lab/.cache`
- L6: `git -C tmp/strata log -3 --format='%h %cd %s' --date=iso`; `curl -s 'https://api.github.com/repos/Niko1221/Strata/commits?per_page=3'`
- L7: `grep -n -E '^(FAMILIES|PREVIEW_FAMILIES|OWN_PATH_FAMILIES)\b' tmp/strata/setup.py`; `sed -n 370,470p tmp/strata/setup.py`; `sed -n 5705,5712p tmp/strata/setup.py`
- L8: `sed -n 235,265p tmp/strata/tests/core/gguf_geometry_test.cpp`; `git -C tmp/strata log -1 --format='%h %cd %s' --date=short -- tests/core/gguf_geometry_test.cpp`
- L9: `grep -rn -i -E '\bglm|zai-org|zhipu' --include='*.md' --include='*.py' --include='*.cpp' --include='*.h' --include='*.cu' --include='*.sh' tmp/strata | grep -v third_party`
- L10: `git -C vendor/<repo> log -1 --format='%h %cd' --date=short`; `grep -rl -i glm5next vendor/<repo>/src`
- L11: project recipes `docs/recipes/r13-qwen38-flash-next-strata.md` (Footprint and WSL pinning lines) and `docs/recipes/r11-qwen38-flash-next-freetoken.md` line 27
- L12: `curl -s "https://huggingface.co/api/models/<repo>?blobs=true"` with the file sizes summed per folder (zai-org/GLM-5.3-Flash, RedHatAI/GLM-5.3-Flash-NVFP4, peasantsmith/GLM-5.3-Flash-Maya-GGUF)

<!-- complete -->
