# GLM-5.3-Flash - published deployment recipes

Research step 02 of the GLM-5.3-Flash workflow, dated 2026-10-16. It collects the published recipes for running `zai-org/GLM-5.3-Flash` on local or workstation cards, marks which of them apply to this workstation (sm_120 cards under WSL2, RTX PRO 6000 96 GB + RTX PRO 5000 72 GB, no GPU peer-to-peer, 503 GB host RAM, AVX-512 without AMX), and compares the best applicable one with the recipes in `docs/recipes/`. Nothing was installed, no engine was started and no weights were downloaded. Web reads were limited to the Hugging Face API, model cards, `config.json`, GitHub pages and the GitHub API.

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published log or method), **estimate** (derived in this report; the arithmetic is shown). Source codes W1-W53 are web pages, all read on 2026-10-16; L1-L6 are local files and commands. Both lists are at the end.

## Summary

- Upstream Strata cannot run GLM-5.3-Flash. The local clone (v0.1.44.1, commit `296b59d2`, used by r13) contains no GLM code, the GLM pull request #1770 was closed unmerged on 2026-10-09, #1420 and #1476 are open drafts, and feature request #2067 has no reply from the owner [W25][W26][W27][L3]
- Three engines derived from Strata run the model: Project Maya (its own engine and its own GGUF quants, including the 3-bit-class Maya-L), the LightTransport fork branch `glm53f` (publishes only 2-bit-class "Q23" weights), and PolyStrata (its repository was reported removed around 2026-10-13) [W25][W28][W30]
- Four measurements exist on one RTX PRO 6000: Maya with Maya-M 81.0 tok/s (2-bit class, excluded), ExLlamaV3 at 2.05 bpw 93.65 tok/s (2-bit, excluded), FreeToken with the RedHatAI NVFP4 checkpoint 35 tok/s with about 160 GiB of pinned host memory, and KTransformers with the FP8 checkpoint 15.5 tok/s stock on a host with 685 GB/s of RAM bandwidth [W33][W36][W43][W46]
- No published recipe ran on a PRO 6000 + PRO 5000 pair, on any card under WSL2, or with a checkpoint of 3 bits or more held fully in VRAM on one 96 GB card
- Every 4-bit checkpoint (NVFP4 184-190 GiB, Unsloth UD-Q4_K_XL 186 GiB, ggml-org Q4_K 169 GiB) is larger than the pair's usable VRAM (139.6-165.3 GiB). The 3-bit-class checkpoints fit: Maya-L 145.6 GiB, UD-Q3_K_XL 137.4 GiB, GSQ-RCO 3.5-bit 127.7 GiB, EXL3 3.05 bpw 116.7 GiB, UD-IQ3_XXS 112.1 GiB [W34][W35][W52][L1]
- Every vLLM, SGLang and TokenSpeed recipe without CPU expert offload uses tensor parallelism on two to eight cards with at least 192 GB of VRAM; one of them requires GPU peer-to-peer. None applies here, and recipe r7 measured tensor parallelism without peer-to-peer on this host at about 0.5x one card [W4][W5][W6][W37][W38][W41][L5]
- Best applicable recipe: Project Maya with Maya-L as a layer split over the PRO 6000 and the PRO 5000. It needs the Star Colonel's confirmation for the PRO 5000, and Maya states "Not WSL2" because it assumes the WSL2 driver pins only about 1 GB, which Strata disproved on this host (46.84 GiB pinned). Single-user decode estimate: 64-89 tok/s. A recipe for it would extend r13 and r7
- Fallback on merged upstream code: llama.cpp (support merged 2026-09-30, in release b11528 and later) or ik_llama.cpp (support merged 2026-09-14, MTP merged 2026-09-28) with UD-Q3_K_XL or GSQ-RCO 3.5-bit as a layer split. No measurement of a fully resident two-card layout exists. A recipe would extend r7 and r9
- LM Studio and Ollama list GLM-5.3-Flash only as a cloud model; the AtomicChat guide (2026-08-28) predates llama.cpp support and names no local path [W47][W48][W49]

| Candidate on this workstation | Engine state on 2026-10-16 | Checkpoint (GiB) | Cards | Closest measurement elsewhere | Our recipe it extends |
|---|---|---|---|---|---|
| Project Maya + Maya-L, layer split | Released, MIT; README states "Not WSL2" | Maya-L (145.6) | PRO 6000 + PRO 5000 | 54.5 tok/s on 2x RTX 5880 Ada 45 GB (measured by @vjsyong) | r13, r7, r12 |
| llama.cpp or ik_llama.cpp, layer split | Merged upstream; MTP merged in ik_llama.cpp only | UD-Q3_K_XL (137.4) or GSQ-RCO 3.5-bit (127.7) | PRO 6000 + PRO 5000 | none for a fully resident layout | r7, r9, r5 |
| ExLlamaV3 (TabbyAPI), layer split | Released (1.4.5 or later) | EXL3 3.05 bpw (116.7) | PRO 6000 + PRO 5000 | 30.6 tok/s on RTX 5090 with 80% of the model in host RAM (measured by turboderp) | none (new engine here) |
| FreeToken, expert cache | Merged (#332) | RedHatAI NVFP4 (184.3) | PRO 6000 alone | 35 tok/s on RTX PRO 6000 96 GB (measured by the PR authors, OS not stated) | r11 |
| KTransformers, CPU experts | Released | official FP8 (305.8) | PRO 6000 alone | 15.5 tok/s stock on RTX PRO 6000 + 2x EPYC 9754 (measured by facedsid) | none |

## Model facts used

| Fact | Value | Source |
|---|---|---|
| Repository record | created 2026-08-25, last modified 2026-10-15, revision `46a050be`, MIT, not gated, 74 files, 321,323,031,390 parameters (F8_E4M3 314,396,639,232; BF16 6,926,096,640; F32 295,518), 328.37 GB = 305.81 GiB | W1, W51 |
| Architecture | `Glm5NextForConditionalGeneration`, `model_type` `glm5_next`, `transformers_version` 5.16.0 | W2 |
| Layers | 45: 34 `linear_attention` (KDA) and 11 `deepseek_sparse_attention`; `first_k_dense_replace` 3, so 42 MoE layers | W2 |
| Experts | 288 routed, 8 per token, 1 shared; `hidden_size` 4096, `moe_intermediate_size` 2048, so 25,165,824 parameters per expert | W2 |
| MTP | `num_nextn_predict_layers` 1; the MTP layer carries its own 288 experts (the NVFP4 routed-expert bytes equal 43.00 MoE layers of 288 experts) | W2; estimate from the header breakdown in W38 |
| Attention | MLA with `kv_lora_rank` 512, `qk_rope_head_dim` 0 (NoPE), `qk_nope_head_dim` 256; indexer `index_topk` 2048, `index_kpool` 4 | W2 |
| Context | `max_position_embeddings` 1,048,576 | W2 |
| Vision | 24-layer vision tower, hidden size 1024, patch 14, spatial merge 2 | W2 |
| Official precision | FP8 E4M3, 128x128 weight blocks, dynamic activations; 1,509 modules kept unconverted | W2 |
| Sampling | `generation_config.json`: temperature 1.0, top_p 0.95 | W2 |
| Reasoning control | `reasoning_effort` `low`, `high`, `max` (default `max`); `clear_thinking` defaults to false, set true for chat | W3 |
| Active parameters per token | 16.9B: 8.456B routed (8 x 42 x 25,165,824) plus 8.447B non-expert (attention 6.133B, shared experts 1.083B, dense MLP 0.505B, output head 0.634B, indexer 0.094B) | estimate from W2 and the safetensors-header breakdown in W38; the model card claims 18B [W3] |

## Checkpoints that matter for this workstation

Sizes are sums of the Hugging Face file listings (`curl -s "https://huggingface.co/api/models/<repo>/tree/<revision>?recursive=true"`, summing `size`) [W34][W35][W52], or the size the publisher states. The pair's usable VRAM is 165.3 GiB with the PRO 6000 free and 2 GiB reserved for the display on the PRO 5000, and 139.6 GiB when another project holds 26,336 MiB on the PRO 6000 [L1].

| Checkpoint | Format, expert precision | Size | Class | Engines | Fits pair VRAM |
|---|---|---:|---|---|---|
| `zai-org/GLM-5.3-Flash` | FP8 | 305.8 GiB | 8-bit | vLLM, SGLang, TokenSpeed, KTransformers | no; KTransformers keeps experts in RAM |
| `RedHatAI/GLM-5.3-Flash-NVFP4` | NVFP4 experts | 184.3 GiB | 4-bit | vLLM, FreeToken | no |
| `nvidia/GLM-5.3-Flash-NVFP4` / `RadixArk/...-NVFP4` | NVFP4 experts | 190.4 / 189.0 GiB | 4-bit | SGLang, vLLM | no |
| `local-inference-lab/GLM-5.3-Flash-NVFP4-4p67` | NVFP4 experts, MXFP8 attention | 174.75 GiB (stated) | 4-bit | patched vLLM | no |
| `unsloth/GLM-5.3-Flash-GGUF` UD-Q4_K_XL | GGUF | 186.0 GiB | 4-bit | llama.cpp, ik_llama.cpp | no |
| `ggml-org/GLM-5.3-Flash-GGUF` Q4_K | GGUF, all experts Q4_K; MTP sidecars Q8_0 8.65 GiB / Q4_0 4.61 GiB | 168.9 GiB | 4-bit | llama.cpp | no |
| `turboderp/GLM-5.3-Flash-exl3` 4.05bpw | EXL3 | 153.8 GiB | 4-bit | ExLlamaV3, Maya (experimental) | only with about 11 GiB left for context, buffers and CUDA contexts (estimate) |
| UD-IQ4_XS | GGUF | 146.1 GiB | 4-bit | llama.cpp, ik_llama.cpp | tight |
| `peasantsmith/GLM-5.3-Flash-Maya-GGUF` Maya-L | GGUF: gate/up IQ3_S, down IQ4_XS (Q5_K in 8 layers), rest Q6_K | 145.6 GiB | 3-bit | Project Maya | yes, nearly all; Maya keeps the rest in a RAM tier |
| UD-Q3_K_XL | GGUF | 137.4 GiB | 3-bit | llama.cpp, ik_llama.cpp | yes |
| `pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF` 3.5-bit | GGUF, 105 of 126 expert tensors Q3_K | 127.7 GiB (137.07 GB) | 3-bit | llama.cpp | yes |
| EXL3 sc_3.10bpw / 3.05bpw | EXL3 | 119.2 / 116.7 GiB | 3-bit | ExLlamaV3, Maya (3.05 only) | yes |
| UD-IQ3_XXS | GGUF | 112.1 GiB | 3-bit | llama.cpp, ik_llama.cpp | yes |

2-bit-class checkpoints exist and are excluded by the Star Colonel: Maya-S (89.8 GiB, IQ2_XXS), Maya-S24 (88.2 GiB), Maya-M and Maya-M-Derisked (108.0 GiB, gate/up IQ2_S), LightTransport Q23 (112.6 GiB, gate/up Q2_K) and its REAP-pruned variants, GSQ-RCO 3.0-bit (109.4 GiB, 108 of 126 expert tensors Q2_K), ggml-org Q2_K and Q2_K_S (gate/up Q2_K), Unsloth UD-Q2_K_XL, UD-IQ2_XXS and UD-IQ1_S/M, EXL3 2.05, sc_2.10 and sc_2.60 bpw [W13][W14][W29][W32][W35][W11].

## Recipes

### Model card and engine vendors

| Source | Engine and version | Checkpoint | Hardware | Command essentials | Numbers | Applies here |
|---|---|---|---|---|---|---|
| Model card [W3] | Lists SGLang, vLLM, TokenSpeed, Transformers, KTransformers, Unsloth | - | - | links only | none | - |
| vLLM recipe page, updated 2026-10-08 [W4] | "vLLM 0.29.0+", Docker until integration is public; FlashInfer 0.6.17 or newer (0.6.18 in Troubleshooting) | FP8 (306 GiB), BF16, `RedHatAI/GLM-5.3-Flash-NVFP4` ("requires NVIDIA Blackwell GPUs") | Hopper and newer, AMD gfx950, Ascend 950PR | `vllm serve zai-org/GLM-5.3-Flash --tensor-parallel-size 4 --kv-cache-dtype fp8 --speculative-config '{"method":"mtp","num_speculative_tokens":5}' --tool-call-parser glm47 --reasoning-parser glm47 --enable-auto-tool-choice` (one GB200 tray) | AMD KV pool sizes; GSM8K 31/32 for a KV offload check on 4x H200 | no: no sm_120 statement, no configuration below 4 datacenter GPUs |
| vLLM release notes [W50] | 0.30.0 (2026-09-22): GLM-5.3-Flash (#53906), EPLB, FlashKDA prefill; 0.31.0 (2026-10-05): "NoPE sparse MLA on the FlashInfer SM120 backend" (#55277), FlashKDA FP32 state (#58846), Quark MXFP4 (#56176) | - | - | - | - | the local vLLM 0.31.0 already registers `Glm5NextForConditionalGeneration`, declares `SupportsPP` and selects FlashKDA on compute capability 12 [L4]; no vLLM-format checkpoint of 165 GiB or less exists without pruning |
| SGLang cookbook [W5] | `lmsysorg/sglang:latest`; Z.ai-published image `lmsysorg/sglang:glm-5.3-flash` | FP8; NVFP4 RadixArk / nvidia; MXFP4 OneNexus (MI355X) | H100, H200, B200, B300, GB200, GB300, MI355X; no sm_120 or DGX Spark cell for this model | MTP `--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6`; DFlash2 `--speculative-draft-model-path incoai/GLM-5.3-Flash-DFlash2` (gated); parsers `glm45` / `glm47` | 8x B200 TP8: 244.27 aggregate tok/s at concurrency 1, measured by Z.ai with `SGLANG_SIMULATE_ACC_LEN=3` (simulated MTP acceptance) | no |
| TokenSpeed [W6] | `ts serve` | FP8 | TP8 + expert parallel | `--moe-backend flashinfer_trtllm --kv-cache-dtype fp8 --draft-model-path-use-base` (MTP, 2 steps, 3 draft tokens) | none | no |
| Transformers [W7] | contributed 2026-08-26; "does not include an MTP layer" | FP8 / BF16 | - | - | none | reference only |
| KTransformers tutorial [W8] | `pip install "ktransformers[sglang]"` (Python 3.11) | official FP8 read directly | "NVIDIA SM89 and SM120 GPUs"; AVX-512 FP8 CPU expert kernel; at least 350 GB of free system memory | single-GPU command below; validated context 501,025 tokens | none in the tutorial | yes, see KTransformers below |
| Z.ai documentation [W10] | "a dedicated inference engine ... on top of SGLang" (Z.ai's service) | - | - | - | sampling temperature 1, top_p 0.95, `reasoning_effort` max; 1M context; 128K maximum output | no local recipe |

The KTransformers single-GPU launch, verbatim from W8:

```bash
MODEL_PATH=/path/to/GLM-5.3-flash

CUDA_VISIBLE_DEVICES=0 \
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --kt-weight-path "$MODEL_PATH" \
  --served-model-name GLM-5.3-flash \
  --host 0.0.0.0 \
  --tp-size 1 \
  --context-length 501025 \
  --mem-fraction-static 0.65 \
  --chunked-prefill-size 2048 \
  --kt-method FP8 \
  --kt-cpuinfer 64 \
  --kt-threadpool-count 2 \
  --kt-num-gpu-experts 0 \
  --kt-gpu-prefill-token-threshold 2048 \
  --cuda-graph-bs 1 2 4 \
  --limit-mm-data-per-request '{"image":8,"video":1}' \
  --mm-process-config '{"image":{"max_pixels":1254400}}' \
  --tool-call-parser glm47 \
  --reasoning-parser glm45
```

- Layerwise prefill sets the resident GPU expert count to zero for this model, so `--kt-num-gpu-experts` has no effect while it is on [W8]
- The `FP8` CPU method needs AVX512F, AVX512BW, AVX512_BF16 and AVX512_VBMI and names "AMD Zen 4+" [W9]; this host's Threadripper PRO 7975WX reports all four flags (`02-hybrid-engines.md`, workstation facts table) [L6]

### Strata and engines derived from it

The relayed request asked to check Strata. Upstream Strata has no GLM-5.3-Flash path; three derived engines have one.

| Engine | State on 2026-10-16 | Weights it runs | GPUs | Measured | Source |
|---|---|---|---|---|---|
| Strata (Niko1221), v0.1.44.1 | No GLM code; #1770 ("strata-glm" engine) closed unmerged 2026-10-09 by its author with no comment; #1420 (port of Project Maya, "draft pending CUDA compilation") and #1476 open; issue #2067 asks for mainline support, two community comments, no owner reply | - | - | - | W25, W26, W27, L3 |
| LightTransport fork, branch `glm53f` | Active; open issues #1-#5 on 2026-10-15 for quality, multi-GPU, single-GPU and Vulkan work | Q23: Unsloth UD-Q2_K_XL base with routed experts requantized to Q2_K gate/up and Q3_K down (120.9 GB), REAP-224 (95.5 GB), REAP-50 (63.2 GB) | one CUDA or HIP card, or a CUDA primary plus an expert worker on a second card of any vendor | RTX 5060 Ti 16 GB (sm_120, built with `-DCMAKE_CUDA_ARCHITECTURES=120`) + 128 GB DDR4: full Q23 23.1 tok/s, REAP-224 29.0-31.6; RTX 5060 Ti + RX 9070 XT: 40-44 (fails its HumanEval floor); measured by the fork authors | W28, W29 |
| PolyStrata | Repository and releases reported removed around 2026-10-13 | - | - | - | W25 |
| Project Maya (mw00), MIT | Released; 945 stars; README rows up to v1.1.13; Strata contributor merbanan linked it in #2067 | Maya-S, S24, M, M-Derisked, L; EXL3 3.05 / 4.05 bpw (experimental) | 1-16 NVIDIA GPUs (compute capability 7.0+), layer split; AMD experimental | table below | W30-W34 |

Only Maya offers a 3-bit-class checkpoint (Maya-L), so it is the only Strata-family engine that this workstation can use under the 2-bit exclusion.

Project Maya facts:

- Expert placement: the most used experts in VRAM, the next in a pinned RAM tier, the rest read from the SSD; experts move between tiers during use; `--calibrate` tunes the CPU and PCIe split in 10-15 minutes [W30]
- Several GPUs split the model's layers (`--gpus 0,1,2,3`); `STRATA_GLM_SPLIT=auto` searches the split by each card's free VRAM on 2-4 GPUs [W31]
- RAM tier: by default the engine pins all free RAM except about 6 GB; `STRATA_GLM_RAM_GB` sets a fixed tier size and `STRATA_GLM_RAM_HEADROOM_GB` the free remainder [W30][W31]
- Requirements: Linux x86-64, CUDA 12.x (CUDA 13 works for RTX 20 and newer), "Blackwell 12.8 or newer", g++, Python 3.10+; Windows 10/11 experimental; "Not WSL2: WSL2's GPU driver pins only about 1 GB of RAM, and Maya pins tens of GB" [W30][W31]
- APIs: OpenAI-compatible `/v1` and Anthropic `/v1/messages` (Claude Code with `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`); thinking levels Off, Low, High (default), Max; up to 8 parallel requests [W30]
- Drafting: the model's MTP block by default; `--draft dflash2` downloads a 0.7 GB drafter licensed CC BY-NC-ND 4.0 (non-commercial) [W31]
- Setup options used by a recipe: `--model Maya-L`, `--gpus`, `--context` (documented values 8192, 32768, 65536, 131072), `--vram-reserve-mib` (default 700), `--models-dir`, `--port`, `--env KEY=VALUE`, `--download-model`, `--yes` [W31]
- Maya-L quality: KL divergence 0.188 against the FP8 model, same top token 90.0%, zero-shot average 81.8 against FP8 82.5 (99.2%); measured by the Maya maintainer on 8 held-out texts and 400 questions per task [W32]

Project Maya measurements (README table; each row measured by the named user with `./maya.sh --bench`, decode of a short answer, prefill of an 8K-token prompt) [W30]:

| Machine | Model | Decode tok/s | Prefill tok/s | Reporter |
|---|---|---:|---:|---|
| RTX PRO 6000 Blackwell 96 GB, Ryzen 7 9800X3D, 61 GB RAM | Maya-M (2-bit, excluded), 256K context | 81.0 | 3,102 | @yundddd (v1.1.7, #172) |
| 2x RTX 5880 Ada 45 GB, Xeon Gold 5420+, 393 GB RAM | Maya-L, 256K context | 54.5 | 1,401 | @vjsyong (v1.1.4, #149) |
| 4x Tesla V100 32 GB, 24 cores, 100 GiB RAM limit | Maya-L, 32K context | 48.3 | 499 | @areslp (v1.1.3, #130) |
| 2x RTX 3090 24 GB (250 W), EPYC 7452, 256 GB RAM | Maya-L, 128K context | 30.2 | 801 | @orochifj (v1.1.4, #165) |
| RTX 3090 Ti 24 GB, EPYC 7302P, 240 GB RAM | Maya-L, 32K context | 18.2 | 791 | @Jw88888 (v1.1.7, #177) |
| RTX 4090 24 GB, Ryzen 9 9950X3D, 192 GB DDR5, Windows 11 | Maya-L, 128K context | 16.4 | 1,371 | @npc97 (v1.0.24, #63) |
| RTX PRO 4000 Blackwell 24 GB, Core i9-13900K, 128 GB DDR5 | Maya-S24 (2-bit, excluded) | 24.7 | 1,146 | @morrisfamily (v1.1.7, #174) |

The RTX PRO 6000 report in detail (issue #172) [W33]: Workstation Edition at a 500 W limit (this host's card is the 300 W Max-Q), native Linux 7.0 inside Docker, driver 595.99.02, engine built for arch 120, Maya v1.1.7; decode 80.7 and 81.0 tok/s over two runs of three 256-token greedy answers; VRAM expert hit rate 97.97-98.69%; expert pool 85.51 GB with 10,567 slots; RAM tier 21.36 GB pinned; MTP not active on one GPU; the DFlash2 calibration measured 67.1 against 79.3 tok/s and kept the MTP-free path.

### llama.cpp family

| Item | Fact | Source |
|---|---|---|
| Mainline support | PR #27773 (timkhronos) merged 2026-09-30, merge commit `649dcb10`: KDA reuses the Kimi-K3 path, NoPE-only MLA, mHC shared with DeepSeek-V4, pooled DSA indexer, vision as `glm5v`; precision-sensitive tensors (about 1 GB) kept unquantized | W16 |
| Release | b11528 (2026-10-09) contains the merge commit (GitHub compare API: `ahead_by` 249, `behind_by` 0); the earliest tag was not determined | W21 |
| Local build | `vendor/llama.cpp` at `4fc4ec5` (2026-07-01) predates the merge | L2 |
| Limitations | MTP is PR #27917, open; several sequences need `--kv-unified` | W16, W17 |
| Unsloth PR #27754 | closed unmerged on 2026-10-01; Unsloth's guide still builds its fork branch `glm5next/upstream` (unslothai/llama.cpp PR #61) | W17, W11 |
| sm_120 defect | #28282 (open): `CUDA error: an illegal memory access` during long prefill with `-ub 2048` on RTX 5090 + 2x RTX PRO 5000 Blackwell (native Linux, CUDA 13.0, built from #27754); `-ub 512` and `-ub 128` work; a 2026-10-07 comment reports master `5e03bdd87` finishing `-ub 2048` prefills on 2x RTX 5090 with experts on the CPU | W18 |
| Memory defect | #29950 (open): after commit `c2ed485` a 307,200-token context at `-ub 8192` no longer fits a 32 GB RTX 5090 (a 22,408.74 MiB prompt buffer allocation fails) | W19 |
| Other open defects | #30093 `--spec-type draft-dflash` aborts on the first request; #30204 mmproj with `--spec-type draft-mtp` fails every image request; #30499 tensor split mode for GLM-5.3 open | W20 |
| Speed report in #27773 | RTX 4090 + 128 GB DDR5, IQ3_S, 256K context: about 9 tok/s decode at the start, about 6 by 128K; prefill about 300 tok/s (measured by Sciguy429) | W16 |

Unsloth GGUF (guide W11, card W12). Build: `git clone --branch glm5next/upstream https://github.com/unslothai/llama.cpp`, `cmake llama.cpp -B llama.cpp/build -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON`. Run: `./llama.cpp/llama-cli --model unsloth/GLM-5.3-Flash-GGUF/UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf --temp 1.0 --top-p 0.95 --chat-template-kwargs '{"reasoning_effort":"max"}'`. The guide gives no `-ngl`, `-ot`, `--n-cpu-moe` or MTP flags for llama-server. Speed rows in the guide name 1x B200 with UD-IQ1_S (tg32 62.79 tok/s) and an MTP table without hardware; both are claims for this report. KL table rows for the 3- and 4-bit quants (measured by Unsloth against the full model):

| Quant | Size (GB) | Top-1 agreement | Mean KLD |
|---|---:|---:|---:|
| UD-IQ3_XXS | 120.37 | 81.63% | 0.284 |
| UD-Q3_K_XL | 147.54 | 86.25% | 0.160 |
| UD-IQ4_XS | 156.82 | 88.18% | 0.117 |
| UD-Q4_K_XL | 199.71 | 92.22% | 0.049 |

GSQ-RCO GGUF (pfeifferj, W14). Runtime: llama.cpp at `de25343596a2c924ba62d35b126e811be0d38a49` with the repository's `native-f32-mmf.patch`, `cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release`, then:

```bash
NVIDIA_TF32_OVERRIDE=0 GGML_CUDA_MMF_F32_DISABLE=1 ./build/bin/llama-server \
  -m GLM-5.3-Flash-GSQ-RCO-3.5bit.gguf \
  --mmproj GLM-5.3-Flash-mmproj-BF16.gguf \
  -ngl all -c 16384 -np 4 --kv-unified --load-mode none --lazy-mode off -fa off --jinja
```

The 3.5-bit file scored MMLU-Pro 60.55% against 61.95% for a Q8_0 reference (2,000 questions, no reasoning) and perplexity +4.49% (approximate KL 0.071); measured by the publisher, hardware described only as "three-gpu". No speed is published.

ggml-org GGUF (W13): `llama serve -hf ggml-org/GLM-5.3-Flash-GGUF`; Q4_K, Q2_K and Q2_K_S plus MTP sidecars (Q8_0, Q4_0) and a Q8_0 mmproj; non-expert tensors Q8_0.

neurall fork (W15, W46 discussion #58): adds a VRAM-filling expert cache to llama.cpp (built on the open PR #27861). Measured by the author on 2x RTX 3090 + Ryzen 7 3700X + 125 GB DDR4 with the GSQ-RCO 3.0-bit file (2-bit class): 13.8 → 21.5 tok/s decode for a 1,500-token reply. The cache helps only when the model is larger than the VRAM; on this workstation a 3-bit checkpoint fits the pair.

ik_llama.cpp:

| Item | Fact | Source |
|---|---|---|
| Support | PR #2376 merged 2026-09-14 (`42a9a2f`): KDA, NoPE absorbed MLA with flash attention, DSA k-pool indexer, mHC; text only | W22 |
| MTP | PR #2548 merged 2026-09-28 (`d741de5`): `--spec-type 'mtp:n_max=3,p_min=0.0'`; +19.97% average decode, 61.48% acceptance with IQ4_XS on two CUDA GPUs and experts on the CPU (measured by SamuelOliveirads) | W23 |
| Vision | PR #2640 (`mtmd` vision support) closed; its merge state was not checked | W20 |
| Speed reports | 3x RTX 3090 + DDR4, UD-IQ3_XXS: 14.57 tok/s decode; 1x RTX 3090 + EPYC Milan, UD-IQ4_XS: 6.14 tok/s; the PR author ran an RTX PRO 6000 with dual EPYC and `-ot exps=CPU` (numbers only in images) | W22 |
| Open defect | #2684: CUDA memory grows 2.8-7.3 MiB per request in llama-server (A100, native Linux); CUDA graphs explain about 60%; no fix | W24 |
| Local build | `vendor/ik_llama.cpp` at `84f7631` (2026-07-02) predates support | L2 |

The DeepSeek V4.1 research found ik_llama.cpp issue #2519 (NaN logits on sm_120 with MXFP4 routed experts); the GLM GGUFs above use K and IQ quants, so that defect is not known to apply.

CPU-only recipe (HF discussion #60, W46): 2x Xeon Gold 6530 with AMX, 1 TB DDR5 (about 530 GB/s), Q8_0 GGUF, llama.cpp `fc9ce6b` plus about 45 patches, `llama-server -t 64 -b 2048 -ub 2048 --spec-type draft-mtp --spec-draft-n-max 2`: 20-21 tok/s, 25.7 with MTP (measured by goldvet). It needs AMX and about 3.5x this host's RAM bandwidth.

### ExLlamaV3

| Item | Fact | Source |
|---|---|---|
| Quants | turboderp: 2.05, 3.05, 4.05 bpw and self-calibrated 2.10, 2.60, 3.10 bpw; "Requires ExLlamaV3 v1.4.5 (or `dev` branch)" | W35 |
| 1.5.0 (2026-09-13) | RTX PRO 6000, 2.05 bpw (2-bit, excluded): 4K prefill 3,938 tok/s, decode 93.65 tok/s; RTX 5090 (Gen5 x8) + Threadripper 7960X, 3.05 bpw with 80% of the model in a pinned host arena: prefill 1,056, decode 30.61; measured by turboderp | W36 |
| Pinned arena | "Experimental zero-copy pinned arena mode for CPU offload (Linux only for now)" in 1.5.0; 1.5.1 "Fix EXL3_MOE_PINNED_ARENA on Windows and Conda" | W36 |
| Parallelism | 1.5.1 (2026-09-20): tensor-parallel support for GLM5.3; 1.6.2 (2026-10-14): DFlash2 drafters with tensor-parallel models, lower VRAM overhead for KDA/MLA layers | W36 |
| TabbyAPI | no GLM-5.3-Flash speed number found | W53 |

### FreeToken

| Item | Fact | Source |
|---|---|---|
| Support | PR #332 merged 2026-09-01 (RedHatAI and LibertAIDAI NVFP4 checkpoints, text only); image input #479 merged 2026-09-15; `docs/models.md` lists `RedHatAI/GLM-5.3-Flash-NVFP4` | W42, W43, W44 |
| Command in the PR | `ft serve --model RedHatAI/GLM-5.3-Flash-NVFP4 --moe-backend hybrid --moe-cache-auto --max-running-requests 1 --cuda-graph-max-bs 1` | W43 |
| Numbers in the PR | RTX PRO 6000 Blackwell 96 GB, batch 1, AIME25 prompt, 512 decode steps after one warm-up request: 35 tok/s with the auto-sized expert cache, 23 tok/s with a 32 GB cache; about 160 GiB of pinned NVFP4 expert banks, 192 GB of RAM recommended; OS not stated | W43 |
| Open work | #507 tensor parallelism, #721 GGUF checkpoints (opened 2026-10-16) | W44 |
| Open defects | #397: RTX 5090 + 256 GB fails at scheduler start with "cache budget too small" (about 7.69 GiB needed); #611: CUDA OOM during load on an RTX 5070 Ti 16 GB (sm_120); no maintainer replies | W44 |
| DGX Spark | SparkLab FTW artifact (172.03 GiB): 4.98 tok/s decode, 7.44% expert miss rate, experts read from NVMe; measured by OakMind AI | W45 |

FreeToken runs on one GPU only, as in the DeepSeek V4.1 research [L6].

### KTransformers community measurements

| Hardware | Configuration | Decode, 1 stream | Prefill | Reporter |
|---|---|---:|---:|---|
| 1x RTX PRO 6000 Workstation (sm_120, driver 595.84) + 2x EPYC 9754, 1.5 TB DDR5-4800 (STREAM 685 GB/s), Linux 6.8 | kt-kernel 0.7.0.post1 AVX512-BF16 build, sglang-kt, FP8 | 15.5 tok/s stock; 25.2 (2026-09-09) and 29.9 (2026-09-12) with the reporter's engine changes, not stated as published | 8K: 546 tok/s stock, 1,219 modified | facedsid, HF discussion #40 [W46] |
| 2x L40S (sm_89) + EPYC 9845, 768 GB DDR5-5200 | TP2, `--kt-method FP8`, `--kt-max-deferred-experts-per-token 4`, context 524K | 18.3 tok/s (15.6 without deferred experts); 44.2 on 2026-10-10 with unpublished changes | about 900 tok/s | goldvet, HF discussion #38 [W46] |

To run on sm_120 the first reporter needed "torch fallback for the DSA indexer top-k, DeepGEMM JIT disabled" [W46]; the tutorial (W8) now states SM120 support.

### Multi-GPU vLLM and SGLang community recipes

All of these need more VRAM than the pair has; some also need peer-to-peer.

| Recipe | Engine | Checkpoint | Hardware and host | Single-request decode | Why it does not apply |
|---|---|---|---|---:|---|
| 1austinanderson/aa-glm53-flash-rtx-pro-6000 [W38] | vLLM image `cstechdev/vllm:glm53-flash-nope-sm120-cu130-20260826-r1` (NoPE sparse-MLA fix for SM120, FlashInfer 0.6.17) plus overlays; TP2 with `NCCL_P2P_DISABLE=1 --disable-custom-all-reduce` | NVFP4-4p67 (174.75 GiB) | 2x RTX PRO 6000 Workstation, PCIe Gen5, no NVLink, driver 595.84, 177 GB host, Docker | 107 tok/s without speculation; about 150-160 with DFlash2 (measured by the author) | 192 GB of VRAM |
| HelixML TP2 [W41] | SGLang SM120 build pinned by digest | `ormandj/GLM-5.3-Flash-W4A16-NVFP4-K32-Experts-FP8-WO` | 2x RTX PRO 6000 Server Edition per replica | 153.5 aggregate / 164.8 median per stream at concurrency 1, EAGLE 5/1/6 (measured by HelixML) | 192 GB of VRAM; the vLLM image they tried failed on this card |
| samuelcardillo/glm-5.3-flash-2x-rtx-pro-6000-blackwell [W37] | tpurtell v0.6 vLLM runtime image; TP2 + EP2 + DCP2 | `wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3-v1` (127.30 GiB) + DFlash2 K5 | 1x RTX PRO 6000 Max-Q + 1x Workstation Edition, Linux 6.17, driver 590.48.01, Docker | 179.50 tok/s with DFlash2 (measured by the author) | requires "CUDA P2P read access"; DFlash2 is non-commercial |
| 0xSero/glm-5.3-flash-4x-rtx-pro-6000 [W39] | Local Inference Lab R35, vLLM 0.26.1rc0 | `local-inference-lab/GLM-5.3-Flash-NVFP4` | 4x RTX PRO 6000 at 275 W, Docker | 404.1 tok/s on structured-number generation (measured by the author) | 384 GB of VRAM |
| chriswritescode-dev/glm-5.3-flash-sm120 [W40] | overlay on `vllm/vllm-openai:glm53-flash`; `--kv-cache-dtype fp8` mandatory on SM120 | - | 4x RTX PRO 6000, CUDA 13.0 | 111-123 tok/s (claimed in HF discussion #19) | 384 GB of VRAM |

HF discussion #19 [W46] records the day-0 vLLM failure on RTX PRO 6000 (`pe_dim must be 64 for fp8_ds_mla` with `FLASHINFER_MLA_SPARSE_SM120`); vLLM 0.31.0 lists NoPE sparse MLA on that backend (#55277) [W50]. Whether 0.31.0 removes the failure was not tested.

### Desktop applications and guides

- LM Studio lists GLM-5.3-Flash as "a Cloud model in LM Studio Bionic" with no download [W48]
- Ollama has only the tag `glm-5.3-flash:cloud` [W47]
- AtomicChat's guide ("Last updated: August 28, 2026") states that mainline llama.cpp could not load the model then and that Atomic Chat, LM Studio and Ollama were waiting for upstream support; no speed numbers [W49]
- Unsloth Desktop runs the Unsloth GGUFs and "automatically offloads to RAM and detects multiGPU setups" [W11]
- r/LocalLLaMA: the search tool returned no thread for GLM-5.3-Flash; Strata issue #2067 cites a "Project Maya" thread on that forum, and HF discussion #58 is a cross-post of the neurall fork announcement [W25][W46]

## Applicability to this workstation

| Recipe | sm_120 evidence | WSL2 evidence | Lacking here | Checkpoint class | Verdict |
|---|---|---|---|---|---|
| Project Maya + Maya-L, layer split | engine built for arch 120 and measured on RTX PRO 6000 (#172) | README: "Not WSL2" (pin limit about 1 GB); on this host Strata pinned 46.84 GiB in one allocation (r13) | nothing in hardware; PRO 5000 needs confirmation | 3-bit | applicable, untested under WSL2 |
| llama.cpp mainline, layer split | master ran on 2x RTX 5090 (#28282 comment); the #27754 build ran on RTX 5090 + 2x RTX PRO 5000 Blackwell; open sm_120 defect #28282 with `-ub 512` workaround | none found | nothing | 3-bit (UD-Q3_K_XL, GSQ-RCO 3.5-bit, UD-IQ3_XXS) | applicable |
| ik_llama.cpp, layer split | PR author ran an RTX PRO 6000 | none found | nothing | 3-bit | applicable; MTP available |
| ExLlamaV3 / TabbyAPI, layer split | measured on RTX PRO 6000 and RTX 5090 | Windows and Conda fix for the pinned arena in 1.5.1; WSL2 not mentioned | nothing (layer split needs no peer-to-peer) | 3-bit (3.05, sc_3.10) | applicable, no layer-split measurement |
| FreeToken NVFP4, one card | RTX PRO 6000 in the PR | none for GLM; FreeToken caps its WSL2 pin budget at 40% of RAM (about 201 GiB here) and offers `--moe-cpu-layers auto` | about 160 GiB of pinned host memory, unproven above 63.3 GiB here | 4-bit | applicable if WSL2 pins about 160 GiB |
| KTransformers FP8, one card | tutorial names SM120; reporter needed sm_120 fallbacks in September | none found; the community KTransformers build in the DeepSeek V4.1 research ran only on native Linux | RAM bandwidth (136-150 GB/s here against 685 GB/s in the report) | 8-bit | applicable, slow (estimate below) |
| vLLM / SGLang TP2 recipes | measured on RTX PRO 6000 pairs | none | 192 GB of VRAM; peer-to-peer for the EXL3 TP2 recipe; native Linux with Docker | 4-bit, or 3-bit EXL3 | not applicable |
| 4x RTX PRO 6000 recipes | measured | none | 384 GB of VRAM | 4-bit | not applicable |
| CPU-only AMX llama.cpp | - | - | AMX, about 530 GB/s of RAM bandwidth | 8-bit | not applicable |
| DGX Spark recipes (SparkLab FTW, NVFP4-Spark, EXL3-Spark) | GB10 (sm_121) | - | unified memory | 4-bit or pruned | not applicable |
| LightTransport `glm53f` | RTX 5060 Ti (sm_120) | none | nothing | 2-bit only | excluded |
| Maya-S/S24/M, EXL3 2.05, GSQ-RCO 3.0-bit, Unsloth 1-2-bit, ggml-org Q2_K | - | - | - | 2-bit | excluded |

## Comparison with this workstation's recipes

| Our recipe | Model, engine, card | Measured here, single-user decode | GLM-5.3-Flash counterpart | Relation |
|---|---|---:|---|---|
| r13 | Qwen3.8-Flash-Next IQ3_S, Strata, PRO 6000 | 187.1 tok/s (bench), 180.9 (agent session) | Project Maya + Maya-L | extended by a Maya recipe: Strata-derived engine, one setup script, MTP draft, OpenAI and Anthropic APIs; upstream Strata itself cannot load GLM |
| r7 | Mistral Large Q6_K 100.6 GB, llama.cpp layer split PRO 6000 + PRO 4000 | 11.2 tok/s | Maya split (`STRATA_GLM_SPLIT=auto`), llama.cpp `--split-mode layer -ts`, ExLlamaV3 split | extended: a new card pair (PRO 5000 in place of PRO 4000) and the first MoE model in r7; r7's rule against tensor and expert parallelism without peer-to-peer excludes every TP2 recipe above |
| r11 | Qwen3.8-Flash-Next NVFP4, FreeToken, PRO 6000 | 87.2 tok/s | FreeToken + RedHatAI NVFP4 on the PRO 6000 | extended with the same `ft serve` flags; needs about 160 GiB pinned against 63.3 GiB proven |
| r10 | Qwen3.8-Flash-Next NVFP4, vLLM 0.31.0, PRO 6000 | 89.3 tok/s (E30 median), 101.6 (one smoke run) | vLLM 0.31.0 already contains `glm5next` with pipeline-parallel support [L4] | not extended: no vLLM-format checkpoint fits 165 GiB without pruning; r7's PP-2 pattern would apply if one appears |
| r6 | gpt-oss-120b, llama.cpp, one card | 242 tok/s | llama.cpp on the PRO 6000 alone with `--n-cpu-moe` | extended only as a single-card fallback; r6's rule (keep VRAM at or below about 90%) applies |
| r9, r5 | llama.cpp source build and llama-server | - | llama.cpp b11528 or later | extended: the local build predates GLM support [L2] |
| r12 | Claude Code launcher | - | Maya, FreeToken and llama-server endpoints | extended: the model's effort levels are `low`, `high`, `max`, not Qwen's `xhigh` [W3]; Maya's server takes `/v1/messages` [W30] |

How the r13 setup maps to Maya (flags from W31; r13 flags from L5):

| r13 (Strata) | Maya equivalent |
|---|---|
| `./setup.sh --yes --family qwen --model IQ3_S` | `./setup.sh --yes --model Maya-L` (plus `--download-model`) |
| `--gpu 1` | `--gpus <PRO 6000>,<PRO 5000>`; the index order Maya uses was not checked against `CUDA_DEVICE_ORDER=PCI_BUS_ID` |
| `--port 8012` | `--port N` |
| `--context 262144` | `--context N` (documented values up to 131072; issue #172 ran 262144) |
| `--data-dir` | `--models-dir DIR` |
| `--spec 4 --mtp ...` | `--draft mtp` (default) |
| pinned expert arena, 46.84 GiB | RAM tier, size set by `--env STRATA_GLM_RAM_GB=<GB>` |

Decode estimate for Maya-L on the PRO 6000 + PRO 5000 layer split (estimate; the arithmetic follows):

| Step | Value | Derivation |
|---|---:|---|
| Bytes per token, Maya-L | 10.93 GB | routed: 8 experts x (34 layers x 11.665 MB + 8 layers x 12.976 MB) = 4.00 GB, with gate/up IQ3_S (3.4375 bpw) and down IQ4_XS (4.25 bpw, Q5_K 5.5 bpw in 8 layers); non-expert: 8.447B parameters x 6.5625/8 (Q6_K) = 6.93 GB |
| Bytes per token, Maya-M | 9.80 GB | routed with gate/up IQ2_S (2.5 bpw), down IQ3_XXS (3.0625 bpw, IQ3_S in 8 layers) = 2.87 GB, plus the same 6.93 GB |
| Efficiency, Maya-M on one RTX PRO 6000 | 0.443 | measured 81.0 tok/s against 1,792 GB/s / 9.80 GB = 182.9 tok/s |
| Efficiency, Maya-L on 2x RTX 5880 Ada | 0.621 | measured 54.5 tok/s against 960 GB/s (third-party specification, W53) / 10.93 GB = 87.8 tok/s; part of that model was in RAM |
| Layer share on the PRO 6000 | 0.584 | split by usable VRAM, 94 : 67 GiB |
| Time per token at full bandwidth | 6.95 ms | 10.93 GB x (0.584 / 1,792 + 0.416 / 1,344) GB/s; ceiling 143.9 tok/s |
| Estimate | 64-89 tok/s | 143.9 x 0.443 and 143.9 x 0.621 |

- The estimate is 2.7-4.7x the DeepSeek V4.1 Flash estimates on this host (18.9-23.3 tok/s) and about 0.34-0.48x the r13 Qwen3.8 measurement (187.1 tok/s)
- GLM-5.3-Flash reads more non-expert bytes than routed-expert bytes per token: 6.93 of 10.93 GB in Maya-L, because the 34 KDA layers project to 64 heads of 128 dimensions (estimate from the parameter breakdown above)
- KTransformers FP8 on this host: 8.46 GB of FP8 routed weights per token read at 109 GB/s (0.75 x 145 GB/s measured read, the factor used in the DeepSeek research) take 77.6 ms, so decode stays below 12.9 tok/s (estimate, upper bound)

## Unknowns as conditions

- If the Star Colonel does not confirm the PRO 5000 for GLM, then the PRO 6000 alone holds about 60% of Maya-L in VRAM and serves the rest from the RAM tier; no Maya-L measurement on one 96 GB card exists, and the closest single-card numbers are FreeToken NVFP4 at 35 tok/s and Maya-M (excluded) at 81.0 tok/s
- If Maya's RAM-tier pinning fails under WSL2, then `STRATA_GLM_RAM_GB` limits the tier to a size this host has pinned before (46.84 GiB); with both cards Maya-L needs a tier only for the part that does not fit in VRAM
- If another project again holds 26,336 MiB on the PRO 6000, then usable pair VRAM drops to 139.6 GiB, Maya-L no longer fits in VRAM, and the 3-bit llama.cpp files (127.7 GiB and smaller) still fit with little room for context
- If llama.cpp crashes during long prefill on sm_120 (#28282), then `-ub 512` is the reported workaround
- If FreeToken under WSL2 pins the about 160 GiB of NVFP4 expert banks, then the FreeToken recipe gives a single-card option at about 35 tok/s (measured elsewhere); if not, `--moe-cpu-layers auto` moves layers to CPU decode and speed falls toward the CPU-bandwidth bound

## Sources

Web pages, all read on 2026-10-16. Items fetched with `curl` name the command.

- W1. Hugging Face API record - https://huggingface.co/api/models/zai-org/GLM-5.3-Flash (`curl -s -m 60 https://huggingface.co/api/models/zai-org/GLM-5.3-Flash`)
- W2. `config.json` and `generation_config.json` - https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/config.json, https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/generation_config.json (`curl -s -L ...`)
- W3. Model card - https://huggingface.co/zai-org/GLM-5.3-Flash (`curl -s -L https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/README.md`)
- W4. vLLM recipe - https://recipes.vllm.ai/zai-org/GLM-5.3-Flash
- W5. SGLang cookbook - https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.3-Flash (redirect from https://cookbook.sglang.io/autoregressive/GLM/GLM-5.3-Flash; configurator data extracted from the page source with `curl -s -L`)
- W6. TokenSpeed recipes - https://lightseek.org/tokenspeed/recipes/models
- W7. Transformers model doc - https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/glm5_next.md
- W8. KTransformers GLM-5.3-Flash tutorial - https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/kt-kernel/GLM-5.3-Flash-Tutorial.md
- W9. kt-kernel README - https://github.com/kvcache-ai/ktransformers/blob/main/kt-kernel/README.md
- W10. Z.ai documentation - https://docs.z.ai/guides/llm/glm-5.3-flash
- W11. Unsloth guide - https://unsloth.ai/docs/models/glm-5.3-flash
- W12. Unsloth GGUF card - https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF
- W13. ggml-org GGUF card - https://huggingface.co/ggml-org/GLM-5.3-Flash-GGUF
- W14. GSQ-RCO GGUF card - https://huggingface.co/pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF
- W15. neurall Q4_K-attention GGUF card - https://huggingface.co/neuralll/GLM-5.3-Flash-GSQ-RCO-3.0bit-Q4Kattn-GGUF
- W16. llama.cpp PR #27773 - https://github.com/ggml-org/llama.cpp/pull/27773 (and `curl -s https://api.github.com/repos/ggml-org/llama.cpp/pulls/27773`)
- W17. llama.cpp PRs #27754, #27917, #27861 - `curl -s https://api.github.com/repos/ggml-org/llama.cpp/pulls/<n>`
- W18. llama.cpp issue #28282 - https://github.com/ggml-org/llama.cpp/issues/28282
- W19. llama.cpp issue #29950 - https://github.com/ggml-org/llama.cpp/issues/29950
- W20. GitHub issue search for GLM-5.3 in ggml-org/llama.cpp, ikawrakow/ik_llama.cpp, Niko1221/Strata, lighttransport/Strata - `curl -s -G https://api.github.com/search/issues --data-urlencode "q=<repo filter> GLM-5.3"`
- W21. llama.cpp compare of the merge commit with b11528 - `curl -s https://api.github.com/repos/ggml-org/llama.cpp/compare/649dcb1036fd47d01a83b56c5e35913e65c277ba...b11528`; releases list `https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=100`
- W22. ik_llama.cpp PR #2376 - https://github.com/ikawrakow/ik_llama.cpp/pull/2376
- W23. ik_llama.cpp PR #2548 - https://github.com/ikawrakow/ik_llama.cpp/pull/2548
- W24. ik_llama.cpp issue #2684 - https://github.com/ikawrakow/ik_llama.cpp/issues/2684
- W25. Strata issue #2067 - https://github.com/Niko1221/Strata/issues/2067
- W26. Strata PR #1770 - https://github.com/Niko1221/Strata/pull/1770
- W27. Strata PR #1420 - `curl -s https://api.github.com/repos/Niko1221/Strata/issues/1420`
- W28. LightTransport Strata `glm53f` release notes - https://github.com/lighttransport/Strata/blob/glm53f/docs/GLM53F_RELEASE.md and https://github.com/lighttransport/Strata/blob/glm53f/docs/GLM53F_NEW_HARDWARE.md
- W29. LightTransport weights card - https://huggingface.co/lte-ai/GLM-5.3-Flash-Strata-Q2Q3-Experts
- W30. Project Maya README - https://github.com/mw00/project-maya
- W31. Project Maya docs - https://github.com/mw00/project-maya/blob/main/docs/SETUP.md, https://github.com/mw00/project-maya/blob/main/docs/SETTINGS.md, https://github.com/mw00/project-maya/blob/main/docs/WINDOWS.md
- W32. Maya-L and Maya-M results - https://github.com/mw00/project-maya/blob/main/bench/results/MAYA-L.md, https://github.com/mw00/project-maya/blob/main/bench/results/MAYA-M.md
- W33. Project Maya issue #172 (RTX PRO 6000) - https://github.com/mw00/project-maya/issues/172
- W34. Maya GGUF file listing - `curl -s "https://huggingface.co/api/models/peasantsmith/GLM-5.3-Flash-Maya-GGUF/tree/main?recursive=true"`
- W35. turboderp EXL3 card and branch listings - https://huggingface.co/turboderp/GLM-5.3-Flash-exl3 (`curl -s "https://huggingface.co/api/models/turboderp/GLM-5.3-Flash-exl3/tree/<branch>?recursive=true"`)
- W36. ExLlamaV3 releases - https://github.com/turboderp-org/exllamav3/releases, https://github.com/turboderp-org/exllamav3/releases/tag/v1.5.0
- W37. samuelcardillo 2x RTX PRO 6000 recipe - https://github.com/samuelcardillo/glm-5.3-flash-2x-rtx-pro-6000-blackwell
- W38. 1austinanderson 2x RTX PRO 6000 recipe - https://github.com/1austinanderson/aa-glm53-flash-rtx-pro-6000
- W39. 0xSero 4x RTX PRO 6000 recipe - https://github.com/0xSero/glm-5.3-flash-4x-rtx-pro-6000
- W40. chriswritescode-dev SM120 overlay - https://github.com/chriswritescode-dev/glm-5.3-flash-sm120
- W41. HelixML TP2 article - https://helix.ml/blog/glm53-flash-tp2-rtx-pro-6000
- W42. FreeToken README and model list - https://github.com/FlashML-org/FreeToken, https://github.com/FlashML-org/FreeToken/blob/main/docs/models.md
- W43. FreeToken PR #332 - https://github.com/FlashML-org/FreeToken/pull/332
- W44. FreeToken issue #397 and the GLM-5.3 issue and PR search - https://github.com/FlashML-org/FreeToken/issues/397, https://github.com/FlashML-org/FreeToken/issues?q=GLM-5.3
- W45. OakMind AI FTW card - https://huggingface.co/oakmindai/GLM-5.3-Flash-NVFP4-FTW
- W46. Hugging Face discussions #19, #38, #40, #58, #60 on zai-org/GLM-5.3-Flash - `curl -s https://huggingface.co/api/models/zai-org/GLM-5.3-Flash/discussions/<n>`
- W47. Ollama tags - https://ollama.com/library/glm-5.3-flash/tags
- W48. LM Studio model page - https://lmstudio.ai/models/glm-5.3-flash
- W49. AtomicChat guide - https://atomic.chat/blog/guides/how-to-run-glm-5-3-flash-locally
- W50. vLLM releases - https://github.com/vllm-project/vllm/releases
- W51. Hugging Face model search - `curl -s "https://huggingface.co/api/models?search=GLM-5.3-Flash&limit=300&sort=downloads&direction=-1"`
- W52. NVFP4 and GGUF file listings - `curl -s "https://huggingface.co/api/models/<repo>/tree/main?recursive=true"` for RedHatAI/GLM-5.3-Flash-NVFP4, nvidia/GLM-5.3-Flash-NVFP4, RadixArk/GLM-5.3-Flash-NVFP4, unsloth/GLM-5.3-Flash-GGUF, ggml-org/GLM-5.3-Flash-GGUF, zai-org/GLM-5.3-Flash
- W53. RTX 5880 Ada bandwidth (third-party specification) - https://getdeploying.com/gpus/nvidia-rtx-5880-ada; TabbyAPI search with no GLM-5.3-Flash speed result - web search "GLM-5.3-Flash exllamav3 OR TabbyAPI EXL3 layer split tok/s"

Local files and commands, run on 2026-10-16:

- L1. `nvidia-smi --query-gpu=index,name,memory.total,memory.used,pcie.link.gen.current,pcie.link.width.current,driver_version --format=csv,noheader` (about 20:40 UTC): PRO 6000 97,887 MiB total, 0 MiB used; PRO 5000 73,415 MiB total, 5,929 MiB used, Gen5 x8; PRO 4000 20,490 MiB used; driver 616.92. The 26,336 MiB figure for another project's use is from the workflow brief
- L2. `git -C vendor/llama.cpp log -1 --format='%h %cd %s' --date=short` → `4fc4ec5 2026-07-01`; `git -C vendor/ik_llama.cpp log -1 ...` → `84f7631 2026-07-02`
- L3. `git -C tmp/strata log -1 ...` → `296b59d2 2026-10-14`; `grep -ril glm tmp/strata/src tmp/strata/include tmp/strata/engine tmp/strata/serve` → no files
- L4. Local vLLM: `grep -m1 '^Version' tmp/qwen38/.venv/lib/python3.12/site-packages/vllm-*.dist-info/METADATA` → 0.31.0; `vllm/model_executor/models/registry.py` lines 122, 428-430, 693 register `Glm5NextForCausalLM`, `Glm5NextForConditionalGeneration`, `Glm5NextMTPModel`; `vllm/models/glm5next/common/model.py` line 935 declares `SupportsPP`; `common/kda.py` lines 136-149 select FlashKDA for compute capability 9, 10 and 12
- L5. `docs/recipes/r6-moe-120b.md`, `r7-dual-card-capacity.md`, `r10-qwen38-flash-next-vllm.md`, `r11-qwen38-flash-next-freetoken.md`, `r13-qwen38-flash-next-strata.md` (read with the Read tool)
- L6. `reports/research/deepseek-v41/01-rig-survey.md`, `02-hybrid-engines.md` (workstation facts table, FreeToken and pinned-memory sections), `03-fit-analysis.md` (summary)

<!-- complete -->
