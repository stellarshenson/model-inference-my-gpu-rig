# DeepSeek V4.1 Flash

Researched 2026-09-15; every source below was read on that date.

DeepSeek V4.1 Flash is a multimodal MoE model with 552B backbone parameters plus 196B Engram lookup parameters, published on Hugging Face on 2026-09-10 under the MIT license. The official checkpoint is 510.3 GB, more than three times the 159.6 GB V4 Flash checkpoint, so it does not fit the VRAM of this workstation (192 GB nominal across three cards) and needs host RAM for the routed experts. The one documented path that matches this platform (WSL2, one sm_120 card, about 500 GiB host RAM) is FreeToken PR #460, which is unmerged and validated only by functional smoke tests on a 32 GB RTX 5090.

## Model facts

| Property | Value | Source |
|---|---|---|
| Repository | `deepseek-ai/DeepSeek-V4.1-Flash`, created 2026-09-10 02:17 UTC, not gated | [1], [2] |
| License | MIT | [1], [2] |
| Parameters | 552B backbone; Engram conditional memory 196B, accessed by token lookup | [1] |
| Active parameters | 8B per token in prefill, 16B per token in decode | [1] |
| Architecture | Causal Encoder-Decoder: 40 layers, 20-layer causal encoder then 20-layer decoder; the decoder's global KV is projected from the final encoder hidden states | [1], [3] |
| Experts | 384 routed + 1 shared per MoE layer, 6 routed per token, `moe_intermediate_size` 2304, hidden size 5120 | [1], [3] |
| Attention | CSA2 (Compressed Sparse Attention 2) with Full, Reindex and Reuse modes per layer; hierarchical sparse indexer in the decoder; `index_topk` 512, sliding window 128 | [1], [3] |
| KV cache | FP4 E2M1 main KV with one E4M3 scale per 16 channels; 890 bytes per token, about 1/4 of V4 Flash; persistent KV about 1/8 of V4 Flash through SWA Bounded Replay | [1] |
| Context | 1,048,576 tokens (YaRN factor 16 over 65,536) | [1], [3] |
| Speculative decoding | 3 next-token prediction layers plus a DSpark drafter (block size 5, 128 draft experts, 3 per token) | [1], [3] |
| Vision | 32-layer DeepSeek-ViT encoder, up to 1,024 image tokens | [1], [3] |
| Checkpoint size | 510.3 GB (475.3 GiB) in 48 safetensors shards | [2] |
| Checkpoint precision | FP8 E4M3 with 32x32 blocks and UE8M0 scales, routed experts in FP4; tensor element counts: I8 557.2B, F8_E4M3 204.0B, BF16 2.0B, F32 0.04B | [2], [3] |
| Byte split (inferred) | about 296 GB of FP4 experts (557.2B 4-bit values at 4.25 bits each including one 8-bit scale per 32 values; the same rule reproduces the 159.6 GB V4 Flash checkpoint), about 204 GB FP8 of which the Engram tables take 188.83 GiB, about 4 GB BF16 | [2], [9] |
| Reasoning control | integer effort 1-100 | [1] |

## Changes against V4 Flash

| Property | V4 Flash | V4.1 Flash | Source |
|---|---|---|---|
| Backbone parameters | 284B | 552B | [1] |
| Active parameters | 13B | 8B prefill / 16B decode | [1] |
| Layers | 43 | 40 (20 encoder + 20 decoder) | [3], [4] |
| Hidden size | 4096 | 5120 | [3], [4] |
| Routed experts per layer | 256 | 384 | [3], [4] |
| Attention compression ratios | alternating 4 and 128 | CSA2 modes, ratios 2 and 1 | [3], [4] |
| KV bytes per token | about 4x the V4.1 figure | 890 | [1] |
| Engram tables | none | 196B parameters on layers 1 and 14 | [1], [3] |
| Draft heads | 1 MTP layer | 3 MTP layers + DSpark drafter | [3], [4] |
| Vision | text only in this checkpoint | native image input | [1] |
| FP8 block size | 128 | 32 | [3], [4] |
| Checkpoint | 159.6 GB, 46 shards | 510.3 GB, 48 shards | [2], [5] |

## Engine support

| Engine | V4.1 Flash status | sm_120 (RTX PRO Blackwell) status | Source |
|---|---|---|---|
| vLLM | Supported since PR #56214, merged 2026-09-10; the recipe lists H200, GB200, GB300 and MI350X as verified | Does not start on stock builds: FlashInfer's SM120 sparse-MLA decode kernel covers topk 128-1024 while V4.1 requests 1152, and FlashMLA sparse runs only on SM90a and SM100f (issue #56837, open). With a community patch set, 8x RTX PRO 6000 at TP8 load about 48 GiB per GPU and decode about 1 tok/s per request in eager mode, because CUDA graph capture fails on SM120 (issue #56892, open) | [6], [7], [8], [10] |
| SGLang | V4.1 work is active upstream (for example PR #39179 prefill context parallelism, PR #38926 cache tests) | Upstream issue #31578 (open) records that the V4 sparse prefill kernel refuses SM120; an adapted SGLang with the b12x reader serves V4.1 on 4x RTX PRO 6000 under native Linux at 196-232 tok/s single-request decode with DSpark, up to 747.7 tok/s total at 8 requests | [11], [12], [13] |
| FreeToken | PR #460 (open, not merged): V4.1 Flash with the community NVFP4 checkpoint, text and image, eager execution only, no CUDA graphs, no MTP or DSpark | Validated on one RTX 5090 (sm_120) under Windows/WSL2 with 512 GiB host RAM; functional smoke tests only | [9], [14] |
| DwarfStar (ds4) | Text on CUDA, but only on DGX Spark (Q2 with SSD streaming) or two Sparks with network TP; pipeline execution and DSpark not implemented for V4.1 | No discrete-GPU V4.1 configuration documented; `make cuda-generic` layer placement across several cards is documented for V4 Flash | [15], [16], [17] |
| llama.cpp | PR #28696 (open) adds conversion only; no upstream inference support | A community 501.8 GB MXFP4 GGUF exists but needs a fork | [18], [19] |
| KTransformers | No V4.1 issue or PR returned by a repository search on 2026-09-15 | Not established | [20] |

## Fit on this workstation

Workstation: RTX PRO 6000 Max-Q 96 GB (97,887 MiB), RTX PRO 5000 72 GB (not yet installed), RTX PRO 4000 24 GB (24,467 MiB), 503 GiB WSL2 memory, 1.2 TB free on the local cache disk, no GPU peer-to-peer under WSL2, largest pinned host allocation achieved so far 63.3 GiB.

### Checkpoint options

| Checkpoint | Size | Composition | Source |
|---|---|---|---|
| Official FP8 + FP4 | 510.3 GB | FP4 experts, FP8 Engram 188.83 GiB | [2], [9] |
| `LibertAIDAI/DeepSeek-V4.1-Flash-NVFP4` (community) | 429.4 GB (400 GiB) | NVFP4 expert banks 285.04 GiB in host RAM, FP4 Engram 97.28 GiB; publisher calls the expert transcode lossless, the Engram FP8 → FP4 conversion is lossy | [9], [21] |
| DwarfStar `ds41f-q2` | 341 GiB | 152 GiB main weights + 189 GiB Engram | [16] |
| DwarfStar `ds41f-q4` | 483 GiB | 294 GiB main weights + 189 GiB Engram | [16] |

### Placements

- **Every weight in VRAM - not possible**: experts plus dense weights are about 296 GiB (285.04 GiB expert banks + 11.35 GiB resident parameters in the FreeToken layout [9]) against 192 GB nominal VRAM, before Engram and KV
- **FreeToken PR #460 on the PRO 6000 alone - possible, unmeasured on this card**
  - GPU: 11.35 GiB resident parameters + 3.5-11.2 GiB KV for 1M tokens (window ratio 0.01-0.2) + expert cache at 7.13 GiB per layer of 384 experts [9]
  - estimate: about 75 GiB of the card remains for expert slots, about 10 layers' worth, about 26% of the 15,360-expert pool; the RTX 5090 run held 818-830 slots, about 5%
  - host: 285.04 GiB expert banks + 97.28 GiB Engram in page cache = 382.32 GiB of 503 GiB [9]
  - on the RTX 5090 the WSL pinned-memory budget moved 14 of 40 layers to CPU decode [9]; the pinned budget on this host above 63.3 GiB is unknown
  - RTX 5090 timings: API ready 169-178 s after start; repeat requests with 41-42 output tokens took 24.6-24.7 s wall, 15.1-15.5 s to the first content token, which gives about 4.3-4.4 tok/s decode (derived from wall times, not a benchmark) [9]
  - the PRO 5000 and PRO 4000 have no role in this path
- **DwarfStar Q2 across three cards - blocked**: 152 GiB main weights against 192 GB nominal would leave about 25-30 GiB for context and buffers (estimate), but multi-card pipeline execution is not implemented for V4.1 [16]; two cards (168 GB nominal) leave about 12 GiB, too little
- **FreeToken across two cards - blocked**: `--tensor-parallel-size` exists, but the NVFP4, MXFP4 and FP8 expert formats reject TP > 1 with "TP > 1 is not supported for this expert format" (`layers/quantization/moe/nvfp4.py`, local nightly e0886ccfb; the PR #460 branch builds on the same code, not inspected for this); there is no pipeline-parallel option
- **vLLM or SGLang multi-card - blocked**: stock vLLM lacks the SM120 decode kernel [8]; the working SGLang deployment uses four 96 GB cards with TP4/EP4 under native Linux [13], twice this workstation's VRAM, and tensor parallelism across cards runs at about 0.5x one card under WSL2 (E23/E24)

### Storage

- Both working V4.1 deployments read Engram rows from disk: FreeToken keeps 97.28 GiB in the OS page cache [9], the SGLang deployment uses a 64 GiB DDR5 cache with NVMe reads on misses [13], DwarfStar never loads Engram as a resident table [16]
- With 503 GiB host RAM the FreeToken layout fits in memory, so SSD speed affects startup (144-151 s parallel expert read on the RTX 5090 host [9]) and page-cache refills, not steady decode
- A 429.4 GB checkpoint fits the 1.2 TB free on the local cache disk; the project storage rule requires the Star Colonel's approval before a model above 256 GB is committed to host RAM

## Open questions

1. Pinned-memory budget on this WSL2 host above 63.3 GiB, which sets how many of the 40 expert layers FreeToken decodes on the GPU
2. FreeToken PR #460 decode rate on the 96 GB PRO 6000, and whether the PR merges
3. Whether FlashInfer adds the SM120 topk-1152 decode kernel and vLLM fixes CUDA graph capture on SM120 (issues #56837, #56892)
4. Whether DwarfStar adds V4.1 pipeline execution for discrete CUDA cards
5. Output quality of the community NVFP4 checkpoint with FP4 Engram against the official FP8 Engram

## Sources

1. DeepSeek-V4.1-Flash model card - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
2. Hugging Face model API (file sizes, tensor counts, creation date) - https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash?blobs=true
3. DeepSeek-V4.1-Flash `config.json` - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json
4. DeepSeek-V4-Flash `config.json` - https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json
5. Hugging Face model API for V4 Flash - https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4-Flash?blobs=true
6. vLLM PR #56214, Support DeepSeek-V4.1-Flash - https://github.com/vllm-project/vllm/pull/56214
7. vLLM issue #56702, cannot start on SM120 (closed as not planned) - https://github.com/vllm-project/vllm/issues/56702
8. vLLM issue #56837, no FlashInfer SM120 sparse-MLA kernel for topk 1152 - https://github.com/vllm-project/vllm/issues/56837
9. FreeToken PR #460 branch, `docs/deepseek-v41.md` - https://github.com/ArqAlice/FreeToken/blob/feat/deepseek-v4_1-flash/docs/deepseek-v41.md
10. vLLM issue #56892, low decode throughput on 8x RTX PRO 6000 - https://github.com/vllm-project/vllm/issues/56892
11. SGLang issue #31578, SM120 sparse prefill kernel - https://github.com/sgl-project/sglang/issues/31578
12. SGLang PR #39179, V4.1 prefill context parallelism - https://github.com/sgl-project/sglang/pull/39179
13. DeepSeek-V4.1-Flash on 4x RTX PRO 6000 (adapted SGLang, measured results) - https://github.com/0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000
14. FreeToken PR #460 - https://github.com/FlashML-org/FreeToken/pull/460
15. DwarfStar README - https://github.com/antirez/ds4
16. DwarfStar model guide, DeepSeek V4.1 Flash - https://github.com/antirez/ds4/blob/main/docs/MODELS.md#deepseek-v41-flash
17. DwarfStar CUDA multi-GPU guide - https://github.com/antirez/ds4/blob/main/docs/CUDA_MULTI_GPU.md
18. llama.cpp PR #28696, convert DeepSeek V4.1 - https://github.com/ggml-org/llama.cpp/pull/28696
19. Community GGUF - https://huggingface.co/JigSawPT/DeepSeek-V4.1-Flash-GGUF
20. KTransformers repository - https://github.com/kvcache-ai/ktransformers
21. Community NVFP4 checkpoint - https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-NVFP4
