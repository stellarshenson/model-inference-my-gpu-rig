# GLM-5.3-Flash - datacenter engines and kernel libraries

Researched 2026-10-16. Every web source in the Sources list was read on 2026-10-16; GitHub source files were fetched with `curl` from `raw.githubusercontent.com` (branch `main`) on the same day and are cited by URL and line. Facts read from Hugging Face files name the exact command (codes C1-C5). Workstation facts come from the 2026-10-16 rig survey and the DeepSeek V4.1 Flash reports (codes L1-L3). The report covers vLLM, SGLang, TensorRT-LLM and the kernel libraries FlashInfer, FlashMLA, DeepGEMM, FlashKDA and flash-linear-attention (FLA) for `zai-org/GLM-5.3-Flash`.

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published log or method), **estimate** (derived in this report; the derivation is shown). The Star Colonel excluded 2-bit checkpoints; they appear only as existing.

## Summary

- vLLM serves GLM-5.3-Flash on sm_120 from upstream code. Model support merged on 2026-09-03 (PR #53906, first listed in v0.30.0) and the sm_120 NoPE sparse-MLA fix merged on 2026-09-23 (PR #55277, in v0.31.0). Working sm_120 runs use FlashInfer 0.7.1rc2 or newer: the FlashInfer 0.7.0 release rejects every MTP draft token on sm_120 (issue #59724). v0.31.0 pins FlashInfer 0.7.0.post1; main pins 0.7.2 [6][18][19][20][26]
- vLLM disables pipeline parallelism for this model on main: `Glm5NextForConditionalGeneration` does not implement `SupportsPP`, so `--pipeline-parallel-size 2` raises "Pipeline parallelism is not supported for this model". `VLLM_PP_LAYER_PARTITION` cannot be used. The vLLM recipe lists `multi_node_tp_pp` as compatible; the code contradicts it [5][8][16]
- SGLang main has no working native sm_120 path for the NoPE sparse attention: the native FlashInfer integration (PR #38430) is open, TileLang needs a retuned tile to fit 99 KB of shared memory, and the TRT-LLM-gen kernel has no sm_120 build. Community images (ormandj `v0.6.1`, 0xSero) serve 2 or 4 RTX PRO 6000 cards. SGLang pipeline parallelism works for GLM since PR #39720 (merged 2026-09-16), and `SGLANG_PP_LAYER_PARTITION` sets uneven stages [43][44][45][48][50][52]
- TensorRT-LLM merged GLM-5.3-Flash on 2026-09-28 (PR #19136, in pre-release v1.4.0rc0 of 2026-10-14) and NVFP4 on 2026-10-14 (PR #20127); both were validated on B200/GB300 only. sm_120 is not documented, and v1.4.0rc0 lists MLA crashes on SM120 as known issues [54][55][56]
- Kernels on sm_120: FlashInfer ≥ 0.7.1 carries native NoPE sparse MLA (`GLM53_NOPE`, 528-byte compact rows); FlashMLA is SM100/SM103 only; DeepGEMM runs on sm_120 only through vLLM's fork, and its grouped FP8 GEMM needs UE8M0 scales while the checkpoint ships FP32 block scales; FlashKDA is built for 12.0f; FLA KDA decode is Triton [10][14][33][47][57][58]
- Measured on two 96 GB RTX PRO 6000 cards (native Linux, P2P available, nothing offloaded): SGLang community TP2 W4A16 with MTP 192.0 tok/s single stream (ormandj), vLLM fork TP2 NVFP4 with MTP 186.5 tok/s (local-inference-lab), SGLang TP2 W4A16 153.5 tok/s aggregate at one request (HelixML), vLLM TP2 NVFP4 without speculation about 65 tok/s (teslaxwayne). No published run uses WSL2 or a 72 GB card [22][59][62][63]
- No 4-bit checkpoint fits the PRO 6000 + PRO 5000 pair in a datacenter engine without host offload: the 4-bit checkpoints are 165.8-190.4 GiB, the pair offers 138.7 GiB (other project's 26 GiB held) or 163.4 GiB, and tensor parallelism caps each rank at the PRO 5000's 68.8 GiB while measured TP2 ranks hold 75.8-88.5 GiB [C5][L1][22][62]
- Estimate (PCIe bound, batch 1, compute excluded): vLLM TP2 NVFP4 with 61 GiB of experts in pinned host memory over UVA ≤ 26 tok/s when the PRO 6000 is free, ≤ 18 tok/s while the other project holds 26 GiB on it; vLLM on the PRO 6000 alone ≤ 16-20 tok/s; any FP8 layout ≤ 8-10 tok/s; SGLang's offloader copies whole modules every forward, ≤ 1-1.5 tok/s. The checked DeepSeek V4.1 Flash estimates on this host are 18.9-23.3 tok/s [L3]

## Model facts relevant to engines

| Property | Value | Source |
|---|---|---|
| Architecture string | `Glm5NextForConditionalGeneration`; `model_type` `glm5_next`, text `glm5_next_text`, vision `glm5_next_vision`; `transformers_version` 5.16.0 | [2] C1 |
| Layers | 45: 34 KDA linear-attention layers (`linear_attn_config.kda_layers`) and 11 `deepseek_sparse_attention` layers (3, 7, …, 43) | [2] C1 |
| Sparse attention | MLA with `qk_rope_head_dim` 0 (NoPE), `qk_nope_head_dim` 256, `v_head_dim` 256, `kv_lora_rank` 512, `q_lora_rank` 1536, 64 heads; indexer `index_topk` 2048, `index_n_heads` 32, `index_head_dim` 128, `index_kpool` 4 | [2] C1 |
| KDA | 64 heads, head dim 128, short convolution 4, `gate_lower_bound` −5.0 | [2] C1 |
| MoE | 288 routed experts, 8 per token, 1 shared expert, `moe_intermediate_size` 2048, first 3 layers dense (`intermediate_size` 12288), hidden 4096 | [2] C1 |
| Other | mHC (`hc_mult` 4), 1 MTP layer (`num_nextn_predict_layers` 1), 24-layer vision tower, `max_position_embeddings` 1,048,576 | [2] C1 |
| Quantization | FP8 E4M3, block 128 × 128, dynamic activations; 1,509 modules left unquantized. Shard 3 header: expert `weight_scale_inv` tensors are F32 (`[32,16]`, `[16,32]`) | [2][4] C1 C3 |
| Repository | created 2026-08-25, last modified 2026-10-15, MIT, not gated, 321,323,031,390 parameters, 62 weight shards, index `total_size` 328,326,771,576 bytes (305.8 GiB) | [3][4] C2 C4 |
| Active parameters | 18B of 320B | claimed by Z.ai [1] |

Derived sizes (estimate from the rows above and the shard header):

- One routed expert: 3 × 2048 × 4096 = 25.17 M values; 25.17 MB in FP8 with F32 scales, 14.16 MB in NVFP4 (4 bits plus one FP8 scale per 16 values)
- Routed experts of the 42 MoE layers: 283.6 GiB FP8, 159.5 GiB NVFP4; one layer's bank 6.75 GiB FP8, 3.80 GiB NVFP4
- Routed expert bytes read per decoded token (8 experts × 42 layers): 8.46 GB FP8, 4.76 GB NVFP4
- Attention cache: 11 layers × 656 bytes (`fp8_ds_mla` row) + 11 × 33 bytes (indexer, 132 bytes per 4-token pool) = 7,579 bytes per token; 1.85 GiB at 262,144 tokens, 7.4 GiB at 1,048,576. The 528-byte compact row cuts the MLA part by 19.5%
- KDA recurrent state: 34 × 64 × 128 × 128 values = 142.6 MB per sequence in FP32, 71.3 MB in BF16. HelixML's measured 18.7 GiB for 543 slots across 4 ranks equals 141 MB per slot, which matches FP32 [61]

## Engine status

| Engine | Model support | Release with the model | Registered architecture | sm_120 status | Source |
|---|---|---|---|---|---|
| vLLM | PR #53906 merged 2026-09-03; glm5next NVIDIA subtree packaged in wheels by #55214 | v0.30.0 (2026-09-22) lists "GLM-5.3-Flash (#53906)". The recipe states "vLLM 0.29.0+", `nightly_required: true`, and "NVIDIA: use vllm/vllm-openai:glm53-flash until support lands in the standard image" | `Glm5NextForCausalLM`, `Glm5NextForConditionalGeneration` (`vllm.models.glm5next`), `Glm5NextMTPModel` | NoPE sparse MLA on `FLASHINFER_MLA_SPARSE_SM120` merged 2026-09-23 (#55277), released in v0.31.0 (2026-10-05). Runs on 4 and 8 RTX PRO 6000 with FlashInfer ≥ 0.7.1rc2 | [5][6][7][19][20][26] |
| SGLang | PR #36507 merged 2026-09-06 | Cookbook: "v0.5.20 or later" (v0.5.20 published 2026-09-18). No sm_120 GLM item in the v0.5.20 or v0.5.21 notes | `Glm5NextForConditionalGeneration` (`sglang/srt/models/glm5_next.py`) | Upstream: no working native path (details below). Community images serve TP2/TP4 on RTX PRO 6000 | [40][41][42][43][44] |
| TensorRT-LLM | PR #19136 merged 2026-09-28 (FP8); PR #20127 merged 2026-10-14 (NVFP4) | v1.4.0rc0 (2026-10-14, pre-release) lists #19136 | `glm5_next`, `Glm5NextForConditionalGeneration` (PyTorch backend) | Not documented. Validated "on B200"; CI on GB300 | [54][55][56] |

The model card also lists TokenSpeed, Transformers, KTransformers and Unsloth as deployment paths [1]; they are outside this report.

### vLLM

- Recipe (updated 2026-10-08): hardware marked verified is H100, B200, GB200, MI355X and Ascend 950PR ×8; no sm_120 entry. `vram_minimum_gb`: 386 FP8, 229 NVFP4 (`RedHatAI/GLM-5.3-Flash-NVFP4`), 772 BF16. Flags: `--tool-call-parser glm47 --reasoning-parser glm47 --enable-auto-tool-choice`, MTP `{"method":"mtp","num_speculative_tokens":5}` or DFlash2 `incoai/GLM-5.3-Flash-DFlash2` with 7 tokens; Blackwell override `--kv-cache-dtype fp8`; `VLLM_ENGINE_READY_TIMEOUT_S=3600`. The page states "FlashInfer: 0.6.17 or newer is required for NoPE sparse MLA" and, in Troubleshooting, "0.6.18 or newer" [5]
- Attention backend selection on device major 12 returns only `TRITON_MLA` and `FLASHINFER_MLA_SPARSE_SM120`; `TRITON_MLA` rejects sparse models, so the SM120 FlashInfer backend is the only candidate (`vllm/platforms/cuda.py` lines 134-138) [11][25]
- `FLASHINFER_MLA_SPARSE_SM120` requires the packed `fp8_ds_mla` KV layout, kernel blocks in multiples of 64, `index_topk` = 2048, and FlashInfer's `trtllm_batch_decode_sparse_mla_dsv4` symbol; for `glm*` model types it uses the `arbitrary_fp32` KV scale format (`flashinfer_mla_sparse.py` lines 165-241, `flashinfer_mla_sparse_sm120.py` lines 28-29 and 66) [12][13]
- The kpool sparse indexer raises "Sparse Attention Indexer CUDA op requires DeepGEMM to be installed" when DeepGEMM is absent (`nvidia/sparse_indexer.py` line 738); it calls DeepGEMM `fp8_fp4_mqa_logits` and `fp8_fp4_paged_mqa_logits`, whose paged pages are 64 entries on SM120 (`utils/deep_gemm.py` lines 37-40) [9][14]
- KDA chunked prefill uses FlashKDA on major 9, 10 or 12 for BF16 and head dim 128, else the Triton `chunk_kda_with_fused_gate` path (`common/kda.py` lines 137-160); `flashkda.cmake` builds `12.0f` with CUDA ≥ 13 [10]
- Pipeline parallelism: `Glm5NextForCausalLM` declares `SupportsPP` but has no `make_empty_intermediate_tensors`; `Glm5NextForConditionalGeneration` (the checkpoint's architecture) does not declare `SupportsPP`. The source comment reads "PP is gated off for GLM-5.3-Flash (no make_empty_intermediate_tensors)" and notes that mHC `post`/`comb` state is not passed between stages (`common/model.py` lines 836-843, 1047-1048, 1145-1151, 1235-1237). `config/model.py` lines 1556-1563 raise `NotImplementedError` for `pipeline_parallel_size > 1` on such models [8][16]
- Release items: v0.30.0 - EPLB (#55119), FlashKDA prefill "1.7-3.8x faster than the Triton chunk path" (#55737, claimed), NoPE dense and masked-MHA sparse prefill (#55738); v0.31.0 - SM90 FlashAttention/FlashMLA sparse backends (#55385), SM120 NoPE sparse MLA (#55277), kpool corruption fix under speculative decoding (#58454), 500k-token prompt fix (#57317) [6]
- On main after v0.31.0: FP8 KV default for GLM-5.3-Flash (#61228, merged 2026-10-13), DeepGEMM 26/09/30 release with the sparse indexer adapted (#61149, merged 2026-10-13), FlashInfer 0.7.1 (#60948, 2026-10-14) and 0.7.2 (`requirements/cuda.txt` on 2026-10-16), torch 2.14.0 [18][39]

sm_120 pull requests for GLM-5.3-Flash [39]:

| PR | Change | State on 2026-10-16 | Source |
|---|---|---|---|
| #55277 | `fp8_ds_mla` writer accepts `pe_dim` 0 and zeroes the 128-byte RoPE tail of the 656-byte row | Merged 2026-09-23 | [20] |
| #55738 | Dense/masked-MHA sparse prefill for the NoPE (256, 0, 256) layout | Merged 2026-09-14 | [21] |
| #58305 | Compact FP8 KV rows (528 bytes) for NoPE models on SM120 | Open | [35] |
| #54929 | Portable Triton sparse-MLA fallback for SM12x (asserts head dim 576, so DeepSeek geometry only) | Open | [23][35] |
| #54976 | B12X sparse MLA and DSA backends (used by the local-inference-lab fork) | Open | [35][63] |
| #57512 | Do not select DeepGEMM with float32 scales on SM12x | Open | [34] |
| #58157 | Warn when DeepGEMM requantizes FP32 block scales to UE8M0 | Open | [34] |
| #61243 | HiSparse (host-resident sparse-MLA KV) for GLM-5.3-Flash | Open | [39] |

### SGLang

- Cookbook recipes cover H100, H200, B200, B300, GB200, GB300 and MI355X; DSA backends are TRT-LLM (FP8 KV, Blackwell default), TileLang (BF16 KV, Hopper default) and `flashmla_sparse_q8` (SM90 only); `--linear-attn-backend triton`; MoE runner `flashinfer_trtllm` on Blackwell, DeepGEMM on Hopper; low-latency preset is MTP 5/1/6 through `--speculative-algorithm EAGLE`; `--mamba-full-memory-ratio` (default 0.9) splits memory between the KV pool and the KDA state pool [40]
- Upstream sm_120 blockers, each reproduced on RTX PRO 6000:
  - `flashinfer_sparse_mla` is forced for GLM + FP8 KV on SM120, and FlashInfer 0.6.18 rejected NoPE ("expects … qk_rope_head_dim=64, and query head dim 576") [44]
  - The TRT-LLM-gen FMHA kernel raises "Unsupported architecture" on SM120 (DSA decode and full-attention layers) [44][45][46]
  - TileLang v1 sparse kernel requests 206,848 bytes (FP8 KV) or 151,552 bytes (BF16 KV) of shared memory against 101,376 bytes per block on SM120; retuning the tile to `block_I=32, num_stages=1, threads=128` with BF16 KV served 8× RTX PRO 6000 (measured by Hansen523, patched) [44][45]
  - `configurer.py` disables DeepGEMM on SM120 while `SGLANG_OPT_DEEPGEMM_HC_PRENORM` defaults to true, so mHC calls an unimported `deep_gemm` (`NameError`); workaround `SGLANG_OPT_DEEPGEMM_HC_PRENORM=0` [45]
  - With DeepGEMM selected for grouped FP8 MoE on SM120, `should_deepgemm_weight_requant_ue8m0` skips the UE8M0 requantization and the kernel asserts on the checkpoint's non-power-of-two F32 scales (issue #39063 open; measured on an RTX PRO 5000 72GB) [47]
- Native fix path: FlashInfer #4802 (merged by 2026-09-06) and #5075/#5197 (merged by 2026-09-30) plus SGLang PR #38430 (open on 2026-10-16). The maintainer-side statement on 2026-09-17: "The fix requires both" [43][44][50]
- Pipeline parallelism: non-first stages failed with `KeyError: 'residual'` because mHC folds the residual into the widened hidden state (issue #36906, 3× RTX PRO 6000, PP3); PR #39720 (merged 2026-09-16) passes only `hidden_states` between mHC stages; its GSM8K check gave 49/50 for both PP4 and TP4 on 4× RTX 6000D (measured by the author, with the SM120 attention patches applied). PR #41335 (PP + NEXTN on the last stage) is open [48][49]
- `SGLANG_PP_LAYER_PARTITION` takes one layer count per stage and must sum to `num_hidden_layers` (`python/sglang/srt/distributed/utils.py` lines 110-140) [52]

### TensorRT-LLM

- PR #19136: PyTorch backend with KDA (from the Kimi K3 kernels), sparse MLA with the pool-based indexer, mHC, MoE, native MTP and the vision tower; the MLA config check now allows `qk_rope_head_dim == 0`; "Validated on B200". Measured by the author on 4× B200, FP8 weights, BF16 KV, 1K/1K random tokens: 180 tok/s per user without MTP and 389 tok/s per user with TP4/EP4 + MTP3 at concurrency 1 [54]
- PR #20127 adds `nvidia/GLM-5.3-Flash-NVFP4`; GSM8K 92.12 vs 92.91 for FP8 on 4× B200 (measured by the author) [55]
- v1.4.0rc0 known issues: "DeepSeek MLA models on SM120/SM121 GPUs (for example RTX PRO 6000 Blackwell) may crash with an illegal memory access when CUDA graphs are captured with BF16 BMM"; "MLA models using MTP with multi-stream or piecewise CUDA graphs on SM120 can asynchronously crash with an illegal memory access" [56]
- No GLM-5.3-Flash report on SM120 or under WSL2 was found

## Kernels the model needs and their sm_120 status

| Component | Kernel and library | sm_120 status | Source |
|---|---|---|---|
| NoPE sparse MLA decode/prefill (11 layers) | FlashInfer SM120 sparse MLA, model type `GLM53_NOPE` (#4802), compact 528-byte rows and runtime row stride (#5075), unified SM120 execution (#5197) | Yes in FlashInfer ≥ 0.7.1 (2026-10-09). #4802 states decode serves any head count in [1, 128], which covers TP2 (32 heads per rank). FlashInfer 0.7.0 release: MTP draft acceptance 0% on SM120 GLM (fixed in 0.7.1rc2) | [26][57][58] |
| Same, other libraries | FlashMLA sparse; TRT-LLM-gen FMHA; SGLang TileLang | FlashMLA: SM100/SM103 only (DeepSeek report). TRT-LLM-gen: "Unsupported architecture" on SM120. TileLang: exceeds 99 KB shared memory unless retuned | [44][45][L2] |
| Sparse indexer (kpool) | DeepGEMM `fp8_fp4_mqa_logits`, `fp8_fp4_paged_mqa_logits` | vLLM fork (`vllm-project/DeepGEMM@a7a92773`, "upstream's 26/09/30 release (2.8.1) plus the SM120 port") has SM120 paged-MQA kernels with 64-entry pages; no SM12x DeepGEMM CI (ivanusto, 2026-09-24). Upstream DeepGEMM: SM90/SM100 (DeepSeek report) | [14][33][L2] |
| KDA linear attention (34 layers) | Prefill: FlashKDA (`vllm-project/FlashKDA`, built for `12.0f`) or FLA Triton chunk kernels; decode: FLA Triton recurrent kernels vendored in vLLM; SGLang `--linear-attn-backend triton` | FlashKDA builds for SM12x; Triton kernels are architecture-independent. Issue #54775: KDA chunked-scan buffers are outside vLLM memory profiling (runtime OOM at large `--max-num-batched-tokens`, MI350X report) | [10][31][40] |
| mHC | DeepGEMM `tf32_hc_prenorm_gemm` (SM120 port), TileLang `mhc_*` kernels | Run on RTX PRO 6000 (teslaxwayne). vLLM issue #60536: 20 split-K variants compile during serving instead of at warmup | [22][39] |
| Dense FP8 block GEMM | vLLM CUTLASS blockwise FP8 for SM12x (v0.30.0 lists "SM12x blockwise FP8 CTA raster swizzle", #55180) | Yes | [6] |
| MoE GEMM, FP8 block 128 | vLLM priority on SM120: FlashInfer CUTLASS (FP8 block gated to capability 9.0), DeepGEMM grouped FP8 (SM120 in the fork; needs UE8M0 scales), vLLM CUTLASS (no block scheme), Triton | FlashInfer CUTLASS rejects the scheme on SM120 (Lei-010, boot error quoted in #59724). DeepGEMM requires requantizing the F32 scales to UE8M0 (#57512, #58157 open). Triton fused MoE has open RTX PRO 5000/6000 tuning PRs in SGLang (#37498, #43647) | [15][26][34][39] |
| MoE GEMM, NVFP4 | FlashInfer CUTLASS, b12x fused MoE; W4A4 preferred on SM120/121 since v0.30.0 (#55170); FlashInfer 0.7.1 adds expert parallelism for the SM12x W4A16 fused MoE | Yes. ModelOpt NVFP4 checkpoints (`LibertAIDAI`, `dealignai`) emitted invalid UTF-8 on SM120 while the compressed-tensors `RedHatAI` checkpoint was clean; root cause reported as one global scale for fused gate/up in the Marlin repack (#54150) | [6][28][57] |
| Expert parallel all-to-all | DeepEP | Needs NVLink (DeepSeek report); vLLM's default all2all is NCCL-based | [L2] |

## sm_120 issue tracker

| Issue | Subject | State on 2026-10-16 | Detail | Source |
|---|---|---|---|---|
| vLLM #53963 | No SM120 sparse-MLA path for NoPE MLA, three failure modes on RTX PRO 6000 | Open | Later comments report working TP2, TP4 and TP8 stacks with overlays or after #55277 | [22] |
| vLLM #55773 | `fp8_ds_mla` writer asserts `pe_dim must be 64` | Open | Fixed in code by #55277 (merged 2026-09-23); no closing comment | [20][23] |
| vLLM #57578 | Same assert on GB10 | Open | Duplicate of #55773 | [24] |
| vLLM #57932 | GLM-5.3-Flash fails with `--attention-backend FLASHINFER` on 4× RTX PRO 6000 | Open | Wrong backend flag; then "requires FlashInfer's sparse MLA decode API" with FlashInfer 0.6.18.post1 | [25] |
| vLLM #59724 | MTP acceptance 0% on SM120 with the native backend | Open | Cause: FlashInfer 0.7.0 release; 0.7.1rc2 restores 48-56% acceptance (Lei-010) and 65-76% (xzwgit, FlashInfer main) | [26] |
| vLLM #54150 | ModelOpt NVFP4 emits invalid UTF-8 on SM120 | Open | Compressed-tensors NVFP4 clean | [28] |
| vLLM #57087 | NVFP4 on GB10 TP2: concurrent batching corrupts non-ASCII output | Open | Speculation off | [29] |
| vLLM #56605, #56868, #61157 | Long agentic sessions degenerate into repeated tokens | Open | Not specific to sm_120; MTP is reported as an accelerator of the failure | [32] |
| vLLM #41063 | DeepGEMM SM12x coverage gaps (tracking) | Open | FP32-scale path now asserts instead of producing NaN | [33] |
| SGLang #37813 | GLM-5.3-Flash on SM120: required fixes (tracking) | Open | 24 SGLang PRs and 6 FlashInfer PRs carried by the ormandj image | [43] |
| SGLang #39302 | NoPE MLA cannot run on SM120: every DSA backend unavailable | Open | Reported on Windows 11 + WSL2, single RTX PRO 6000 | [44] |
| SGLang #37105 | Two DSA backend blockers on 8× RTX PRO 6000 | Open | TileLang tile retune works with BF16 KV | [45] |
| SGLang #42012 | fa4 crashes on hybrid extend on SM120; only `triton` attention backend works for full-attention layers | Open | 8× RTX PRO 6000, v0.5.20 | [46] |
| SGLang #39063 | SM120 grouped FP8 DeepGEMM skips UE8M0 requantization | Open | RTX PRO 5000 72GB | [47] |

## Host offload, pipeline parallelism and WSL2

| Mechanism | Engine and switch | What moves | GLM-5.3-Flash evidence | Constraint on this workstation | Source |
|---|---|---|---|---|---|
| Weight offload over UVA | vLLM `--cpu-offload-gb N` (GiB per GPU), `--cpu-offload-params w13_weight w2_weight`, `--offload-backend uva` | Whole parameters in module order; with the filter, a layer's full expert bank (6.75 GiB FP8, 3.80 GiB NVFP4) stays in pinned host memory and GPU kernels read it through UVA | keeganmccallum loaded NVFP4 at TP2 on 2× RTX PRO 6000 with `cpu_offload_gb=22` (experts only), 70.73 GiB per GPU, before the then-unfixed `pe_dim` assert stopped startup; no throughput was published. The GLM-5.3 (not Flash) DGX Station recipe offloads 222 GiB of experts the same way | Under WSL2 vLLM disables pinned memory unless `VLLM_WSL2_ENABLE_PIN_MEMORY=1`; UVA requires pinned memory, otherwise the offloader copies each module's whole state to the GPU on every forward. vLLM warns that WDDM caps pinned memory at "roughly 50%" of physical RAM | [5][11][17][23] |
| Weight offload by copy | SGLang `--cpu-offload-gb`, `--offload-group-size` (V2 prefetch) | V1 copies every offloaded tensor of a module to the GPU on each forward (`functional_call`); V2 prefetches whole layers | PR #40310 (merged 2026-09-21) fixed GLM startup with `--cpu-offload-gb 3` at TP8/EAGLE (hardware not stated) | Every decode step moves the full offloaded bytes over PCIe | [51] |
| KV and prefix tiers | vLLM `TieringOffloadingSpec` / `OffloadingConnector`; SGLang HiCache | KV blocks, DSA indexer cache and KDA checkpoints to host RAM or disk | vLLM recipe: verified on 4× H200 with an 8 GiB CPU tier; SGLang HiCache host-tier corruption issue #38031 open | KV is about 7.6 KB per token, so these tiers serve prefix reuse, not weight fit | [5][43] |
| Host-resident sparse KV | vLLM HiSparse | Sparse-MLA KV in host memory with GPU hot buffer | GLM support PR #61243 open | Not needed for single-user fit | [39] |
| CPU expert compute | KTransformers / SGLang-kt (`--kt-method FP8`) | Routed experts computed on the CPU | 2× L40S + EPYC 9845: 44.2 tok/s single stream on the FP8 checkpoint (measured by goldvet, 2026-10-10) | Hybrid engines report | [68] |

Multi-card options across the PRO 6000 (96 GB) and PRO 5000 (72 GB):

| Option | Uneven split | GLM-5.3-Flash support in code | Evidence | Verdict | Source |
|---|---|---|---|---|---|
| vLLM pipeline parallel + `VLLM_PP_LAYER_PARTITION` | Yes, in general | No: raises `NotImplementedError` for this architecture | - | Not available | [8][16] |
| vLLM tensor parallel TP2 | No: equal shards, the PRO 5000 bounds both ranks | Yes (32 heads per rank) | 2× RTX PRO 6000 TP2 NVFP4 about 65 tok/s at 88.5 GiB per card (teslaxwayne, native Linux, `NCCL_P2P_DISABLE=1`). This workstation: TP2 about 0.5x one card in round E24 (other model) | Only vLLM path that uses both cards; needs host offload here | [22][L2] |
| vLLM expert parallel | No: 144 of 288 experts per rank | Yes; EPLB crashes at TP8 on v0.31.0 (#60455) | - | No gain over TP2 for fit | [36] |
| SGLang pipeline parallel + `SGLANG_PP_LAYER_PARTITION` | Yes | Yes since #39720; needs the unmerged sm_120 attention integration | PP3 on 3× RTX PRO 6000 about 42 tok/s with patches (jtillyt, claimed in an issue comment); PP4 on 4× RTX 6000D GSM8K 49/50 | Only path that splits layers 96/72; weights must fit without offload | [48] |

- Pipeline hand-off size (estimate): mHC stages pass the widened hidden state, `hc_mult` 4 × 4096 × 2 bytes = 32,768 bytes per token in BF16; at batch 1 each decode step sends one message on the 74 µs latency floor measured on this workstation [48][L2]
- TP2 all-reduce floor (estimate): about 2 all-reduces per layer × 45 layers × 74 µs = 6.7 ms per decode step through NCCL host shared memory (no P2P under WSL2) [L2]
- WSL2 prerequisites recorded on this workstation for multi-process NCCL: `NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0`, `/dev/shm` remounted to 4 GiB, `VLLM_WSL2_ENABLE_PIN_MEMORY=1` [L2]
- The community TP2 stacks assume P2P: ormandj validated "working P2P/IPC"; the local-inference-lab preset sets `NCCL_P2P_LEVEL: SYS` and B12X PCIe one-shot all-reduce. Whether those all-reduce paths start without P2P was not checked [59][63]
- The only GLM-5.3-Flash report under WSL2 is SGLang issue #39302 (single RTX PRO 6000, Windows 11 + WSL2, SGLang 0.5.19): every DSA backend failed before the native NoPE kernels existed. The same reporter later booted a pruned NVFP4 checkpoint on one RTX PRO 6000 with #38430 and FlashInfer main, operating system not restated, output quality "still degraded" [43][44]

### Fit estimate on this workstation

Inputs:

- Usable VRAM: PRO 6000 69.9 GiB while the other project's process runs, 94.6 GiB without it; PRO 5000 68.8 GiB after a 2 GiB display reserve [L1]
- Pinned copy rates: 56.7 GB/s PRO 6000 alone, 28.8 GB/s PRO 5000; with both links busy the PRO 6000 falls to 44.1 GB/s [L1]
- Checkpoint sizes from each repository's `model.safetensors.index.json` (C5): FP8 305.8 GiB, `RedHatAI` NVFP4 184.2 GiB, `nvidia` NVFP4 190.4 GiB, `RadixArk` NVFP4 189.0 GiB, `local-inference-lab` NVFP4-Spark 174.7 GiB, `ormandj` W4A16 165.8 GiB, `amd` Quark MXFP4 172.4 GiB, AWQ W4A16 177.7 GiB
- Non-expert weights, MTP layer excluded: FP8 15.5 GiB; `RedHatAI` NVFP4 18.0 GiB (BF16 non-expert tensors) (estimate: total − routed experts − MTP experts)
- GPU overhead per card for 262,144-token context, one or two sequences, CUDA graphs and workspace: 10 GiB (estimate; the KV and KDA state above total about 2.2 GiB)
- vLLM applies one `--gpu-memory-utilization` fraction to every rank and checks it against each GPU's free memory at startup; with 26 GiB held on the PRO 6000 the highest passing fraction is about 0.73, which limits the PRO 5000 rank to about 52.3 GiB (DeepSeek report; whether `--kv-cache-memory-bytes` avoids the check was not verified) [L2]
- UVA reads are assumed to reach the copy-engine rate (optimistic). GPU compute and MTP are excluded, so each bound is an upper limit

| Layout | Experts on GPU | Experts in pinned host memory | Host bytes per decode token | PCIe bound, batch 1 | Type |
|---|---|---|---|---|---|
| vLLM TP1, PRO 6000, NVFP4, other process running | 41.9 GiB | 117.6 GiB (74%) | 3.51 GB over x16 → 62 ms | ≤ 16 tok/s | estimate |
| vLLM TP1, PRO 6000, NVFP4, PRO 6000 free | 66.6 GiB | 92.9 GiB (58%) | 2.77 GB → 49 ms | ≤ 20 tok/s | estimate |
| vLLM TP2, PRO 6000 + PRO 5000, NVFP4, PRO 6000 free (fraction 0.95 → 68.1 GiB on the PRO 5000 rank) | 98.2 GiB | 61.3 GiB (38%) | 0.91 GB per rank; PRO 5000 at 28.8 GB/s → 32 ms, plus 6.7 ms all-reduce floor | ≤ 26 tok/s | estimate |
| vLLM TP2, NVFP4, other process running (fraction ≤ 0.73 → 52.3 GiB on the PRO 5000 rank) | 66.7 GiB | 92.8 GiB (58%) | 1.38 GB per rank → 48 ms, plus 6.7 ms | ≤ 18 tok/s | estimate |
| vLLM TP1, PRO 6000, FP8 | 44.4-69.1 GiB | 214.4-239.1 GiB (76-84%) | 6.40-7.13 GB → 113-126 ms | ≤ 8-9 tok/s | estimate |
| vLLM TP2, FP8 | 69.2-100.8 GiB | 182.8-214.3 GiB (64-76%) | 2.73-3.20 GB per rank → 95-111 ms on the PRO 5000 | ≤ 8-10 tok/s | estimate |
| SGLang PP2 uneven, NVFP4, copy-per-forward offload | 100.7-125.4 GiB | 34.1-58.8 GiB (9-15.5 layers) | whole offloaded banks every step: 36.6-63.1 GB → 0.65-1.1 s | ≤ 1-1.5 tok/s | estimate |

- No full 4-bit checkpoint fits the pair without offload: after overhead the pair holds 118.7 GiB with the other process running and 143.4 GiB without it, against 165.8-190.4 GiB of weights. Measured TP2 ranks hold 81.44 GB (75.8 GiB, HelixML, W4A16) and about 88.5 GiB (teslaxwayne, NVFP4), both above the PRO 5000's 68.8 GiB [22][62]
- Expert-pruned NVFP4 checkpoints exist that fit in VRAM: `autotrust/GLM5.3-Flash-E192-DGX-Spark` (123.3 GiB) and `-E224` (141.1 GiB). With SGLang PP2 and the PRO 6000 free, E192 fits (estimate); pruning quality is outside this report [C5]
- The TP2 NVFP4 row with the PRO 6000 free is the only datacenter-engine layout above the 18.9 tok/s that FreeToken was estimated to reach for DeepSeek V4.1 Flash on the PRO 6000 alone; it needs about 61 GiB pinned (46.84 GiB proven on this host) and depends on vLLM's MoE kernels reading host memory through UVA, which was not verified for the sm_120 NVFP4 kernels [L1][L3]
- Speculative decoding verifies several tokens that read the union of their experts; on an offloaded layout MTP is not expected to raise the bound (estimate, same reasoning as the DeepSeek report) [L2]

## Deployments with measured numbers

All rows are native Linux unless stated; none runs under WSL2 or on a 72 GB card.

| Deployment | Hardware | Engine and build | Parallelism | Checkpoint | Speculation | Results | Measured by | Source |
|---|---|---|---|---|---|---|---|---|
| ormandj v0.6.1 TP2 | 2× RTX PRO 6000 Max-Q, 250 W, PCIe Gen4, P2P | SGLang community image (main + carried PRs, FlashInfer main) | TP2/EP1 | `ormandj` W4A16 NVFP4-K32 (165.8 GiB) | MTP 3/1/4 | C1 192.0 mean / 181.8 median tok/s, C4 391.1; cold prefill 6,086-6,160 tok/s (32K-128K); GSM8K 97.0% | ormandj (2026-10-11) | [59] |
| ormandj v0.6.1 TP4 | 4× RTX PRO 6000 Max-Q, 250 W | same | TP4/EP1 | Official FP8 | MTP 3/1/4 | C1 230.5 / 211.0, C4 433.8; prefill 10,166-10,476 tok/s; 1,025,012-token prompt recall 7/7 | ormandj | [59] |
| local-inference-lab Spark TP2 | 2× RTX PRO 6000 Workstation, stock clocks | vLLM fork image `karmic-kraken-beta-20260922`, B12X attention and MoE | TP2/DCP2 | `local-inference-lab` NVFP4-Spark (174.7 GiB) | MTP3 | C1 186.5 tok/s, C4 403.1; 32K prefill 10,919 tok/s; KV 3.5-4 GiB per GPU | local-inference-lab | [63] |
| local-inference-lab TP4 | 4× RTX PRO 6000 Max-Q, VRAM +6000 MHz | same | TP4 | `local-inference-lab` NVFP4 | MTP3 / DFlash2 K7 | C1 281.3 / 229.0 tok/s, C8 897.6 / 702.6; 32K prefill 13,816 | local-inference-lab | [64] |
| HelixML TP2 | 2× RTX PRO 6000 Server Edition | SGLang ormandj v0.4.3 + parser fix | TP2 | `ormandj` W4A16 | adaptive EAGLE 5/1/6 | C1 153.5 aggregate (164.8 median per stream), C4 388.2; prefill 5,817-5,961 tok/s (8K-64K) | HelixML (2026-09-14) | [62] |
| HelixML TP4 day zero | 4× RTX PRO 6000 Server Edition | SGLang community image | TP4/EP4 | `LibertAIDAI` NVFP4 (181.3 GiB) | off / adaptive EAGLE | C1 63.7 tok/s off, 82.8 with EAGLE; C8 183.8 | HelixML | [61] |
| 0xSero bundle | 4× RTX PRO 6000 | SGLang `glm-5.3-flash` image + 6 patches | TP4/EP4 | `LibertAIDAI` NVFP4 | NEXTN 5 steps | about 143 tok/s (low effort) and 208 tok/s (default) single stream | 0xSero (claimed in README) | [60] |
| 0xSero bundle, MarkSight | 4× RTX 6000D 85 GB | same | TP4/EP4 | NVFP4 | MTP 5 | 123-134 tok/s single stream, about 780 tok/s at 16 streams; recall to about 1.03M tokens | MarkSight (2026-10-15) | [43] |
| lucifer1004, PR #55277 | 4× RTX PRO 6000 | vLLM + #55277, FlashInfer source rev `dc04f50c` | TP4 | `nvidia` NVFP4 | none | 8K/1K random: c1 99.09 tok/s output, TPOT 8.80 ms; c32 706.52; GSM8K 0.927 | lucifer1004 | [20] |
| tmttodd | 4× RTX PRO 6000 Max-Q | vLLM `glm53-flash` image + Triton indexer overlay | TP4 | weight-only NVFP4 | none / MTP1 | C1 64.9, C4 174.4 tok/s; MTP1 120.1 (131K context, BF16 KV) | tmttodd (2026-08-28) | [22] |
| teslaxwayne | RTX PRO 6000 Max-Q + RTX PRO 6000 Workstation | vLLM `glm53-flash` image + Libertai out-of-tree kernel | TP2 | `RedHatAI` NVFP4 | none | about 65 tok/s batch 1; 184,755-token KV at 163,840 context; 88.5 GiB weights per card | teslaxwayne (2026-08-31) | [22] |
| Lei-010 | 8× RTX PRO 6000 | vLLM nightly 0.30.1rc1.dev539 + FlashInfer 0.7.1rc2 | TP8 | Official FP8 | none / MTP3 | 113 tok/s single stream without MTP; 196-228 tok/s with MTP3; 12.8K prefill 3.2 s cold | Lei-010 (2026-10-02, 2026-10-06) | [22][26] |
| xzwgit | 8× RTX PRO 6000 | vLLM 0.30.1rc1.dev511 + FlashInfer main (2026-10-01) | TP8 | Official FP8 | MTP3 | random 1K/1K c1 135 tok/s, TPOT 7.26 ms | xzwgit | [26] |
| jtillyt | 3× RTX PRO 6000 Max-Q | SGLang `glm-5.3-flash` image + mHC PP fix + FlashInfer from source | PP3/TP1 | `LibertAIDAI` NVFP4 | - | about 42 tok/s | jtillyt (claimed in an issue comment) | [48] |
| Reference, datacenter | 4× B200 | TensorRT-LLM (PR #19136) | TP4/EP4 | Official FP8 | none / MTP3 | 180 / 389 tok/s per user at C1 (1K/1K) | PR author | [54] |

No published run on an RTX 5090 was found. The search results also returned aggregator pages (contextstudios.ai) that repeat the local-inference-lab and 0xSero figures; the table cites the primary sources.

## Related recipes outside this scope

The relayed request asked to check Strata and other recipes. These items surfaced during the search and are listed without evaluation:

- Strata: `lte-ai/GLM-5.3-Flash-Strata-Q2Q3-Experts` requantizes the Unsloth UD-Q2_K_XL experts to Q2_K gate/up and Q3_K down (120.9 GB full, 95.5 GB REAP-224, 63.2 GB REAP-50) for the LightTransport Strata fork; the card reports 23.1 tok/s at 2K on an RTX 5060 Ti 16 GB with 128 GB DDR4 (measured by the publisher). These are 2-bit-class checkpoints and stay excluded [67]
- KTransformers / SGLang-kt with CPU experts on the FP8 checkpoint (goldvet, 2× L40S, 44.2 tok/s) [68]
- ExLlamaV3 / TensorFold EXL3 packs (`turboderp/GLM-5.3-Flash-exl3` 2.05-4.05 bpw, `Mia-AiLab` 4 bpw 175.7 GB at 61.8 tok/s on 2× DGX Spark) run outside vLLM; no `vllm-exl3` support for `glm5_next` was confirmed (the `vcruz305/GLM-5.3-Flash-EXL3-K2` card returned HTTP 401) [69]
- NVIDIA Dynamo recipe: SGLang on B200/GB200 and vLLM on H200/GB200 only [70]

## Open questions

1. Whether stock vLLM v0.31.0 (FlashInfer 0.7.0.post1) has the MTP 0% acceptance defect on sm_120, or whether 0.7.0.post1 already carries the 0.7.1rc2 fix
2. Whether vLLM's sm_120 NVFP4 MoE kernels (FlashInfer CUTLASS, b12x) read UVA-mapped host memory correctly and at what rate on this WSL2 host
3. The WDDM pinned-memory cap on this host above the 46.84 GiB proven so far, against the 61-93 GiB the TP2 layouts need
4. Which MoE backend vLLM selects for the FP8 checkpoint on sm_120 today (DeepGEMM with UE8M0 requantization, or Triton), and its accuracy effect
5. Whether the community TP2 all-reduce paths (B12X PCIe one-shot, custom all-reduce) start without GPU peer access under WSL2
6. Whether SGLang PR #38430 merges, which would give SGLang an upstream sm_120 path and make its uneven pipeline parallelism usable

## Sources

Web sources, all read on 2026-10-16:

1. Model card - https://huggingface.co/zai-org/GLM-5.3-Flash
2. `config.json` - https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/config.json
3. Hugging Face API - https://huggingface.co/api/models/zai-org/GLM-5.3-Flash
4. Safetensors index and shard 3 header - https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/model.safetensors.index.json and https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/model-00003-of-00062.safetensors
5. vLLM recipe (page and YAML) - https://recipes.vllm.ai/zai-org/GLM-5.3-Flash and https://github.com/vllm-project/recipes/blob/main/models/zai-org/GLM-5.3-Flash.yaml (GLM-5.3 DGX Station offload entry read from the same page data)
6. vLLM release notes v0.29.0, v0.30.0, v0.31.0 - https://github.com/vllm-project/vllm/releases/tag/v0.30.0 and https://github.com/vllm-project/vllm/releases/tag/v0.31.0
7. vLLM model registry - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/registry.py (lines 121, 425-427, 694)
8. vLLM GLM-5.3-Flash model - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/glm5next/common/model.py
9. vLLM GLM-5.3-Flash attention and indexer - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/glm5next/common/attention.py and https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/glm5next/nvidia/sparse_indexer.py
10. vLLM KDA module and FlashKDA build - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/glm5next/common/kda.py and https://raw.githubusercontent.com/vllm-project/vllm/main/cmake/external_projects/flashkda.cmake
11. vLLM CUDA platform - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/platforms/cuda.py (lines 134-138, 304-322, 347-356, 691-698)
12. vLLM FlashInfer sparse MLA backends - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/attention/backends/mla/flashinfer_mla_sparse.py and https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py
13. vLLM FlashInfer utilities - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/utils/flashinfer.py (lines 441-473)
14. vLLM DeepGEMM utilities and pin - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/utils/deep_gemm.py and https://raw.githubusercontent.com/vllm-project/vllm/main/cmake/external_projects/deepgemm.cmake
15. vLLM FP8 MoE oracle and DeepGEMM experts - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/layers/fused_moe/oracle/fp8.py (lines 79-145) and https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py (lines 170-188)
16. vLLM pipeline-parallel gate - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/config/model.py (lines 1556-1563) and https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/interfaces.py (lines 817-853)
17. vLLM UVA offloader - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/offloader/uva.py and https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/utils/platform_utils.py (lines 51-57)
18. vLLM `requirements/cuda.txt` on main and v0.31.0 - https://raw.githubusercontent.com/vllm-project/vllm/main/requirements/cuda.txt and https://raw.githubusercontent.com/vllm-project/vllm/v0.31.0/requirements/cuda.txt
19. vLLM PR #53906, GLM-5.3-Flash support - https://github.com/vllm-project/vllm/pull/53906
20. vLLM PR #55277, NoPE sparse MLA on SM120 - https://github.com/vllm-project/vllm/pull/55277
21. vLLM PR #55738, NoPE sparse prefill - https://github.com/vllm-project/vllm/pull/55738
22. vLLM issue #53963, SM120 NoPE sparse MLA (with TP2/TP4/TP8 field reports) - https://github.com/vllm-project/vllm/issues/53963
23. vLLM issue #55773, `pe_dim` assert - https://github.com/vllm-project/vllm/issues/55773
24. vLLM issue #57578 - https://github.com/vllm-project/vllm/issues/57578
25. vLLM issue #57932 - https://github.com/vllm-project/vllm/issues/57932
26. vLLM issue #59724, MTP acceptance on SM120 - https://github.com/vllm-project/vllm/issues/59724
27. vLLM issue #55757 - https://github.com/vllm-project/vllm/issues/55757
28. vLLM issue #54150 - https://github.com/vllm-project/vllm/issues/54150
29. vLLM issue #57087 - https://github.com/vllm-project/vllm/issues/57087
30. vLLM issue #55569 - https://github.com/vllm-project/vllm/issues/55569
31. vLLM issue #54775 - https://github.com/vllm-project/vllm/issues/54775
32. vLLM issues #56605, #56868, #61157 - https://github.com/vllm-project/vllm/issues/56605, https://github.com/vllm-project/vllm/issues/56868, https://github.com/vllm-project/vllm/issues/61157
33. vLLM issue #41063, DeepGEMM SM12x tracking - https://github.com/vllm-project/vllm/issues/41063
34. vLLM PRs #57512 and #58157 - https://github.com/vllm-project/vllm/pull/57512 and https://github.com/vllm-project/vllm/pull/58157
35. vLLM PRs #58305, #54929, #54976 - https://github.com/vllm-project/vllm/pull/58305, https://github.com/vllm-project/vllm/pull/54929, https://github.com/vllm-project/vllm/pull/54976
36. vLLM issue #60455, EPLB crash - https://github.com/vllm-project/vllm/issues/60455
37. vLLM issue #56896 - https://github.com/vllm-project/vllm/issues/56896
38. Commit history of the SM120 sparse backend - https://github.com/vllm-project/vllm/commits/main/vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py
39. vLLM issue and PR search "GLM-5.3-Flash" and "GLM-5.3 SM120" - https://github.com/vllm-project/vllm/issues?q=GLM-5.3-Flash
40. SGLang cookbook, GLM-5.3-Flash - https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.3-Flash
41. SGLang release notes v0.5.20 and v0.5.21 - https://github.com/sgl-project/sglang/releases/tag/v0.5.20 and https://github.com/sgl-project/sglang/releases/tag/v0.5.21
42. SGLang PR #36507 - https://github.com/sgl-project/sglang/pull/36507
43. SGLang issue #37813, SM120 tracking (with fsadj and MarkSight comments) - https://github.com/sgl-project/sglang/issues/37813
44. SGLang issue #39302 - https://github.com/sgl-project/sglang/issues/39302
45. SGLang issue #37105 - https://github.com/sgl-project/sglang/issues/37105
46. SGLang issue #42012 - https://github.com/sgl-project/sglang/issues/42012
47. SGLang issue #39063 - https://github.com/sgl-project/sglang/issues/39063
48. SGLang issue #36906 and PR #39720 - https://github.com/sgl-project/sglang/issues/36906 and https://github.com/sgl-project/sglang/pull/39720
49. SGLang PR #41335 - https://github.com/sgl-project/sglang/pull/41335
50. SGLang PRs #38430 and #43105 - https://github.com/sgl-project/sglang/pull/38430 and https://github.com/sgl-project/sglang/pull/43105
51. SGLang PR #40310 and offloader - https://github.com/sgl-project/sglang/pull/40310 and https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/utils/offloader.py (lines 85-95, 186-200)
52. SGLang pipeline partition - https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/distributed/utils.py
53. SGLang and vLLM search for GLM-5.3 on RTX PRO / SM120 - https://github.com/sgl-project/sglang/issues?q=GLM-5.3+SM120
54. TensorRT-LLM PR #19136 - https://github.com/NVIDIA/TensorRT-LLM/pull/19136
55. TensorRT-LLM PR #20127 - https://github.com/NVIDIA/TensorRT-LLM/pull/20127
56. TensorRT-LLM releases (v1.4.0rc0) - https://github.com/NVIDIA/TensorRT-LLM/releases
57. FlashInfer releases and tags (v0.7.0rc3, v0.7.1, v0.7.2) - https://github.com/flashinfer-ai/flashinfer/releases and https://github.com/flashinfer-ai/flashinfer/tags
58. FlashInfer PR #4802, SM120 sparse MLA rework with GLM53_NOPE - https://github.com/flashinfer-ai/flashinfer/pull/4802
59. ormandj, sglang-glm53-flash-sm120 README and BENCHMARKS - https://github.com/ormandj/sglang-glm53-flash-sm120 and https://raw.githubusercontent.com/ormandj/sglang-glm53-flash-sm120/main/BENCHMARKS.md
60. 0xSero, glm-5.3-flash-sglang-sm120 README - https://github.com/0xSero/glm-5.3-flash-sglang-sm120
61. HelixML, GLM-5.3-Flash on RTX PRO 6000 Part 1 - https://deploy.helix.ml/blog/glm53-flash-on-rtx-pro-6000-part-1
62. HelixML, Running GLM-5.3-Flash on 2, 4 or 8 RTX PRO 6000 GPUs - https://deploy.helix.ml/blog/glm53-flash-tp2-rtx-pro-6000
63. local-inference-lab, GLM-5.3-Flash on two 96-GB GPUs - https://github.com/local-inference-lab/rtx6kpro/blob/master/models/glm-5.3-flash-spark-tp2.md
64. local-inference-lab, GLM-5.3-Flash TP4 - https://github.com/local-inference-lab/rtx6kpro/blob/master/models/glm-5.3-flash.md
65. Quantized checkpoint indexes - https://huggingface.co/{nvidia,RedHatAI,RadixArk,local-inference-lab,ormandj,amd,autotrust}/…/resolve/main/model.safetensors.index.json (repository names in the Fit estimate inputs)
66. Hugging Face model search "GLM-5.3-Flash" - https://huggingface.co/api/models?search=GLM-5.3-Flash&limit=200
67. lte-ai, GLM-5.3-Flash-Strata-Q2Q3-Experts card - https://huggingface.co/lte-ai/GLM-5.3-Flash-Strata-Q2Q3-Experts
68. Hugging Face discussion 38, FP8 on 2× L40S + EPYC 9845 - https://huggingface.co/zai-org/GLM-5.3-Flash/discussions/38
69. EXL3 cards - https://huggingface.co/turboderp/GLM-5.3-Flash-exl3 and https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold
70. NVIDIA Dynamo recipe - https://docs.nvidia.com/dynamo/dev/recipes/glm-5-3-flash.md

Hugging Face reads (commands run 2026-10-16):

- C1 - `curl -sL https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/config.json` then `python3 -I -c "import json; c=json.load(open('config.json')); …"`
- C2 - `curl -sL "https://huggingface.co/api/models/zai-org/GLM-5.3-Flash"`
- C3 - `curl -sL -r 0-7 https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/model-00003-of-00062.safetensors` (header length 175,048 bytes), then `curl -sL -r 8-175055 <same URL>` and a dtype count over the JSON header
- C4 - `curl -sL https://huggingface.co/zai-org/GLM-5.3-Flash/resolve/main/model.safetensors.index.json` (`metadata.total_size`)
- C5 - `curl -sL "https://huggingface.co/<repo>/resolve/main/model.safetensors.index.json"` for each quantized repository, reading `metadata.total_size`

Local sources (paths relative to `/home/lab/workspace/learning/projects/gpu-benchmark`):

- L1 - rig survey of 2026-10-16: `reports/research/deepseek-v41/01-rig-survey.md` (usable VRAM, pinned copy rates, both-links-busy rates, 46.84 GiB pinned proven)
- L2 - DeepSeek V4.1 datacenter-engine report: `reports/research/deepseek-v41/02-datacenter-engines.md` (FlashMLA and DeepGEMM upstream support, DeepEP, WSL2 NCCL prerequisites, rounds E23-H74 all-reduce floor 74 µs and E24-H85 TP2 at about 0.5x one card, the single `--gpu-memory-utilization` fraction limiting the PRO 5000 to about 52 GiB while 26 GiB are held on the PRO 6000, speculative-decoding reasoning on offloaded layouts)
- L3 - DeepSeek V4.1 checked estimates as given in the task brief and `reports/research/deepseek-v41/04-verify-rank{2,3,4}.md`: FreeToken 18.9 tok/s on the PRO 6000 alone, vLLM + EXL3 23.3, ik_llama.cpp 22.5

<!-- complete -->
