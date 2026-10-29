# DeepSeek V4.1 Flash - datacenter engines and kernel libraries

Researched 2026-10-16. Every web source in the Sources list was read on 2026-10-16; source files from GitHub were fetched with `curl` on the same day and are cited by URL. Local facts name the file and the command that produced them (codes L1-L7). This report extends and corrects the 2026-09-15 note `references/[research] DeepSeek V4.1 Flash.md` for vLLM, SGLang, TensorRT-LLM and the kernel libraries FlashInfer, FlashMLA, DeepGEMM and DeepEP.

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published log or method), **estimate** (derived in this report; the derivation is shown). GitHub release pages show day and month only; the year 2026 is taken from the dated commits and issues around each release.

## Summary

- No datacenter engine serves V4.1 Flash on sm_120 from a stock build on 2026-10-16. vLLM main still fails at startup on RTX PRO 6000 without PR #60762 (open, approved on 2026-10-13) [49]. SGLang main fails at attention initialisation on 8x RTX PRO 6000 (fix PR #39914 open) [52]. TensorRT-LLM merged V4.1 on 2026-10-11 and validated it on GB300 only [18]
- The two vLLM sm_120 blockers named on 2026-09-15 have changed. The top-k 1152 width was the 128-token window plus 1,024 image tokens; PR #57152 removed that widening on 2026-09-16, and FlashInfer 0.7.1 (2026-10-09) carries V4.1 sparse attention for sm_120 with runtime page sizes [1][7][23]. The reporter of the CUDA graph issue retracted "CUDA graphs unusable" on 2026-10-11: decode graphs run on sm_120; a prefill graph capture crash was reported on 2026-09-23 [2]. Both issues are still open
- SGLang issue #31578 concerns V4 Flash, not V4.1. A bot closed it for inactivity on 2026-09-21; the referenced fix (PR #30272) skips the FlashMLA sparse prefill on sm_120 instead of adding a kernel [3]
- FlashInfer is the only kernel library with V4.1 sparse attention on sm_120. FlashMLA supports SM100/SM103 only. Upstream DeepGEMM supports SM90/SM100; vLLM and SGLang ship forks with sm_120 ports. DeepEP needs NVLink [23][24][26][27][28]
- Measured V4.1 on RTX PRO 6000 cards: vLLM TP8 on 8 cards, 90.0 tok/s single stream without speculation and 187.4-273.4 tok/s with DSpark [45]; community SGLang TP4 on 4 cards, 196.4-231.6 tok/s single request with DSpark [10]; vLLM with an EXL3 3.0 bpw pack, TP2 on 2 cards, 74.4-159 tok/s [61]. No published run uses the official checkpoint on fewer than 4 cards in a datacenter engine, and none runs under WSL2
- vLLM host offload applies to this model: Engram tables in pinned host memory read over UVA (default on), and `--cpu-offload-gb` for weights (the DGX Station recipe offloads 60 GiB of routed experts) [9][36]. Under WSL2 vLLM disables pinned memory unless `VLLM_WSL2_ENABLE_PIN_MEMORY=1`; without it, startup raises "Engram CPU offload requires UVA support" [35][37][38]
- Only pipeline parallelism splits layers unevenly across cards (`VLLM_PP_LAYER_PARTITION`, `SGLANG_PP_LAYER_PARTITION`); tensor and expert parallelism shard equally, so the 72 GB card bounds both [31][41][55]. vLLM's V4.1 model code implements pipeline stages, but no V4.1 pipeline run is published. This workstation ran vLLM uneven pipeline parallelism under WSL2 in round E23-H78 (Qwen2.5-72B) [L5]
- Estimate for vLLM PP2 on the PRO 6000 + PRO 5000 with the official checkpoint: 164-188 GiB of weights plus 183-189 GiB of Engram tables in pinned host memory (347-377 GiB), and a PCIe bound of 12-14 tok/s for batch-1 decode. FreeToken on the PRO 6000 alone measured 40.5 tok/s (sibling report) [L7]. On this workstation the datacenter engines are not the leading path on 2026-10-16

## Corrections to the 2026-09-15 note

| Item | 2026-09-15 note or task brief | Found on 2026-10-16 | Source |
|---|---|---|---|
| vLLM #56837 cause | FlashInfer's SM120 decode table covers top-k 128-1024; V4.1 requests 1152 | The 1152 width is `window_size + max_image_tokens` (128 + 1024), applied even with `--language-model-only`. PR #57152 (merged 2026-09-16) sets the V4.1 image window extension to zero. A commenter states FlashInfer 0.7.0rc3 made top-k a runtime argument. The reporter has not retested; the issue is open. The reporter's card is an RTX PRO 2000, not an RTX PRO 6000 | [1][7] |
| vLLM #56892 | CUDA graph capture fails on SM120; about 1 tok/s per request in eager mode | Reporter retracted "CUDA graphs unusable" on 2026-10-11. Decode-only FULL graphs: 64.0 tok/s vs 8.2 eager (TP4, 2026-09-27). TP8 with DSpark: 120.3-165.3 tok/s single stream (2026-10-11). Prefill graph capture crash reported 2026-09-23. Issue open | [2] |
| SGLang #31578 | Open; V4 sparse prefill refuses SM120; listed for V4.1 | V4 Flash only. Closed 2026-09-21 by a bot as inactive. PR #30272 adds `not _is_sm120` to the sparse-prefill condition (bypass, not a kernel) | [3] |
| Stock vLLM on sm_120 | "lacks the SM120 decode kernel" | The kernel exists in FlashInfer ≥ 0.7.1 (#5197). vLLM main pins FlashInfer 0.7.2 since 2026-10-16. Startup still needs the block-size declaration of PR #60762 | [23][43][44][49] |
| Layer-split traffic | "a layer split moves only one hidden-state vector per token" (task brief) | vLLM's V4.1 pipeline hand-off carries `hidden_states` of shape (tokens, hc_mult = 4, 5,120) plus `pre_mix` (tokens, 4) in FP32: 4 × 5,120 × 2 B + 16 B = 40,976 B per token (estimate, BF16 hidden states) | [34][64] |
| 0xSero repository | "under native Linux" | The URL now redirects to `sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000`. It requires Linux x86-64 and does not mention WSL. Host RAM is 128 GB DDR5 | [10] |

## Engine status

| Engine | Latest release (date) | V4.1 in a release | Main or nightly | sm_120 status for V4.1 | Source |
|---|---|---|---|---|---|
| vLLM | v0.31.0 (2026-10-05); pins FlashInfer 0.7.0.post1, torch 2.13.0 | Yes: the recipe requires vLLM 0.30.0 or later, Docker only (`vllm/vllm-openai:nightly`, any nightly from 2026-09-10) | Main pins FlashInfer 0.7.2 (2026-10-16) and torch 2.14.0 (2026-10-14) | Stock startup fails without PR #60762; patched stacks serve on 4-8 RTX PRO 6000 | [4][5][9][43][44][49] |
| SGLang | v0.5.21 (2026-10-02) | No: the cookbook states "DeepSeek-V4.1 Flash support has not shipped in an SGLang release yet, so a stock pip install sglang cannot serve it" | Preview image `lmsysorg/sglang:dev-dsv41` for H200/B200/B300/GB300; V4.1 code is on main | Main fails on 8x RTX PRO 6000 (2026-09-30 report); community images serve TP4 on 4 cards | [10][11][12][52] |
| TensorRT-LLM | v1.4.0rc0 (2026-10-14, pre-release) | Not in the release notes | PR #19727 merged 2026-10-11: PyTorch backend, CSA2, Engram, mHC, DSpark; validated on GB300 at TP4/EP4 | Not documented. V4 (not V4.1) serves on SM120 through FlashInfer since PR #16224 (merged 2026-08-24). v1.4.0rc0 lists a known crash for DeepSeek MLA models on SM120 | [17][18][19][21] |

### vLLM

- Recipe, updated 2026-10-13 [9]: verified hardware is H200, B200, B300, GB200, GB300, GB200 NVL4, DGX Station GB300, MI355X, MI325X and MI300X; there is no sm_120 entry; `vram_minimum_gb: 614` (claimed)
- V4.1 items in v0.30.0 (2026-09-22) [6]: FlashMLA V4.1 record on SM100 (#56893), Mega-mHC (#56962), breakable CUDA graphs auto-enabled for V4.1 (#56349), async Engram prefetch and Engram DP sharding (#56512), DeepGEMM pinned to the vLLM fork 2.8.0 with SM120 and SM90 paged-MQA ports (#56876), DSpark under pipeline parallelism in Model Runner V2 (#50514)
- V4.1 items in v0.31.0 (2026-10-05) [5]: FlashMLA mega attention as the SM100 default (#56935), DeepGEMM sparse MQA logits in the indexer (#56254), Engram tables in host memory (#57491), Engram `wkv` sharded across TP ranks (#58678), DeepGEMM pin bump with SM120 fixes (#57218), FlashInfer 0.7.0.post1 (#58069, #59323)
- On main after v0.31.0 [44][48]: DeepGEMM 26/09/30 release with the sparse indexer adapted (#61149, merged 2026-10-13), PyTorch 2.14.0 (#52183, 2026-10-14), FlashInfer 0.7.1 (#60948, 2026-10-14), FlashInfer 0.7.2 (#61913, 2026-10-16)
- vLLM selects `DeepseekV4FlashInferSM120Attention` automatically when the device major version is 12, and rejects `FLASHINFER_MLA_SPARSE` and `FLASHINFER_MLA_SPARSE_SM120` as V4.1 backends [34]

sm_120 pull requests for V4.1 [48]:

| PR | Change | State on 2026-10-16 | Source |
|---|---|---|---|
| #57152 | Causal image SWA; removes the 1152-wide rows | Merged 2026-09-16 | [7] |
| #58560 | Keep the compressor ring out of the null KV block | Merged 2026-10-05 | [48] |
| #60762 | Declare 64-token kernel blocks for the SM120 indexer and sparse-MLA backends | Open, approved 2026-10-13; author states the landing condition (FlashInfer 0.7.1 on main) is met | [49] |
| #57292 | Fail fast when FlashInfer lacks runtime page sizes | Open | [46] |
| #59846 | Write V4.1's own 528-byte KV record on SM120; enable `nvfp4_ds_mla` there (+31% KV tokens) | Open, needs rebase | [50] |
| #60394 | FlashInfer SM120 route for the indexer's paged MQA logits | Open | [48] |
| #57388 | SM120 sparse-MLA prefill illegal memory access with DSpark | Open | [48] |
| #57028 | Fix SM120 FlashInfer serving blockers | Open | [48] |

- Stock failure with `--block-size 64`: "No common block size for 64 (FLASHINFER_MLA_SPARSE_DSV41: [128]; DEEPSEEK_V41_INDEXER: [128])"; with the default block size an assertion `block_kv == 32 or block_kv == 64` fires. Tested on 0.31.1rc1.dev158 with FlashInfer 0.7.1rc5 on 8x RTX PRO 6000; not tested on FlashInfer 0.7.1 final or 0.7.2 [49]
- Stock v0.31.0 also fails: its FlashInfer 0.7.0.post1 reports "page_block_size=32 is unsupported; decode kernels are instantiated only for page_block_size=64" [45][49]
- Reported working flag set on sm_120 [45]: `--block-size 64 --kv-cache-dtype fp8 --attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"fp8"}' --engram-config '{"cpu_offload":true}' --tokenizer-mode deepseek_v41 --language-model-only`, with DSpark through `--speculative-config '{"method":"dspark","num_speculative_tokens":5}'`. `indexer_kv_dtype` `mxfp4` raises an error on sm_120 and `indexer_sparse_logits` must be omitted. A source build of FlashInfer needs `FLASHINFER_DISABLE_VERSION_CHECK=1`; DeepGEMM needs gcc ≥ 13
- Startup cost: FlashInfer autotune on SM120 ran over 50 minutes in one report and was skipped [2]; the DGX Station recipe states 75-90 minutes for the first boot and about 7 minutes with `/root/.cache/vllm` kept (claimed) [9]; a 1M-context TP8 start took 1,002 s including 13-14 minutes of CPU compilation (measured by Lei-010, 8x RTX PRO 6000) [2]
- Open reliability item: Xid 31 faults on prefills above 35K tokens (2026-09-27, 4x RTX PRO 6000, v0.30.0) were not reproduced on the 2026-10-09 stack; the cause is not identified [2]

### SGLang

- Cookbook [12]: NVIDIA cells use `lmsysorg/sglang:dev-dsv41` (H200, B200, B300, GB300); recipe cells pin `lmsysorg/sglang:nightly-dev-cu13-20261014-684fea8a`; no sm_120 cell
- v0.5.21 (2026-10-02) lists "DeepSeek-V4.1 gets 22% faster first token on long prompts" (#40352) [11]. v0.5.20 (2026-09-18) moved the V4 sparse-MLA indexer on SM120 to DeepGEMM's paged-MQA kernel: V4 Flash decode TPOT 36.1 → 10.5 ms at batch 1 on 4x RTX PRO 6000 (claimed, #29927) [11]
- PR #39914 (SM120 candidate fallback and 64-token extra KV pages) is open. A 2026-09-30 comment reports main failing on 8x RTX PRO 6000 at attention backend initialisation, because the candidate indexer requires DeepGEMM paged sparse MQA logits, which remain SM100-only; issue #42364 reports the same on GB10 [52]
- PR #39868 (block-FP8 decode tables for RTX PRO 6000) closed unmerged; it states it is "not a claim of complete stock-main DeepSeek-V4.1 support" [53]
- sm_120 controls on main: `SGLANG_SM120_FLASHMLA_BACKEND` (`flashinfer` default, `triton`, `torch`), `SGLANG_OPT_FLASHMLA_SPARSE_PREFILL` (default on), `SGLANG_OPT_SM120_DIRECT_SWA_KV` [54]
- Field report #40877 (8x, then 4x RTX PRO 6000 Max-Q, PCIe, no NVLink): TP8/EP8 was "the only layout that starts"; DP2×TP4 failed on the vision parallelism restriction; MSCCL++, FlashInfer all-reduce fusion and prefill CUDA graph capture fail on SM120; no maintainer has replied [51]

### TensorRT-LLM

- PR #19727 (merged 2026-10-11) adds V4.1 Flash and `nvidia/DeepSeek-V4.1-Flash-NVFP4` to the PyTorch backend. Validation: GB300, TP4/EP4 with attention DP and the CUTEDSL MoE backend, GSM8K 96.36% on the NVFP4 checkpoint, DSpark acceptance length 4.0 (measured by the author) [18]
- Follow-up PRs open: #20192 (ModelingV2 V4.1 NVFP4 target for sm_103, draft) and #20202 (GB300 DSpark coverage) [20]; new-model issue #19481 is open with no comments [22]
- v1.4.0rc0 known issue: "DeepSeek MLA models on SM120/SM121 GPUs (for example RTX PRO 6000 Blackwell) may crash with an illegal memory access" when CUDA graphs capture BF16 batched matrix multiplication [19]
- Engram is implemented; its host placement is not described. v1.4.0rc0 lists "prepare DeepSeek V4 attention for sparse KV offload" [18][19]
- WSL2 support was not checked for this report

## Kernel libraries

| Library | V4.1 on sm_120 | Latest relevant release | Detail | Source |
|---|---|---|---|---|
| FlashInfer | Yes | v0.7.1 (2026-10-09): #5197 "DeepSeek-V4.1 sparse MLA runs on SM120/SM121 with a primary FP8 cache", runtime page sizes. v0.7.2 (2026-10-15): opt-in `backend="cake"` decode for the V4.1 mixed FP8/FP4 cache (#5983) and V4 NVFP4 prefill and decode (#5914, #5959) on RTX PRO 6000 and RTX 5090 | #5983 kernel geomean 2.46x vs `backend="sparse"` on RTX PRO 6000 and 2.48x on RTX 5090, 37 rows (claimed by author). #5983 does not mention vLLM or SGLang integration | [8][23][24][25] |
| FlashMLA | No | 2026-09-30 release removed Hopper and V3/V3.2/V4.0 support and changed the KV format; V4.1 kernels released 2026-09-10 | Requirement: "NVIDIA SM100 / SM103 GPU" | [26] |
| DeepGEMM | Upstream no; forks yes | Upstream news 2026-09-10 (Sparse Indexer, Mega Gate, Mega mHC) and 2026-09-30 | Upstream requires SM90 or SM100. vLLM pins its own fork with SM120 paged-MQA ports (#56876) and SM120 fixes (#57218); SGLang ships `sgl-deep-gemm` 0.2.0 | [5][6][11][27] |
| DeepEP | No | V2.5 split `ElasticBuffer` and removed NVSHMEM | "NVIDIA Hopper or newer"; NVLink intranode, RDMA internode; main does not support PCIe-only nodes. The `hybrid-ep` branch lists a PCIe kernel but names SM80/SM90; no sm_120 or WSL statement | [28][29] |

vLLM's default all2all backend is `allgather_reducescatter`, built on NCCL collectives, so expert parallelism does not depend on DeepEP [42].

## sm_120 issue tracker

| Issue | Subject | State on 2026-10-16 | Change since 2026-09-15 | Source |
|---|---|---|---|---|
| vLLM #56837 | No FlashInfer SM120 sparse-MLA kernel for (64 heads, top-k 1152); FlashMLA sparse is SM90a/SM100f only | Open | Cause restated as row widening by image tokens; #57152 merged 2026-09-16; no retest | [1][7] |
| vLLM #56892 | Low decode throughput and CUDA graphs on 8x RTX PRO 6000 | Open | Graph claim retracted 2026-10-11; decode 120.3-165.3 tok/s at TP8 with DSpark | [2] |
| SGLang #31578 | `flash_mla_sparse_fwd` refuses SM120 (V4 prefill) | Closed 2026-09-21 (bot, inactive) | PR #30272 bypass on SM120 | [3] |
| vLLM #59203 | Compressed layers with page_block_size 32 have no SM120 decode kernel (8x RTX PRO 6000 Server Edition) | Open | Serves with the #57292 or #60762 patch and FlashInfer built from main (2026-09-30) or 0.7.1rc5 | [45][49] |
| vLLM #56461 | SM120/SM121 page geometry tracking (GB10) | Open | Last status comment 2026-09-17 | [47] |
| SGLang #40877 | Field report, V4.1 on 8x RTX PRO 6000 | Open | No maintainer reply; thread moved to vLLM measurements | [51] |

## Host and CPU offload

| Mechanism | Engine and switch | What moves | V4.1 evidence | Constraint on this workstation | Source |
|---|---|---|---|---|---|
| Engram tables in pinned host memory | vLLM `--engram-config '{"cpu_offload":true}'` (default `true` on main); fields `use_thp`, `dp_shared_memory`, `embedding_across_dp` | Engram rows (FP8; 183 GiB per the recipe, 189 GiB on the DGX Station; 47.2 GiB per rank at TP4) to pinned host memory, gathered over UVA on a prefetch stream | MI355X TP4: 620.64 vs 620.61 tok/s output with offload (measured by the PR author) [32]; 4x GB200 TP4: TTFT -0.5% to -0.9% with prefetch (measured) [33]; recipe default on H200, Blackwell and AMD [9] | Needs pinned memory, which vLLM disables under WSL2 unless `VLLM_WSL2_ENABLE_PIN_MEMORY=1`; otherwise startup raises "Engram CPU offload requires UVA support". PR #56512 left pipeline parallelism "out of scope" | [32][33][35][36][37][38] |
| Engram host table | SGLang `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` (opt-in), `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared` or `per_rank` | Same tables | Cookbook: "output is bitwise unchanged", at "the cost of host RAM, a longer load, and needing huge-page backing" (claimed) | `shared` needs all ranks in one PID namespace; `per_rank` is the only layout backed by 2 MiB pages without shmem THP | [12][54] |
| Engram rows on disk | Community: 0xSero row store with a 64 GiB DDR5 cache (SGLang); nktlabs prestage patch (vLLM) | Rows read from the checkpoint shards | 0xSero TP4: 196.4-231.6 tok/s single request (measured by author) [10]. nktlabs on 2x RTX PRO 6000 with EXL3 2.0 bpw: 80.2 tok/s with prestage, 26.1 without, 113.3 with pinned RAM (diffbot) [62] | The cache disk here is a Hyper-V virtual disk at 3.3-4.2 GB/s sequential; random row reads were not measured [L6] | [10][62] |
| Weight offload, UVA | vLLM `--cpu-offload-gb N` (GiB per GPU), optional `--cpu-offload-params` | Whole parameter tensors in module order; for MoE one parameter is a layer's full expert bank. Without pinned memory the module's whole state dict is copied to the GPU on every forward | DGX Station GB300 (252 GB HBM + 496 GB LPDDR5X): Engram 189 GiB + 60 GiB routed experts in pinned host memory; 90.5 tok/s single stream, 416-423 tok/s at 16 streams; 70 GiB offload costs about 10% single-stream decode (claimed by the recipe, `nightly-dee37d89`) | vLLM warns that under WSL2 with CUDA graphs, Windows (WDDM) caps pinned memory at "roughly 50%" of physical RAM across all processes (claimed in vLLM source) | [9][30][37][39] |
| Weight offload, prefetch | vLLM `--offload-backend`, `--offload-group-size`, `--offload-num-in-group`, `--offload-prefetch-step`, `--offload-params` | Whole layers copied ahead of use | No V4.1 report found | A decode step would copy the full expert bank of each offloaded layer, 6.72 GiB (estimate: 268.9 GiB / 40 layers) | [30] |
| Per-expert hot/cold placement | vLLM + `vllm-exl3` plugin (diffbot EXL3 pack) | 4,608 of 15,360 routed experts in pinned host RAM; cold experts run on a second stream | 2x RTX PRO 6000 Max-Q: 74.4-123.8 tok/s at a 2K prompt, 159 tok/s on agentic sessions; about 230 GiB host memory, mostly pinned (measured by publisher) | Plan sized for two 96 GB cards at TP2 | [61] |
| CPU expert compute | SGLang V4.1 tree + kt-kernel (community; KTransformers issue #2213 open) | All routed experts in host DRAM, computed on the CPU; hot experts on GPU | 2x RTX 5070 Ti + 2x EPYC 7452: 27.6-28.0 tok/s decode (measured by 05yuki) | Covered in `02-hybrid-engines.md` | [58][59] |
| KV and prefix cache tiers | vLLM `--kv-offloading-backend native --kv-offloading-size`; SGLang `--enable-hierarchical-cache --hicache-ratio --hicache-write-policy write_back` | KV blocks to host memory | ambientlight 4x RTX PRO 6000: 256 GB RAM L2 HiCache, 97.82% token-weighted cache hit (3.62% from RAM), 97.9 tok/s mean per-request decode over 111 h of real traffic (measured by ambientlight) | V4.1 global KV is 890 bytes per token (claimed by DeepSeek), so these tiers serve prefix reuse, not weight fit | [9][12][13] |

## Multi-card options across 96 + 72 (+ 24) GB

The Star Colonel approved joint use of the PRO 6000 and the PRO 5000 on 2026-10-16. The PRO 4000 is excluded because another project holds 20,490 MiB on it [L1].

| Option | Uneven split | V4.1 support in code | Evidence under WSL2 on this workstation | Verdict | Source |
|---|---|---|---|---|---|
| vLLM pipeline parallel, `--pipeline-parallel-size 2` + `VLLM_PP_LAYER_PARTITION` | Yes, layer count per stage | `SupportsPP`, `make_layers` and `IntermediateTensors` in the V4.1 model; DSpark under PP since v0.30.0; Engram PR #56512 deferred PP; no V4.1 PP run published | E23-H78: Qwen2.5-72B-FP8, `VLLM_PP_LAYER_PARTITION=64,16` on PRO 6000 + PRO 4000, vLLM 0.24.0: bs=1 15.0 tok/s vs 19.2 solo (0.78x); b32 447.9 and b64 831.8 tok/s vs the 275 tok/s solo record (measured, this workstation) | The only path that uses both cards unevenly; unproven for V4.1 | [6][33][34][L5] |
| vLLM tensor parallel, TP2 | No: equal shards, so the 72 GB card bounds both ranks | Yes | E24-H85: TP2 and EP2 both about 0.5x one PRO 6000 (Qwen3-30B-A3B-FP8); E23-H74: all-reduce latency floor 74 µs (measured, this workstation) | Not recommended | [L5] |
| vLLM expert parallel, `--enable-expert-parallel` | No: experts per rank = 384 // 2 = 192 | Yes | E24-H85: EP 0.961x TP (measured, this workstation) | Not recommended | [41][L5] |
| SGLang pipeline parallel, `--pp-size` + `SGLANG_PP_LAYER_PARTITION` | Yes | With vision loaded, startup raises "V4.1 vision supports TP/EP/DP without CP or PP"; the check is skipped when `language_model_only` is set; no PP run published | Not run | Unproven | [55][56] |
| DeepEP expert parallel | Not applicable | NVLink required | No GPU peer access under WSL2 (E23-H74: `can_device_access_peer` False) | Not available | [28][L5] |

- WSL2 prerequisites recorded on this workstation for multi-process NCCL: `NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0` (otherwise "Cuda failure 999"), `/dev/shm` remounted from 64 MiB to 4 GiB (not persistent across restarts), `VLLM_WSL2_ENABLE_PIN_MEMORY=1` [L3][L5]
- A publisher with an asymmetric RTX PRO 6000 pair (Workstation + Max-Q) reports that NCCL initialisation deadlocks with P2P enabled and sets `NCCL_P2P_DISABLE=1` [63]; under WSL2 NCCL already runs without P2P on this workstation (E23-H74), so the setting costs nothing here (inference)
- Per-GPU memory fraction: vLLM compares each GPU's free memory at startup with `total × --gpu-memory-utilization`, one value for all ranks [40]. With 26,336 MiB held by another project on the PRO 6000 [L1], the highest passing value is about 0.73 (71,551 / 97,887 MiB), which limits the PRO 5000 to about 52 GiB of its 71.7 GiB (estimate). `--kv-cache-memory-bytes` sets the KV size per GPU and ignores the fraction for KV sizing [40]; whether it also skips the startup free-memory check was not verified
- Pipeline hand-off: 40,976 B per token (estimate above). At batch 1 each decode step sends one message on the 74 µs latency floor; an 8,192-token prefill chunk moves 336 MB, about 13 ms at the 25.8 GB/s busbw measured for all_reduce (estimate; send/recv was not measured) [34][L5]
- Engram placement under PP: Engram sits on layers 1 and 14 [64]; any split that gives the PRO 6000 stage 15 or more layers places both tables in the PRO 6000 process behind its Gen5 x16 link (inference from `make_layers`)
- Decoder replay under PP: vLLM turns decoder SWA bounded replay off on a stage unless that stage holds every layer from the last KV source layer to layer 39, so the first of two stages never qualifies [34]. The cookbook describes bounded replay as a prefill speed-up that shares late-layer KV from source layer 20 [12]

### Fit estimate for vLLM on the official checkpoint

Inputs:

- Non-Engram weights: 287 GiB = 476 GiB checkpoint − 189 GiB Engram (recipe figures [9]). The byte split in the 2026-09-15 note gives 281 GiB; the lower figure reduces every host total below by 6 GiB
- Main-model routed experts: 384 experts × 40 layers, each 3 × 5,120 × 2,304 values at 4.25 bits (FP4 plus one 8-bit scale per 32 values) = 17.9 MiB; 268.9 GiB in total, 6.72 GiB per layer, 112.8 MB for the 6 experts one token reads in one layer (estimate from [64]; the sibling report quotes 269 GiB [L7])
- GPU overhead per card for KV at 1M context, CUDA graphs and workspace: 20 GiB (estimate; one vLLM TP8 rank on RTX PRO 6000 reported 9.48 GiB of CUDA graphs and 16.48 GiB of KV [51])
- Usable VRAM: PRO 6000 69.9 GiB while the other project's process runs, 94.6 GiB without it; PRO 5000 68.8 GiB after a 2 GiB display reserve [L6]
- Pinned host-to-device copy rate: 56.7 GB/s PRO 6000 (Gen5 x16), 28.8 GB/s PRO 5000 (Gen5 x8) (measured, this workstation) [L2]
- `--cpu-offload-params` is assumed to restrict the offload to routed-expert weights; UVA reads are assumed to reach the copy-engine rate (optimistic); offloaded layers split evenly between stages because `--cpu-offload-gb` is one value per GPU [30][39]
- GPU compute time is not included, so each bound is an upper limit

| Layout | Weights on GPU | Weights on host | Pinned host total (+ Engram 183-189 GiB) | Host bytes read per decode token | PCIe bound, batch 1 | Type |
|---|---|---|---|---|---|---|
| PRO 6000 alone, other process stopped | 94.6 − 20 = 74.6 GiB | 212.4 GiB (about 32 layers of experts) | 395-401 GiB | 32 × 112.8 MB = 3.6 GB over x16 → 64 ms | ≤ 16 tok/s | estimate |
| PP2, other process running | 69.9 + 68.8 − 40 = 98.7 GiB | 188.3 GiB (about 28 layers, 14 per stage) | 371-377 GiB | 1.58 GB over x16 (28 ms) + 1.58 GB over x8 (55 ms) → 83 ms | ≤ 12 tok/s | estimate |
| PP2, PRO 6000 free | 94.6 + 68.8 − 40 = 123.4 GiB | 163.6 GiB (about 24 layers, 12 per stage) | 347-353 GiB | 1.35 GB over x16 (24 ms) + 1.35 GB over x8 (47 ms) → 71 ms | ≤ 14 tok/s | estimate |

- The second card raises the GPU-resident share of the experts from 21% to 30-39%, but the decode bound does not rise, because half of the remaining host reads cross the x8 link at half the rate
- DSpark verification of 6 tokens reads the union of their experts, up to 36 per layer; at the recipe's acceptance length of 3.51 [9] the host bytes per accepted token rise, so speculation is not expected to help on this path (estimate)
- All three layouts need 347-401 GiB pinned. 448.6 GiB is available [L3]. If the WDDM cap of "roughly 50%" holds and the Windows host has 512 GiB, the cap is about 256 GiB and none of the layouts starts; the physical RAM size is not visible from WSL2
- CPU-side expert compute reads host RAM at up to 149.6 GB/s (measured, this workstation) [L4], 2.6x the PRO 6000's PCIe rate; this is the reason the hybrid engines in `02-hybrid-engines.md` decode faster on one card than these estimates
- Per-expert hot/cold placement avoids most host reads (the diffbot pack keeps 30% of experts on the host at 74.4-159 tok/s on two 96 GB cards [61]), but it exists only for EXL3 packs at TP2; stock `--cpu-offload-gb` offloads whole layers

## Deployments with measured numbers

| Deployment | Hardware | OS | Engine | Parallelism | Checkpoint | Engram | Results | Measured by | Source |
|---|---|---|---|---|---|---|---|---|---|
| 0xSero / sybil-solutions | 4x RTX PRO 6000 96 GB, 275 W cap, 128 GB DDR5 | Linux x86-64 required | SGLang image digest + adapter (row store, DSpark, bounded replay) | TP4/EP4 | Official (FP4 experts, FP8 Engram) | NVMe + 64 GiB DDR5 row cache | Single request 196.4-231.6 tok/s decode with DSpark block 5 for 512-500,000 input tokens; 747.7 tok/s total at 8 requests (32,768 input); prefill 5,789-7,478 tok/s for inputs ≥ 2,048 | Repository author | [10] |
| ambientlight | 4x RTX PRO 6000 Max-Q Workstation, Threadripper PRO 7985WX, 512 GB DDR5 | Ubuntu 24.04 | `ambientlight/dsv41-sm120` image, derived from the 0xSero baseline | TP4/EP4 | Official revision fb2764a5 | NVMe + 64 GiB cache (2026-09-15); `OFFLOAD_MODE=ram` in production | Single request 73.07-83.29 tok/s decode at 32,788-200,304 input tokens, 250 W per GPU (2026-09-15); 97.9 tok/s mean per-request decode over 111 h of real traffic, average prompt 123,933 tokens (2026-09-20 to 2026-09-25) | ambientlight | [13][14][16] |
| Lei-010, vLLM TP8 | 8x RTX PRO 6000 Max-Q | Not stated | `vllm/vllm-openai:dev253-fi071rc5-dsv41` (0.31.1rc1.dev253) | TP8 | Official | Not stated | Single stream with DSpark: 165.3 tok/s at 1,997 prompt tokens, 124.3 at 344,449, 120.3-124.2 from 669K to 909K; KV pool 2,983,601 tokens (2026-10-11) | Lei-010 | [2] |
| Lei-010, vLLM TP4 A/B | 4x RTX PRO 6000 | Not stated | v0.30.0 + `FLASHINFER_MLA_SPARSE_DSV41`, block 64 | TP4 | Official | Not stated | Decode 8.2 tok/s eager, 64.0 FULL_DECODE_ONLY, 64.2 FULL graphs (2026-09-27) | Lei-010 | [2] |
| xzwgit, vLLM | 8x RTX PRO 6000 Server Edition, dual EPYC, 1,511 GB RAM | Ubuntu 22.04 | Nightly 0.30.1rc1.dev382 + #57292 + FlashInfer main + DeepGEMM main | TP8 | Official | `cpu_offload: true` | Without speculation 90.0 tok/s c1 and 301.6 c4 (1K input); DSpark 187.4-273.4 c1 and 684.0 c4 (8K); 512K single request 41.3 tok/s; GSM8K 99/100 (2026-09-30) | xzwgit | [45] |
| xzwgit, vLLM + #60762 | 8x RTX PRO 6000 | Not stated | 0.31.1rc1.dev158, FlashInfer 0.7.1rc5 | TP8 | Official | Not stated | 66.8 tok/s c1, 234.4 c4; GSM8K 91/100 | xzwgit | [49] |
| lucifer1004, vLLM + #59846 | 4x RTX PRO 6000 | Not stated | FlashInfer main with #5197 | TP4 | Official | Not stated | KV capacity 214,991 tokens (fp8) → 305,319 (`nvfp4_ds_mla`); GSM8K 0.945-0.951 | lucifer1004 | [50] |
| diffbot EXL3 3.0 bpw | 2x RTX PRO 6000 Max-Q, 300 W | Not stated (Linux implied) | vLLM `nightly-5555a2d8` + `vllm-exl3` + ExLlamaV3 | TP2, custom all-reduce off | EXL3 3.0 bpw experts (204.5 GB), int4 Engram (111 GB) | Pinned host RAM over UVA | 74.4 tok/s at a 2K prompt (2026-10-15 plan), 123.8 (2026-09-30 plan); 159 tok/s single agentic session; KL 0.0545 nats vs the original on neutral text | Publisher | [61] |
| nktlabs | 2x RTX PRO 6000, TRX50, 125 GB DDR5 | Not stated | vLLM `deepseekv41-flash-0909` + sm_120 overlay + prestage patch | Not stated | EXL3 2.0 bpw | NVMe prestage | 80.2 tok/s 1 stream, 449.7 at 8 streams (2K); GSM8K-200 97.5% | nktlabs | [62] |
| satgeze | RTX PRO 6000 Workstation + Max-Q | Not stated | vLLM + `vllm_exl3` | TP2 | EXL3 2.0 bpw, abliterated; MXINT-4 Engram (97.6 GiB) | NVMe by default | 92-94 tok/s at 2K (stock pack) | Publisher | [63] |
| 05yuki | 2x RTX 5070 Ti 16 GB, 2x EPYC 7452, 512 GB DDR4 | Linux | SGLang `dsv4.1` tree + kt-kernel | 2 GPUs, all-reduce staged in host memory | Official MXFP4 experts on CPU | NVMe + RAM cache | 27.6-28.0 tok/s decode; 576-596 tok/s prefill at 38K-114K | 05yuki | [59] |
| dbirks (plan) | 1x RTX PRO 6000, 46-48 GB RAM | Kubernetes on Talos | vLLM `deepseekv41-flash-0909` | - | Official | NVMe planned | No measurement; states "Do not design this around a giant `--cpu-offload-gb` value" | - | [60] |

No measured single-card run of the official checkpoint in vLLM, SGLang or TensorRT-LLM was found. No deployment in this table runs under WSL2.

## Open questions

1. Whether stock vLLM main starts V4.1 on sm_120 after PR #60762 merges, with FlashInfer 0.7.2 as pinned since 2026-10-16
2. The pinned-memory cap of this WSL2 host above the 46.84 GiB proven so far [L6], against the "roughly 50%" WDDM figure in vLLM's warning
3. Whether vLLM V4.1 starts and stays correct with PP2, given that Engram support for pipeline parallelism was deferred in PR #56512
4. The rate of UVA reads issued by GPU kernels on this host, against the 56.7 GB/s copy-engine rate
5. TensorRT-LLM V4.1 on sm_120 and under WSL2
6. Whether `--kv-cache-memory-bytes` avoids the per-GPU free-memory check while another project holds 26 GiB on the PRO 6000

## Sources

Web sources, all read on 2026-10-16:

1. vLLM issue #56837, DeepSeek-V4.1 on sm_120, top-k 1152 - https://github.com/vllm-project/vllm/issues/56837
2. vLLM issue #56892, V4.1 on 8x RTX PRO 6000, decode and CUDA graphs - https://github.com/vllm-project/vllm/issues/56892
3. SGLang issue #31578, SM120 `flash_mla_sparse_fwd` - https://github.com/sgl-project/sglang/issues/31578
4. vLLM releases - https://github.com/vllm-project/vllm/releases
5. vLLM v0.31.0 release notes - https://github.com/vllm-project/vllm/releases/tag/v0.31.0
6. vLLM v0.30.0 release notes - https://github.com/vllm-project/vllm/releases/tag/v0.30.0
7. vLLM PR #57152, causal image SWA for V4.1 - https://github.com/vllm-project/vllm/pull/57152
8. FlashInfer PR #5197, SM120 sparse MLA and DSv4.1 - https://github.com/flashinfer-ai/flashinfer/pull/5197
9. vLLM recipe, DeepSeek-V4.1-Flash - https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash
10. 0xSero / sybil-solutions, V4.1 on 4x RTX PRO 6000 - https://github.com/0xSero/deepseek-v4.1-flash-4x-rtx-pro-6000
11. SGLang releases - https://github.com/sgl-project/sglang/releases
12. SGLang cookbook, DeepSeek-V4.1 - https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1
13. ambientlight, rtx-pro-6000-bench - https://github.com/ambientlight/rtx-pro-6000-bench
14. ambientlight, long-call TPS baseline - https://github.com/ambientlight/rtx-pro-6000-bench/blob/main/bench/deepseek-v4.1-flash_TP4_sglang/BENCHMARK-LONG-TPS-2026-09-15.md
15. ambientlight, 400k prefill with RAM Engram offload - https://github.com/ambientlight/rtx-pro-6000-bench/blob/main/bench/deepseek-v4.1-flash_TP4_sglang/BENCHMARK-FULL-PREFILL-RAM-2026-09-16.md
16. ambientlight, production compose file - https://github.com/ambientlight/rtx-pro-6000-bench/blob/main/docker/deepseek-v41/compose.api.yaml
17. TensorRT-LLM releases - https://github.com/NVIDIA/TensorRT-LLM/releases
18. TensorRT-LLM PR #19727, Support DeepSeek-V4.1-Flash - https://github.com/NVIDIA/TensorRT-LLM/pull/19727
19. TensorRT-LLM v1.4.0rc0 release notes - https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.4.0rc0
20. TensorRT-LLM issue and PR search "V4.1" - https://github.com/NVIDIA/TensorRT-LLM/issues?q=V4.1
21. TensorRT-LLM search "DeepSeek-V4 SM120" (lists PR #16224) - https://github.com/NVIDIA/TensorRT-LLM/issues?q=DeepSeek-V4+SM120
22. TensorRT-LLM issue #19481, new model V4.1 Flash - https://github.com/NVIDIA/TensorRT-LLM/issues/19481
23. FlashInfer releases - https://github.com/flashinfer-ai/flashinfer/releases
24. FlashInfer v0.7.2 release notes - https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.2
25. FlashInfer PR #5983, SM120/SM121 V4.1 mixed-cache decode - https://github.com/flashinfer-ai/flashinfer/pull/5983
26. FlashMLA README - https://raw.githubusercontent.com/deepseek-ai/FlashMLA/main/README.md
27. DeepGEMM README - https://github.com/deepseek-ai/DeepGEMM
28. DeepEP README - https://github.com/deepseek-ai/DeepEP
29. DeepEP `hybrid-ep` branch - https://github.com/deepseek-ai/DeepEP/tree/hybrid-ep
30. vLLM engine arguments - https://docs.vllm.ai/en/latest/configuration/engine_args.html
31. vLLM `envs.py` (main) - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/envs.py
32. vLLM PR #57491, Engram tables in host memory on ROCm - https://github.com/vllm-project/vllm/pull/57491
33. vLLM PR #56512, async Engram prefetch and Engram DP sharding - https://github.com/vllm-project/vllm/pull/56512
34. vLLM V4.1 model (main) - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/deepseek_v41/nvidia/model.py
35. vLLM V4.1 Engram module (main) - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/models/deepseek_v41/common/engram.py
36. vLLM Engram configuration (main) - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/config/engram.py
37. vLLM CUDA platform, WSL2 pinned memory (main) - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/platforms/cuda.py
38. vLLM platform utilities, UVA check (main) - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/utils/platform_utils.py
39. vLLM UVA weight offloader (main) - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/offloader/uva.py
40. vLLM worker memory request and cache configuration (main) - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/worker/utils.py and https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/config/cache.py
41. vLLM expert map manager (main) - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/layers/fused_moe/expert_map_manager.py
42. vLLM parallel configuration (main) - https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/config/parallel.py
43. vLLM `requirements/cuda.txt` on main and on v0.31.0 - https://raw.githubusercontent.com/vllm-project/vllm/main/requirements/cuda.txt and https://raw.githubusercontent.com/vllm-project/vllm/v0.31.0/requirements/cuda.txt
44. vLLM commit history of `requirements/cuda.txt` - https://github.com/vllm-project/vllm/commits/main/requirements/cuda.txt
45. vLLM issue #59203, V4.1 page_block_size 32 on SM120 - https://github.com/vllm-project/vllm/issues/59203
46. vLLM PR #57292, fail fast on SM120 - https://github.com/vllm-project/vllm/pull/57292
47. vLLM issue #56461, SM120/SM121 page geometry - https://github.com/vllm-project/vllm/issues/56461
48. vLLM PR search "SM120 DeepSeek-V4.1" - https://github.com/vllm-project/vllm/pulls?q=is%3Apr+SM120+DeepSeek-V4.1
49. vLLM PR #60762, 64-token kernel blocks for SM120 - https://github.com/vllm-project/vllm/pull/60762
50. vLLM PR #59846, V4.1 KV records on SM120 - https://github.com/vllm-project/vllm/pull/59846
51. SGLang issue #40877, V4.1 field report on 8x RTX PRO 6000 - https://github.com/sgl-project/sglang/issues/40877
52. SGLang PR #39914, SM120 candidate fallback - https://github.com/sgl-project/sglang/pull/39914
53. SGLang PR #39868, block-FP8 decode for RTX PRO 6000 - https://github.com/sgl-project/sglang/pull/39868
54. SGLang `environ.py` (main) - https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/environ.py
55. SGLang pipeline partition (main) - https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/distributed/utils.py
56. SGLang DeepSeek V4/V4.1 model (main) - https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/deepseek_v4.py
57. SGLang DeepSeek V4 configuration (main) - https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/configs/deepseek_v4.py
58. KTransformers issue #2213, V4.1 Flash support - https://github.com/kvcache-ai/ktransformers/issues/2213
59. 05yuki, V4.1 Flash on dual EPYC + 2x RTX 5070 Ti - https://github.com/05yuki/dsv41-flash-dual-epyc
60. dbirks, home-k8s issue #127 - https://github.com/dbirks/home-k8s/issues/127
61. diffbot, EXL3 3.0 bpw for 2x RTX PRO 6000 - https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000
62. nktlabs, Engram disk prestage - https://huggingface.co/nktlabs/dsv41-flash-engram-disk-prestage
63. satgeze, EXL3 2.0 bpw for dual RTX PRO 6000 - https://huggingface.co/satgeze/DeepSeek-v4.1-Flash-EXL3-2.0bpw-Ablit-EngramQ4-SM120-Dual-RTX-Pro-6000
64. DeepSeek-V4.1-Flash `config.json` (`hidden_size` 5120, `hc_mult` 4, `num_hidden_layers` 40, `n_routed_experts` 384, `num_experts_per_tok` 6, `moe_intermediate_size` 2304, `engram_layer_ids` [1, 14]) - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/config.json

Source [57] establishes that `hc_pre_from_prev_sublayer` defaults to `False`, so the SGLang assertion "pre-mix hand-off across PP is not wired" does not apply to the default V4.1 forward path. Source [15] is the RAM-versus-NVMe Engram prefill comparison (5,559.73 vs 5,428.50 tok/s at 409,397 input tokens, which the author calls not statistically established).

Local sources (paths relative to `/home/lab/workspace/learning/projects/gpu-benchmark`):

- L1 - GPU memory and holders: `logs/deepseek-v41-survey-gpu.log` (`nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,...,memory.total,memory.used --format=csv`) and `logs/deepseek-v41-survey-gpu-load.log` (`timeout 6 nvidia-smi --query-gpu=timestamp,index,name,memory.used,... --format=csv -l 1`, 2026-10-16 18:53)
- L2 - pinned copy rates: `logs/deepseek-v41-survey-pcie-copy.log` (`export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1; timeout 110 /opt/conda/bin/python3 scratchpad/pcie_bw.py`), `logs/deepseek-v41-survey-pcie-copy-pro5000.log` (same method, `CUDA_VISIBLE_DEVICES=2`)
- L3 - host memory and `/dev/shm`: `logs/deepseek-v41-survey-memory.log` (`free -g`, `grep -E "MemTotal|MemAvailable|..." /proc/meminfo`, `df -h /dev/shm`)
- L4 - host RAM bandwidth: `logs/deepseek-v41-survey-ram-bw.log` (`timeout 110 /opt/conda/bin/python3 scratchpad/ram_bw.py`)
- L5 - rounds E23 and E24: `docs/experiments/quantized-inference-experiments.md` lines 106, 110, 117, 1345-1347, 1405-1406, 1513 (`grep -n -i -E "busbw|NCCL_CUMEM|/dev/shm|pipeline" docs/experiments/quantized-inference-experiments.md`)
- L6 - rig survey of 2026-10-16: `reports/research/deepseek-v41/01-rig-survey.md` (usable VRAM table, disk, pinned-memory evidence)
- L7 - sibling report: `reports/research/deepseek-v41/02-hybrid-engines.md` summary and measurement table (FreeToken 40.52 and 40.68 tok/s batch-1 decode on one RTX PRO 6000 Server Edition, measured by jason-fxz; 269 GiB routed experts)

<!-- complete -->
