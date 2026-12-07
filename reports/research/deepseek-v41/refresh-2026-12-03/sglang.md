# SGLang for DeepSeek V4.1 Flash-1017 on sm_120 - refreshed 2026-12-03

Every source in the list at the end was read on 2026-12-03. Labels: **measured** (by whom and on what), **claimed** (stated by a source without a published method), **estimate** (derived here; the arithmetic is shown).

## Verdict

- **Supported on this rig: no.** The engine now supports this checkpoint on sm_120, but only on 4 or 8 cards of 96 GB. On one RTX PRO 6000 the non-Engram weights are about 307.5 GB against 95.6 GiB (102.7 GB) of VRAM, 3.0x over capacity (estimate: 510.31 GB checkpoint minus 202.8 GB of Engram tables). On the PRO 6000 plus the PRO 5000 (96 + 72 GB nominal) an even two-stage split needs 153.8 GB per stage: 1.6x over the 96 GB card and 2.1x over the 72 GB card (estimate: 307.5 / 2). Under WSL2 there is also no peer-to-peer, but capacity blocks the pair before P2P matters
- **Exact install or run path (requires a host with 8x 96 GB cards; not runnable here).** Image `lmsysorg/sglang:nightly-dev-20261119-6b374a55`, the first nightly with PR #45261 (merged 2026-11-18), which SM120 needs to start the model. Flags from the official RTX PRO 6000 cell:
  `sglang serve --trust-remote-code --model-path deepseek-ai/DeepSeek-V4.1-Flash-1017 --tp 8 --ep-size 8 --engram-config '{"placement": "cpu", "replication": "per_node"}' --enable-deepseek-v4-fp4-indexer --context-length 262144 --mem-fraction-static 0.70 --fp8-gemm-backend flashinfer_cutlass --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --cuda-graph-max-bs-decode 128 --max-running-requests 128 --chunked-prefill-size 8192 --reasoning-parser auto --tool-call-parser auto --host 0.0.0.0 --port 30000`
  with `NCCL_P2P_LEVEL=SYS NCCL_MIN_NCHANNELS=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (claimed by the SGLang cookbook, read 2026-12-03)
- **No reduced-card path exists in SGLang.** `--enable-paged-experts` is single-GPU and requires the triton or Marlin MoE runner (SGLang doc string, main, read 2026-12-03), while V4.1 on SM120 runs `flashinfer_mxfp4`; the routed-expert `--cpu-offload-gb` path for DeepSeek-V4 is PR #49829, still open. There is no layer-split or expert-offload route for this checkpoint on 1 or 2 cards
- **Single-user decode on sm_120: measured on multi-card hosts, never on one card.** The model cannot load on one card, so no one-card tok/s exists. On 8x RTX PRO 6000 Server Edition the cookbook measures 160-303 tok/s for a single request of 512 output tokens at 20K-120K prompt tokens with DSpark, and about 34 tok/s at the default 1M context with `--tp 8 --ep-size 8` and no other flags. On 4x RTX PRO 6000 at 275 W the sybil-solutions kit measures 196.4-231.6 tok/s for one request across 512-500K prompts
- **Concurrency: yes, continuous batching by default.** The batch cap is `--max-running-requests` (128 in the official RTX PRO 6000 cell), with `--chunked-prefill-size 8192`, `--cuda-graph-max-bs-decode 128`, `--schedule-policy` default `fcfs`, and `--max-queued-requests` for the queue. Measured 2,592 and 4,271 output tok/s at 32 and 128 concurrent requests on 8 cards (1K in / 1K out, cookbook)
- **Verdict by case.** One PRO 6000: no, capacity 3.0x over. Two cards under WSL2 (96 + 72 GB): no, capacity 2.1x over on the smaller stage, and no P2P. Four 96 GB cards on native Linux: yes, community kit measured. Eight 96 GB cards: yes, official recipe measured

## Changes since 2026-10-16

- **V4.1 model code reached SGLang releases.** The `deepseek_v41` model path is present in the source of v0.5.21 (2026-10-02), v0.5.22 and v0.5.23 (2026-11-02, the latest release); v0.5.19 and v0.5.20 have none (measured from the raw tags). The official cookbook still says no release can serve V4.1 and pins a nightly (claimed, read 2026-12-03). The new dependency for SM120 is PR #45261, merged 2026-11-18, after v0.5.23
- **Official RTX PRO 6000 SM120 recipe added.** PR #51410, "[Doc] cookbook: Add an RTX PRO 6000 recipe for DeepSeek-V4.1", merged 2026-11-19. It serves the 1017 checkpoint on eight 96 GB cards, TP8 + EP8, PCIe only, Engram on the host, and carries the measured numbers above (claimed by the cookbook; merge date from GitHub)
- **Issue #31578 was already closed before 2026-10-16.** It was auto-closed 2026-09-21 as completed by inactivity. The error was avoided by PR #30272 (merged 2026-07-18), which added the `not get_platform().is_sm120` condition to `_use_sparse_prefill`; current main still has that condition (read 2026-12-03). SM120 prefill therefore never calls `flash_mla_sparse_fwd`; it takes the non-sparse prefill path. Native sparse-prefill support on SM120 was not added, and is not needed for the model to serve
- **PR #39179 never merged.** It closed unmerged 2026-09-18, before the 2026-10-16 check. V4.1 prefill context parallelism continued through PR #40333, "[Feat] [NVIDIA] deepseek-v4.1: Support prefill CP with BCG in PD serving (2/N)", merged 2026-11-16
- **FlashInfer topk-1152 gap: calibration added, kernel not the issue.** The SM120 plan serves any width at or above `min_topk`; commit `a6bdb09` (authored 2026-09-15) added 1152 to `_DECODE_DSV4_TOPKS` so the crossover sweep covers the shape, with the test shape `(16, 1152)` described as "DeepSeek-V4.1-Flash production shape: TP4 shard of 64 heads at topk=1152". PR #5244 (topk 1152 plus 128-token secondary pages) is open, not merged. Issue #5690 (page_block_size=32 for V4.1 two-tier compressed layers) closed as completed via PR #5914. vLLM issue #56837 remains open, but its author found the 1152 width came from vision padding (128 + 1024), and vLLM #57152 plus FlashInfer 0.7.0rc3 (runtime top-k) address it. SGLang's SM120 path does not depend on FlashInfer sparse MLA: it uses `flash_mla_with_kvcache_sm120` and DeepGEMM FP4 paged MQA logits
- **0xSero repository renamed and pinned to the 1017 weights.** It is now `sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000`. The last commit, 2026-10-17, pins checkpoint revision `1bae0e10`. The only branch is `main`. It is a deployment kit on an SGLang image digest, with `runtime/flash_mla_sm120.py` as the adapted file and `adapter/row_store.cpp` as the Engram row cache, not an SGLang patch branch. The README requires "four available 96 GB RTX PRO 6000 GPUs" and the launcher hardcodes `--tp 4 --ep-size 4`. The measured tables were recorded on the earlier checkpoint revision; the README says results that predate 2026-10-17 used the earlier revision, and the sweep commits are dated 2026-09-10
- **New SGLang paged experts do not apply.** The LMSYS blog of 2026-12-02 introduces `--enable-paged-experts`. It was tested only on DeepSeek-V4-Flash-0731 (167 GB, 13.0 tok/s on a 16 GB RTX 5070 Ti), is single-GPU, supports no TP, EP or speculative decoding, and requires the triton or Marlin MoE runner. V4.1 and DSpark are not covered
- **Adjacent, not merged:** vLLM PR #59846 adds SM120 decode of V4.1's own KV records with FlashInfer DSv4.1 sparse MLA; it is open (read 2026-12-03)

## Facts

| Item | Value | Label |
|---|---|---|
| Checkpoint `deepseek-ai/DeepSeek-V4.1-Flash-1017` | 510.31 GB, 84 files on main, last modified 2026-11-10; revision `1bae0e1088993b9b82de08f59de5be5a34e42170` dated 2026-10-17T05:46:55Z with 83 files | measured, Hugging Face API |
| Engram tables | about 189 GiB (202.8 GB), movable to host with `--engram-config '{"placement": "cpu", "replication": "per_node"}'` | claimed, cookbook and 0xSero README |
| Non-Engram weights | 510.31 - 202.8 = about 307.5 GB | estimate |
| One RTX PRO 6000 VRAM | 95.6 GiB total (102.7 GB) | assumed rig fact |
| Two-card VRAM | 96 + 72 = 168 GB nominal (156.5 GiB); at the 90% fill limit about 141 GiB usable | assumed rig fact; estimate |
| Official sm_120 recipe | 8x 96 GB, TP8 + EP8, `--context-length 262144`, `--mem-fraction-static 0.70`, DSpark block 5, `--max-running-requests 128` | claimed, cookbook |
| Official measured decode | 160-303 tok/s single request (512 tokens, 20K-120K prompt, DSpark); 2,592 / 4,271 output tok/s at 32 / 128 concurrent (1K in / 1K out); about 34 tok/s at 1M with `--tp 8 --ep-size 8` defaults | measured, cookbook |
| 0xSero measured decode | 196.4-231.6 tok/s single request; 599.7-747.7 tok/s total at C8, 4x RTX PRO 6000 at 275 W, DSpark | measured, sybil-solutions README |
| 0xSero launch | `--tp 4 --ep-size 4`, `--chunked-prefill-size`, `--max-running-requests`, `--cuda-graph-max-bs-decode`, `--min-free-slots-delay 1`, DSpark block 5; base image `lmsysorg/sglang@sha256:c4ca6511...` | measured from `boot.py` and `Dockerfile` |
| Paged experts | single GPU; experts must run on the triton or Marlin MoE runner; decode graphs up to K // top_k requests | claimed, SGLang `arg_groups/fields/exec_.py` |
| SGLang batching | continuous batching by default; `--max-running-requests`, `--max-queued-requests`, `--chunked-prefill-size`, `--cuda-graph-max-bs-decode`, `--schedule-policy` default `fcfs` | measured from SGLang source |
| WSL2 peer-to-peer | none; the official recipe uses `NCCL_P2P_LEVEL=SYS` for PCIe P2P across sockets on native Linux; the 0xSero kit requires native x86-64 Linux | claimed by cookbook and kit; prior local measurement E24-H85 |

## Open questions

1. Will SGLang extend paged experts to the V4.1 MoE runners (`flashinfer_mxfp4` / MegaMoE)? That is the only mechanism found that could make one PRO 6000 viable. Host RAM is tight: about 296 GB of routed experts plus 189 GiB of Engram is 485 GiB of the 503 GiB present, so an NVMe tier would be required
2. Will a release after v0.5.23 include PR #45261 and the 8-card recipe, and will SGLang ever validate a TP2/EP2 layout on a 96 + 72 GB pair? Capacity says no without expert offload: 307.5 GB of non-Engram weights against 168 GB
3. Will `--cpu-offload-gb` routed-expert offload (PR #49829, open) merge and support V4.1? Estimate: about 140 GB offloaded per token at 50 GB/s is 2.8 s per token, 0.36 tok/s, not a usable serving path
4. Do the 0xSero 4-card numbers change on the 1017 checkpoint? The published sweep predates the 1017 pin
5. Does FlashInfer PR #5244 merge, and does SGLang adopt it? SGLang's current SM120 path uses its own `flash_mla_with_kvcache_sm120` and the DeepGEMM FP4 indexer, so the FlashInfer sparse-MLA row width may not matter to SGLang at all

## Sources (URL, read 2026-12-03)

- SGLang DeepSeek-V4.1 cookbook - https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx (raw: https://raw.githubusercontent.com/sgl-project/sglang/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx)
- SGLang V4.1 config snippet (RTX PRO 6000 cell) - https://raw.githubusercontent.com/sgl-project/sglang/main/docs/src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx
- SGLang issue #31578 - https://github.com/sgl-project/sglang/issues/31578
- SGLang PR #30272 - https://github.com/sgl-project/sglang/pull/30272
- SGLang PR #39179 - https://github.com/sgl-project/sglang/pull/39179
- SGLang PR #40333 - https://github.com/sgl-project/sglang/pull/40333 (merge date from GitHub search results)
- SGLang PR #45261 - https://github.com/sgl-project/sglang/pull/45261
- SGLang PR #51410 - https://github.com/sgl-project/sglang/pull/51410
- SGLang PR #39914 (open) - https://github.com/sgl-project/sglang/pull/39914
- SGLang PR #49829 (open, `--cpu-offload-gb` routed experts) - https://github.com/sgl-project/sglang/pull/49829
- SGLang `deepseek_v4_backend.py` at main - https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/layers/attention/deepseek_v4_backend.py
- SGLang `arg_groups/fields/exec_.py` at main (paged experts) - https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/arg_groups/fields/exec_.py
- SGLang `arg_groups/fields/schedule.py` at main (max-running-requests) - https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/arg_groups/fields/schedule.py
- SGLang releases, latest v0.5.23 published 2026-11-02 - https://github.com/sgl-project/sglang/releases
- SGLang source tags v0.5.19 to v0.5.23 - https://raw.githubusercontent.com/sgl-project/sglang/v0.5.23/python/sglang/srt/models/deepseek_v4.py
- Hugging Face model API, DeepSeek-V4.1-Flash-1017 - https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017?blobs=true
- Hugging Face revision 1bae0e10 - https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/revision/1bae0e1088993b9b82de08f59de5be5a34e42170
- sybil-solutions (formerly 0xSero) deployment - https://github.com/sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000
- 0xSero README - https://raw.githubusercontent.com/sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000/main/README.md
- 0xSero launcher `boot.py` - https://raw.githubusercontent.com/sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000/main/boot.py
- 0xSero Dockerfile - https://raw.githubusercontent.com/sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000/main/Dockerfile
- FlashInfer commit a6bdb09 (topk 1152 calibration) - https://github.com/flashinfer-ai/flashinfer/commit/a6bdb09181c906bcf3422dedaf5e1f5fd25d98dd
- FlashInfer PR #5244 (open) - https://github.com/flashinfer-ai/flashinfer/pull/5244
- FlashInfer issue #5690 (closed completed via PR #5914) - https://github.com/flashinfer-ai/flashinfer/issues/5690
- vLLM issue #56837 (open; root cause in vision padding) - https://github.com/vllm-project/vllm/issues/56837
- LMSYS blog, paged experts, 2026-12-02 - https://www.lmsys.org/blog/2026-12-02-paged-experts

<!-- complete -->
