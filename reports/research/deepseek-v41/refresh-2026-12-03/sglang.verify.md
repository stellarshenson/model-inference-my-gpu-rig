# sglang.md verification - 2026-12-03

Re-fetched on 2026-12-03: the SGLang cookbook MDX and its RTX PRO 6000 config snippet, the Hugging Face model API for main and for revision `1bae0e10`, and the sybil-solutions README with `boot.py` and its commit history. Also checked on the same date: the cited GitHub PR, issue, release and commit pages, the LMSYS paged-experts blog, SGLang main source and the v0.5.19 to v0.5.23 tag files. The report is not rewritten.

## CONFIRMED

- Support verdict: the cookbook's RTX PRO 6000 cell serves the 1017 checkpoint on eight 96 GB cards, TP8 + EP8, PCIe only, Engram on the host; the four-card path is the sybil-solutions kit, not an upstream recipe. One card: 510.31 - 202.8 = 307.5 GB non-Engram against 102.7 GB VRAM = 3.0x. Two cards: 307.5 / 2 = 153.8 GB per stage = 1.6x the 96 GB card and 2.1x the 72 GB card
- Exact official command: matches the `rtxpro6000` `flash-1017` cell in `config.jsx` flag for flag and in order, including `--engram-config '{"placement": "cpu", "replication": "per_node"}'`, `--enable-deepseek-v4-fp4-indexer`, `--context-length 262144`, `--mem-fraction-static 0.70`, `--fp8-gemm-backend flashinfer_cutlass`, DSpark block 5, `--cuda-graph-max-bs-decode 128`, `--max-running-requests 128` and `--chunked-prefill-size 8192`. The env list is exactly `NCCL_P2P_LEVEL=SYS`, `NCCL_MIN_NCHANNELS=16`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The image `lmsysorg/sglang:nightly-dev-20261119-6b374a55` is named the first nightly with #45261
- Hugging Face sizes and dates: 510,311,062,017 bytes = 510.31 GB; 84 files on main; lastModified 2026-11-10T02:22:56Z; revision `1bae0e1088993b9b82de08f59de5be5a34e42170` dated 2026-10-17T05:46:55Z with 83 files
- sybil-solutions: requires four 96 GB RTX PRO 6000 GPUs; all cases run at 275 W each; Engram tables about 189 GiB; single-request decode 196.4 to 231.6 tok/s and C8 total 599.7 to 747.7 tok/s; revision `1bae0e10` pinned in the README and `boot.py`; `boot.py` hardcodes `--tp 4 --ep-size 4`, `--min-free-slots-delay 1` and DSpark block 5; base image digest `c4ca651192...`; `runtime/flash_mla_sm120.py` exists in the repository
- Dates: #45261 merged 2026-11-18; #51410 merged 2026-11-19; #40333 merged 2026-11-16; #39179 closed unmerged 2026-09-18 (`mergedTime` null, `closedTime` 2026-09-18T09:55:45Z); #30272 merged 2026-07-18; issue #31578 auto-closed 2026-09-21T00:31:20Z by GitHub Actions for inactivity; v0.5.21 released 2026-10-02 and v0.5.23 on 2026-11-02; the sybil-solutions last commit is 2026-10-17 and the sweep commits are 2026-09-10
- Source claims: `_use_sparse_prefill` still carries `not get_platform().is_sm120`; the `enable_paged_experts` docstring says single GPU, triton or Marlin MoE runner, decode graphs up to K // top_k; `schedule_policy` defaults to `fcfs`; tags v0.5.19 and v0.5.20 contain no `deepseek_v41`, while v0.5.21, v0.5.22 and v0.5.23 do; FlashInfer `a6bdb09` was authored 2026-09-15 and adds 1152 to `_DECODE_DSV4_TOPKS` plus `(16, 1152)` with the TP4-shard comment; #49829 and vLLM #59846 are open; FlashInfer #5244 is open and #5914 is merged with #5690 linked

## CORRECTED

- Paged-experts test coverage: the report says the LMSYS blog "was tested only on DeepSeek-V4-Flash-0731". The blog also benchmarks Qwen3-Next-80B-A3B NVFP4 (48 GB, 116 tok/s), Qwen3-30B-A3B FP8 (31 GB, 113 tok/s) and Qwen3.8-Flash-Next-FP8 (186 GB, 14.9 tok/s). Right value: within the DeepSeek-V4 family only V4-Flash-0731 is covered; V4.1 and DSpark are not covered

## REFUTED

- None. The support verdict, the exact command, the checkpoint sizes and the cited dates stand

<!-- complete -->
