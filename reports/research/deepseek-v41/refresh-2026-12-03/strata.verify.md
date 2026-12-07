# Strata report verification - 2026-12-03

Verdict: CORRECTED. The support verdict, both exact commands, the engine package size and every date checked match the sources. Three size/content claims are wrong and two set lists are incomplete.

Sources re-fetched 2026-12-03: GitHub API for Niko1221/Strata (repo, releases, commit f1fce328, issues, PR), raw `docs/DEEPSEEK41.md` at main and v0.2.13, `setup.py` and `src/dsv41/ds4_main.cpp` at v0.2.13, the v0.2.24 release assets and `strata-feed.json`, the HF API for ISTA-DASLab, prometheusAIR, unsloth and deepseek-ai, and ggml-org/llama.cpp.

## CONFIRMED

- Supported on this rig: no. At main (pushed 2026-12-02, the v0.2.24 tree) `engine/include/strata/artifact/model_family.hpp` defines only `qwen4exp`, `qwen35moe`, `hy_v4_flash` and `inkling2_loop` (plus the `inkling2` aliases), and `model_family_runs` admits only `qwen4exp`. `terminal/strata_control/retired.py` refuses arch `deepseek41`, engine `strata-dsv41`, the model names and the published file names. `docs/DEEPSEEK41.md` at main carries the quoted text verbatim.
- Dates: v0.2.4 2026-10-24, v0.2.13 2026-11-09, v0.2.14 2026-11-15, v0.2.16 2026-11-18, v0.2.24 2026-12-02, main pushed 2026-12-02. Commit f1fce328 "DeepSeek out (7/7)" is 2026-11-11 and deletes tools/dsv41, third_party/project-maya and the dsv41 build scripts. Issue #6640 was created 2026-11-22 and is open. The #6072 maintainer comment is 2026-11-19 and matches the quoted text. #6624 and #6291 are closed not planned. PR #1518 was created 2026-10-08 and closed unmerged.
- Exact commands: `./setup.sh --family deepseek41 --model ISTA-DAS-2.00bpw` and `strata launch --family deepseek41 --model ist-das-2.25bpw --parallel 4` appear verbatim in docs/DEEPSEEK41.md at v0.2.13 (the launch line opens the `--parallel` section).
- Engine package: `strata-dsv41-0.1.59-linux-x86_64-cuda-cuda13.tar.gz`, 445,221,867 bytes, archs `sm_86`, `sm_89`, `sm_120`, `compute_120`, build id `...cuda13.0`, min driver 580.65. Exact in the v0.2.24 feed and the v0.2.13 release assets.
- Sizes: ISTA-DAS IQ1_M 120.72 GB, IQ2_XXS 138.24 GB, IQ2_XS 155.23 GB, Engram 110.60 GB (HF tree, 2026-12-03), totals 239 / 257 / 274 GB. Coder 72.1 GB model, 191 GB total, KL 0.397. UD-Q8_K_XL 508.38 GB over 9 shards, setup RAM estimate 306 GB.
- Engine flags: every flag named is in the ds4_main.cpp usage text, including `--ssd-policy lru|lfu|lfulru`, `--dspark on|off|none|auto`, `--experts N|auto` and `--parallel` (code: "--parallel takes 1 to 8").
- Throughput: about 100 tok/s for the Coder on an RTX PRO 6000 (internal, logs unpublished); 40.2 tok/s for 2.00 on an RTX 4090 48 GB with the named flags; 48 / 80 tok/s for 2.00 / 2.25 and about 59 for the Coder on 4x R9700; 13.5-29.3 tok/s for 2.25 on 5x Quadro RTX 8000 (#6389); UD-Q8_K_XL ran on 4x R9700 with 6,197 experts in VRAM and 9,163 on the CPU.
- Concurrency: 41 -> 53 -> 73 tok/s at 1 / 2 / 4 on 4x R9700 and 42 -> 52 on 2x A6000; one conversation 23.3-24.9 s with `--parallel 4`.
- The v0.2.24 feed's `dsv41` member has exactly five 0.1.59 packages with absolute URLs to the v0.2.13 release; the carry test states older controls keep the engine and "this Strata never reads the member".
- ISTA-DASLab offers no 3-bit set: the HF repo has 28 files with only IQ1_M, IQ2_XS and IQ2_XXS quant shards. prometheusAIR IQ3_XXS is 10 shards, 417.07 GB. Issue #6640 confirms the missing KV/index source layers, the missing candidate geometry (integer divide by zero), the in-shard Q8_0 Engram with no engine kernel, the four packer-side fixes at musclenet2023/chenforge-deepseek-maya, and the 2x RTX 4090 48 GB + 128 GB RAM, 96K context, 18.7-19.1 tok/s run.
- WSL2: the v0.2.13 DeepSeek page has no WSL note; the 8 GiB WDDM/WSL2 arena pin and the about 1 GB driver pin are in the Qwen-engine docs (MULTI_GPU.md, DETAILS.md); src/dsv41/ds4_model.cu:641-642 contains the quoted "these cards copy peer to peer only through the driver's staging".
- PolyStrata: the DeepSeek page is V4 Flash only, 91 GB UD-IQ2_XXS, one size, no V4.1 and no 3-bit set.
- v0.1.44.1 tag dereferences to commit 296b59d2f73c8f04a805df29c2fa97655adace78 (2026-10-14).

## CORRECTED

- UD-Q8_K_XL total: its 508.4 GB already contains the 202.8 GB n-gram (Engram) table in shard 8, and setup pins no shared Engram or drafter for it (`"shared": []`). The total is 508.4 GB, not about 627 GB; the 111 GB Engram is added only to the ISTA sets.
- v0.2.4 did not include the ISTA-DAS Coder and did not carry sm_89 code. v0.2.4 shipped ISTA-DAS 1.75 / 2.00 / 2.25 and UD-Q8_K_XL; the Coder was added in v0.2.10 (2026-11-02), and sm_89 machine code arrived in v0.2.7 (before that an RTX 40 card ran the sm_86 code).
- The retired-window set table omits Unsloth UD-IQ1_S and UD-IQ1_M, offered from v0.2.9 (2026-10-31). Both are 1-bit, so the "only set at 3 bits or more" conclusion is unaffected.
- The conversion claim is wrong: ISTA-DASLab's `convert_ds41_upstream.py` re-lays out ISTA's own GGUF quants into llama.cpp's `deepseek41` layout; it does not convert the 510.31 GB safetensors checkpoint. Upstream llama.cpp has `conversion/deepseek41.py` and `MODEL_ARCH.DEEPSEEK41` (merged 2026-10-25, per the ISTA script), and that converter is the documented safetensors path; Strata's vendored converter still writes `deepseek4`.
- The 28-file count for ISTA-DASLab is right, but the enumerated list covers 18 files. The other 10 are `.gitattributes`, `README.md`, `chat_template.jinja`, `exp_probs_b_vl.f32`, three tensor-allocation files, `banner.png`, `banner.webp` and the benchmark plot.
- Concurrent-answer identity: bit-identical answers are documented on the DGX Spark and 2x RTX A6000 (12 combinations), not on 4x R9700; the 4x R9700 figures are throughput only.
- The engine flag list is not exhaustive: the usage text also lists `--expert-profile`, `--profile-readonly`, `--no-expert-cache`, `--threads`, `--dspark-block`, `--dspark-conf` and `--vision-resident`.
- The GLM sentence is imprecise: the tree also has the separate `conversion/chatglm.py` converter; the conclusion (no GLM family, engine or model entry) holds.

## REFUTED

- None of the load-bearing claims. The support verdict, both exact commands, the 445,221,867-byte package and every release date match the sources. The corrections above change individual values, not the verdict.

<!-- complete -->
