# Strata (Niko1221/Strata) for DeepSeek V4.1 Flash-1017 - refreshed 2026-12-03

## Verdict
- Supported on this rig: no. Upstream Strata at v0.2.24 (release 2026-12-02, main pushed 2026-12-02) cannot load DeepSeek V4.1-Flash-1017. DeepSeek support existed only from v0.2.4 (2026-10-24) to v0.2.13 (2026-11-09) through a separate engine package, `strata-dsv41`; the commit series ending in `f1fce328` "DeepSeek out (7/7)" (2026-11-11) removed the build, packer, signing and feed generation, and v0.2.14 (2026-11-15) is the first release that refuses a DeepSeek config before start. Checks: `engine/include/strata/artifact/model_family.hpp` defines only `qwen4exp`, `qwen35moe`, `hy_v4_flash`, `inkling2_loop` and refuses every other architecture; `terminal/strata_control/retired.py` refuses arch `deepseek41`, the engine name `strata-dsv41`, the model names and the published file names; `docs/DEEPSEEK41.md` says "Strata no longer runs DeepSeek V4.1-Flash. Version 0.2.13 was the last one that set it up and started it." [6][9][11][12]
- Exact install or run path: none for current Strata. The last working path is frozen at Strata 0.2.13 plus engine `strata-dsv41-0.1.59-linux-x86_64-cuda-cuda13.tar.gz` (445,221,867 bytes, archs sm_86 / sm_89 / sm_120 / compute_120, minimum driver 580.65): `./setup.sh --family deepseek41 --model ISTA-DAS-2.00bpw`, then `strata launch --family deepseek41 --model ist-das-2.25bpw --parallel 4`. The engine flags are `--pack`, `--gpus`, `--max-context`, `--vram-experts F`, `--cpu-threads N`, `--ssd-cache GB`, `--ssd-policy lru|lfu|lfulru`, `--mmap-experts on|off|auto`, `--experts N|auto`, `--parallel N` (1-8), `--dspark on|off|none|auto`, `--prefill-chunk N`, `--reserve-mib N`, `--tp N`, `--vision on|off`. The v0.2.24 feed still carries five frozen 0.1.59 packages with absolute URLs to the v0.2.13 release, for 0.2.13 clients only; the current Terminal refuses them. [4][7][13][14][15]
- Single-user decode on sm_120: not applicable to current Strata, which has no V4.1 engine. Historical, inside the 0.2.4-0.2.13 window: about 100 tok/s claimed by the maintainer on an RTX PRO 6000 Blackwell 96 GB, sm_120, with the pruned ISTA-DAS Coder set; the run logs are unpublished ("internal measurements"). There is no measurement of the full 2.00 or 2.25 sets on a 96 GB card. The only set Strata offered at 3 bits or more is Unsloth UD-Q8_K_XL (508.4 GB, 9 shards, experts MXFP4, dense BF16), and its single-96 GB-card speed was never published (it was run on 4x Radeon R9700 32 GB). [7]
- Concurrency: current Strata cannot run V4.1 at all, so none. The retired `strata-dsv41` 0.1.59 batches concurrent requests through `--parallel N` (2-8; a larger number runs as 8), measured at 2 and 4 concurrent on 4x R9700 and 2x RTX A6000, with answers identical to solo runs. [7]

## Changes since 2026-10-16
- 2026-10-24, v0.2.4: V4.1 Flash support added, the opposite of the 2026-10-16 finding "V4.1 support unknown". A separate `strata-dsv41` engine ported from Project Maya's `maya-ds4`; sets ISTA-DAS 1.75 / 2.00 / 2.25 bpw, ISTA-DAS Coder and Unsloth UD-Q8_K_XL; CUDA packages for sm_86, sm_89 and sm_120. [3][7]
- 2026-10-27 to 2026-11-07, v0.2.7-v0.2.12: DeepSeek on Mac and DGX Spark, picture input, sm_89 packages, 128K default with 512K and 1M options, the Coder set, `--parallel`. [2][7]
- 2026-11-09, v0.2.13: last release that runs DeepSeek; DeepSeek engines 0.1.59. [4]
- 2026-11-11: commit `f1fce328631653471f56252bbcd605037c0ab5c1`, "DeepSeek out (7/7)": no DeepSeek engine built, packaged, signed or put into a feed; `tools/dsv41`, `third_party/project-maya` and the build scripts deleted; both docs pages replaced with the five-line "no longer runs" page. The next commit kept the feed member frozen for older Strata versions. [12][13]
- 2026-11-15, v0.2.14: first release that refuses DeepSeek (`retired.py` present, `strata_control/dsv41_*` modules gone). [2][11]
- 2026-11-18, v0.2.16: the engines were rewritten on Strata's own code, with no ggml and no llama.cpp matrix kernels. The deleted `dsv41` code path is not present in the new engine. [2]
- 2026-11-19: maintainer comment on issue #6072: "DeepSeek will come back to Strata soon. For now, Strata 0.2.13 is the last version that runs DeepSeek models; 0.2.14 and newer do not." Claimed, not delivered as of v0.2.24. [16]
- 2026-11-22: issue #6640 (open) documents a 3-bit community set (prometheusAIR IQ3_XXS, 417 GB) that the retired packer cannot load without packer-side fixes, and asks where the packer should live now. Re-enable requests #6624 and #6291 are closed; no PR re-adds DeepSeek. [17][18]
- 2026-12-02, v0.2.24: latest release. Supported models are Qwen3.8-Flash-Next (and variants), Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B, Tencent Hy4-Flash and Inkling-2-Mini. No DeepSeek, no GLM. [5][8]
- PR #1518 (the 2026-10-08 community port of DeepSeek V4 Flash, not V4.1) is closed as not planned. [19]

## Facts
- Supported architectures in current Strata: `qwen4exp` (Qwen3.8-Flash-Next), `qwen35moe` (Qwen3.6-35B-A3B), `hy_v4_flash` (Tencent Hy4-Flash), `inkling2_loop` (Inkling-2-Mini). `model_family_runs` admits only `qwen4exp` to the main engine; Hy4 and Inkling use their own shape engines. [9]
- `glm5next` is refused by name. The current reader unit test uses `general.architecture = "glm5next"` as its unknown-architecture fixture and expects "architecture is 'glm5next', this engine requires 'qwen4exp'". The only GLM code in the tree is the inherited GGUF converter `conversion/glm.py`; there is no GLM model family, engine or model entry. [8][10]
- The retired DeepSeek engine's architecture string was `deepseek41`. `tools/dsv41/pack_gguf.py` accepted only GGUF shards whose `general.architecture` is `deepseek41`, plus the Engram table and the DSpark drafter, and wrote a pack directory (`ds4.txt` plus files) read by `strata-dsv41 --pack`. It did not read safetensors; the official 510.31 GB checkpoint needed conversion to GGUF first (ISTA-DASLab publishes `convert_ds41_upstream.py`; Unsloth publishes the converted UD-Q8_K_XL). [7][20]
- GGUF sets Strata offered in the retired window:

| Set | Bits | Model size | Plus Engram + drafter | Total | Note |
|---|---|---:|---:|---:|---|
| ISTA-DAS IQ1_M | 1.75 bpw | 121 GB | 111 + 8 GB | 239 GB | below the 3-bit floor |
| ISTA-DAS IQ2_XXS | 2.00 bpw | 138 GB | 111 + 8 GB | 257 GB | below the 3-bit floor |
| ISTA-DAS IQ2_XS | 2.25 bpw | 155 GB | 111 + 8 GB | 274 GB | below the 3-bit floor |
| ISTA-DAS Coder | 2.00 bpw, 192 of 384 experts per layer kept | 72 GB | 111 + 8 GB | 191 GB | KL 0.397 against the original |
| Unsloth UD-Q8_K_XL | experts MXFP4, dense BF16 | 508.4 GB, 9 shards | 111 + 8 GB | about 627 GB | the only set at 3 bits or more; setup RAM estimate 306 GB |

  Sources: [7][14][20].
- Official checkpoint read: the HF ISTA-DASLab repository has 28 files: five shards each of IQ1_M, IQ2_XS and IQ2_XXS (the sixth shard of each split is the Engram), the Engram IQ4_NL file, the BF16 vision projector and the converter. That publisher offers no 3-bit set as of 2026-12-03. [20]
- A 3-bit community GGUF exists: prometheusAIR IQ3_XXS, 10 shards, 417.06 GB including in-shard Q8_0 Engram tables. The stock packer failed on it with missing `attention.kv_source_layers` / indexer source layers (startup error) and missing candidate geometry (integer divide by zero at first forward); the engine has no Q8_0 Engram kernel. Four packer-side fixes (musclenet2023/chenforge-deepseek-maya; no engine binary) make it load; the reported run was 2x RTX 4090 48 GB + 128 GB RAM, 96K context, 18.7-19.1 tok/s. [17][21]
- Forks: PolyStrata (simplexai-labs/PolyStrata, a Strata fork with a second engine for other models) runs DeepSeek V4 Flash (0731, 91 GB, UD-IQ2_XXS) and GLM 5.3 Flash. Its DeepSeek page is V4 Flash only, with no V4.1 and no 3-bit set. It is not a V4.1 path. [22]
- CUDA and sm_120: the frozen dsv41 CUDA package targets sm_86, sm_89, sm_120 and PTX compute_120, built with CUDA 13.0, minimum driver 580.65; the rig's 616.92 is above that floor. [13][14]
- WSL2: there is no DeepSeek-specific WSL2 note and no WSL2 test report in the v0.2.13 docs. The documented WSL2 limits belong to the Qwen engine: the driver pins about 1 GB (KV streaming off) and only 8 GiB of a multi-GPU expert arena is pinned under WDDM/WSL2. The dsv41 multi-GPU hand-off uses pinned host memory, not peer-to-peer ("these cards copy peer to peer only through the driver's staging"), so a single card is unaffected. [7][23]
- Concurrency: `--parallel N` accepts 1-8. Measured on 4x R9700 with 150-token answers: 41 tok/s solo, 53 tok/s total at 2, 73 tok/s total at 4; on 2x RTX A6000: 42 solo, 52 at 2. One conversation alone was unchanged (23.3-24.9 s with and without `--parallel 4` on R9700). [7]
- Throughput on other cards, all inside the retired window:

| Card | Set | Decode | Label |
|---|---|---:|---|
| RTX PRO 6000 Blackwell 96 GB | ISTA-DAS Coder | about 100 tok/s | claimed by the maintainer, internal logs unpublished [7] |
| RTX 4090 48 GB | ISTA-DAS 2.00 | 40.2 tok/s (median of 5 x 64-token answers; `--ssd-cache 108 --dspark on --dspark-conf 0.65`); 16-22 with `--dspark auto` | user report via the maintainer's doc [7] |
| 4x Radeon R9700 32 GB | ISTA-DAS 2.00 / 2.25 | 48 / 80 tok/s | claimed by the maintainer [7] |
| 4x Radeon R9700 32 GB | ISTA-DAS Coder | about 59 tok/s | claimed by the maintainer [7] |
| 5x Quadro RTX 8000 48 GB | ISTA-DAS 2.25 | 13.5-29.3 tok/s depending on expert placement and `--threads` | measured by the issue author [18] |

- No 96 GB measurement of UD-Q8_K_XL: it was run on 4x Radeon R9700 32 GB with 6,197 of 15,360 experts in VRAM, 9,163 on the CPU and about 172 GB of host RAM cached. [7]
- Historical context: Strata v0.1.44.1 (commit `296b59d2`) is the engine recipe r13 uses for Qwen3.8-Flash-Next; that model remains supported in v0.2.24. The DeepSeek path is a separate engine package and a separate code base from that recipe. [1][9]

## Open questions
- Will the maintainer's 2026-11-19 "DeepSeek will come back to Strata soon" be delivered? As of v0.2.24 the model list, the architecture registry and `retired.py` all still exclude it.
- The maintainer has published no reason for the removal. The docs and the removal commit describe the packaging changes only. Comments in #6072 and #6291 describe a dispute with Project Maya; those are user comments, not a maintainer statement.
- If DeepSeek returns, which GGUF sets will it accept? The in-tree packer demanded `deepseek41` metadata and failed on the 3-bit prometheusAIR set; only the out-of-tree chenforge packer fixes that set.
- Whether the official 510.31 GB safetensors checkpoint can be converted in-tree to a `deepseek41` pack: the converter shipped with Strata writes llama.cpp's `deepseek4` architecture, while the dsv41 packer required `deepseek41`; ISTA-DASLab's converter is the only documented path, and it was not run on this rig.
- No WSL2 run of dsv41 was reported; whether the pinned host hand-off and the RAM expert store behave the same under WSL2 as on native Linux is unmeasured.

## Sources (URL, read 2026-12-03)
1. Strata repository API summary (description, pushed_at, stars, license) - https://api.github.com/repos/Niko1221/Strata
2. Strata releases and tags - https://api.github.com/repos/Niko1221/Strata/releases and https://api.github.com/repos/Niko1221/Strata/tags
3. v0.2.4 release, DeepSeek V4.1-Flash in the Terminal - https://github.com/Niko1221/Strata/releases/tag/v0.2.4
4. v0.2.13 release - https://github.com/Niko1221/Strata/releases/tag/v0.2.13
5. v0.2.24 release - https://github.com/Niko1221/Strata/releases/tag/v0.2.24
6. docs/DEEPSEEK41.md at main - https://github.com/Niko1221/Strata/blob/main/docs/DEEPSEEK41.md
7. docs/DEEPSEEK41.md at v0.2.13 - https://github.com/Niko1221/Strata/blob/v0.2.13/docs/DEEPSEEK41.md
8. docs/MODELS.md at main - https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md
9. engine/include/strata/artifact/model_family.hpp at main - https://github.com/Niko1221/Strata/blob/main/engine/include/strata/artifact/model_family.hpp
10. engine/tests/core/gguf_geometry_test.cpp at main (glm5next fixture) - https://github.com/Niko1221/Strata/blob/main/engine/tests/core/gguf_geometry_test.cpp
11. terminal/strata_control/retired.py at main - https://github.com/Niko1221/Strata/blob/main/terminal/strata_control/retired.py
12. Removal commit f1fce328631653471f56252bbcd605037c0ab5c1, "DeepSeek out (7/7)" - https://github.com/Niko1221/Strata/commit/f1fce328631653471f56252bbcd605037c0ab5c1
13. v0.2.24 feed, strata-feed.json (frozen dsv41 0.1.59 member) - https://github.com/Niko1221/Strata/releases/download/v0.2.24/strata-feed.json
14. v0.2.13 setup.py (DeepSeek sets, RAM estimates, pins) - https://github.com/Niko1221/Strata/blob/v0.2.13/setup.py
15. v0.2.13 src/dsv41/ds4_main.cpp (engine flags) - https://github.com/Niko1221/Strata/blob/v0.2.13/src/dsv41/ds4_main.cpp
16. Issue #6072, maintainer comment dated 2026-11-19 - https://github.com/Niko1221/Strata/issues/6072
17. Issue #6640, Tensor-derived geometry fallback for DeepSeek V4.1 Flash GGUF compatibility - https://github.com/Niko1221/Strata/issues/6640
18. Issues #6624, #6291 and #6389 - https://github.com/Niko1221/Strata/issues/6624 , https://github.com/Niko1221/Strata/issues/6291 , https://github.com/Niko1221/Strata/issues/6389
19. PR #1518, DeepSeek4-Flash port (closed as not planned) - https://github.com/Niko1221/Strata/pull/1518
20. HF API, ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF - https://huggingface.co/api/models/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
21. HF API, prometheusAIR/DeepSeek-V4.1-Flash-1017-GGUF - https://huggingface.co/api/models/prometheusAIR/DeepSeek-V4.1-Flash-1017-GGUF
22. PolyStrata README and DeepSeek page - https://github.com/simplexai-labs/PolyStrata and https://github.com/simplexai-labs/PolyStrata/blob/main/docs/models/deepseek.md
23. docs/MULTI_GPU.md at v0.2.13 (8 GiB WDDM/WSL2 arena pin) and docs/DETAILS.md (WSL pins about 1 GB) - https://github.com/Niko1221/Strata/blob/v0.2.13/docs/MULTI_GPU.md

<!-- complete -->
