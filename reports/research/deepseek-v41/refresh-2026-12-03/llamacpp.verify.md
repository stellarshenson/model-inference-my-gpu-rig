# llamacpp.md verification - 2026-12-03

Re-fetched on 2026-12-03: llama.cpp PR #31086 and the other cited PRs and issues through the GitHub API; master `c1d37466` through `git ls-remote` and raw master (`src/models/deepseek41.cpp`, `src/llama-kv-cache-dsv4.cpp`, `conversion/deepseek41.py`, `common/arg.cpp`, `common/common.h`, `tools/server/README.md`); the Unsloth GGUF repository API, its Engram README and run guide; the mrfakename and ISTA-DASLab repository APIs and READMEs; the shi3z and hanxiao reports; the ik_llama.cpp README and issue and PR metadata; issue #31385 with its comments; and the vramneeded page. The GGUF header measurements were re-run from the first-shard downloads in `/tmp/ggufhdr` with the local parser. The report is not rewritten.

## CONFIRMED

- Support verdict: PR #31086 "model: DSV4.1 flash" merged 2026-10-25T01:43Z by am17an; master is `c1d374661d60cfe7c5902daa29324c1c70aa4b1a`; master carries `deepseek41` with Engram, the dedicated KV cache (`src/llama-kv-cache-dsv4.cpp`) and DSpark (`DeepseekV41DSparkModel`, `--dspark`). #28696 and #30817 are closed unmerged on 2026-10-27; #33316 is open (created 2026-11-29); #33510 and #33495 merged 2026-12-02 and 2026-12-03
- Exact commands: every server flag exists and matches master (`--ple/--shard FNAME,...`, `-fit off`, `-fa on`, `--n-cpu-moe`, `-ot`, `--load-mode mmap`, `--lazy-mode on`, `--no-cache-prompt`, `--jinja`, `--mmproj`); the download names, the 9 shard paths, the `engram/...-Q6_K.gguf_file` name, `mmproj-F16.gguf` and revision `dfcee0ec...` match the HF repo; the build flags match the r9 recipe, and 13.2.86 is the r0 nvcc baseline
- Sizes: UD-Q4_K_XL 500.71 GB over 9 shards, UD-Q3_K_XL 485.07 over 8, UD-IQ3_XXS 394.74 over 7, UD-IQ3_S 423.63 over 8, UD-Q8_K_XL 508.38 over 9; Engram Q6_K 161.28, Q5_K 135.17, IQ4_NL 110.60, MXFP8 202.76; mrfakename Q3_K_M 347.27, Q4_K_M 444.74, Q8_0 507.95; ISTA IQ1_M 120.72, IQ2_XS 155.23, IQ2_XXS 138.24
- Measured composition reproduced from the headers: UD-Q4_K_XL MXFP4 288.778 GB over all 40 layers (7.2194 GB each) plus MXFP8 Engram 202.758; UD-Q3_K_XL and UD-IQ3_XXS type totals match every figure in the report, including 8.71 GB IQ2_S on layers 2-4, 14.51 GB IQ2_S on layers 0-4 and 41.26 GB of IQ2 types; the 10, 11 and 13 layer placements and the 72.19, 76.23 and 77.89 GB sums reproduce
- Dates and metadata: unsloth sha `dfcee0ec...`, created 2026-10-17, last modified 2026-11-15, 1,177,963 downloads; mrfakename `1df54e7...`, 2026-10-18, README lists #28696 commit 2076412 as its converter; ISTA `65d53bc...`, 2026-10-28
- Measured anchors: shi3z 2026-10-31, 37.20 t/s at -ncmoe 9, 14.51 at 40, 34.92 at 10, prefill 213, build 5047748, CUDA 12.9, 97,887 MiB; hanxiao 76.0 / 67.7 t/s and 679 / 691 prefill with --n-cpu-moe 12, q4_0 KV, build b12858-mix-86f7dbf; dashuyige 2026-11-17, 55-65 t/s gibberish on 8x RTX PRO 6000, all 9 shard hashes verified, --fit off mandatory for the common_fit_params assert
- ik state: #2519 open with last comment 2026-10-15; #2611 closed 2026-10-07; #2455 merged 2026-09-21; the README warns against -rtr for hybrid CPU/GPU MoE; #3055 is open and loads the ple.* layout
- Decode arithmetic: the low and high component sums reproduce exactly, the central values 14.4, 15.4 and 19.3 are the harmonic means, and the dense bytes 9.73 and 8.19 and expert byte splits match the measured layer sizes
- Quality claims: Unsloth states "IQ3 variants reach 94.6-96.8% agreement" and a 0.3 pp wiki1100 / 0.2 pp long17k gap for UD-Q4_K_XL against UD-Q8_K_XL; vramneeded states 98.2% for UD-Q4_K_XL and 94.6% for UD-IQ3_XXS

## CORRECTED

- ik_llama.cpp PR #2545 (vision) merged 2026-09-28T06:35Z, not 2026-10-06
- ik_llama.cpp PR #2853 (--ngram-file) merged 2026-11-08T06:43Z, not 2026-11-19
- ik_llama.cpp PR #3055 was created 2026-11-30T20:42Z, not 2026-12-01
- llama-server `-np/--parallel` default is -1 (auto), not 1; `common.h` holds 1, but `arg.cpp` sets -1 for `LLAMA_EXAMPLE_SERVER`
- "The only published file that both keeps every tensor at or above 3 bits and is convertible" is too strong: UD-Q8_K_XL (508.4 GB, 9 shards) also has no tensor below 3 bits (BF16 non-expert weights, MXFP4 experts, MXFP8 Engram) and the same Q6_K `--ple` swap applies. It fails host-RAM fit (473.5 GiB against 447-449 GiB), not the bit floor, so UD-Q4_K_XL is the only such file that also fits, not the only published one

## REFUTED

- None. The support verdict, the exact commands, the checkpoint sizes and the measured anchors stand

<!-- complete -->
