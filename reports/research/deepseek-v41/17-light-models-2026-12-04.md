# Light open-weight models: the AA v5.0.2 ladder, rig fit and the next candidate

2026-12-04. Question: which light open-weight models score within 2 points of DeepSeek V4.1 Flash-1017 (AA 32) and above the Qwen4-35B tier while fitting this rig? Answer: none, because the only light model that clears the score and the tier has no proven fit. The next candidate is GLM-5.3-Flash on the 96+72 GB pair.

This report applies the corrections in `tmp/workflows/deepseek-v41-light-models/verify.md` to `scan.md`. The corrections that change a reading are the version labels on 28.6 and 27.8 (both v5.0.1; v5.0.2 displays 28 for both), the AA capture date (the snapshot is 2026-11-23; 2026-12-04 is the read date), the ERNIE GGUF citation and llama.cpp status, Raon-1 mini's MMLU-Pro (76.5, not 82.7) and AA-LCR (unsourced), the Qwen4 BF16 and Unsloth sizes, and the GLM pair spares (27.9 and 48.6 GiB on the free pair, not 2.2 and 23).

Baseline: DeepSeek V4.1 Flash-1017, 763B total / 16B active, MIT, released 2026-10-17. Served here with llama.cpp on the ISTA-DASLab IQ2_XS 2.25 bpw set, `--n-cpu-moe 20`, one RTX PRO 6000: 30.51 tok/s single-stream maximum / 25.53 mean and 109.8 tok/s aggregate at 32 requests, measured here 2026-12-03. Its AA Intelligence Index is 32 on v5.0.2 (32.6 on the v5.0.1 capture; the local record rounds to 32).

Definitions: LIGHT = total parameters below 350B (the Star Colonel's definition, 2026-12-04). AA = Artificial Analysis Intelligence Index v5.0.2 as displayed on the AA pages read 2026-12-04; the v5.0.1 exact decimal comes from the 2026-11-23 leaderboard capture where it differs. The Qwen4-35B tier is taken as AA 28: Qwen4-35B-A3B has no AA row, and its vendor chart places it at the Qwen3.8-Flash-Next tier, which reads 28. Labels: **measured here** = this workstation, date given; **reported** = named third party on named hardware; **vendor** = model card or vendor run; **estimate** = arithmetic in the cited local report; **AA** values are external.

## Ladder

Light models with an AA v5.0.2 index at or above 24, sorted. Gaps use the v5.0.2 display; the v5.0.1 exact decimal is shown where it differs. AA effort is not uniform: the v5.0.1 capture lists Qwen3.8-Flash-Next at thinking, GLM-5.3-Flash at max and MiMo-V2.6-Flash at thinking; the Qwen and MiMo pages state no effort.

| Rank | Model | Total / active | AA v5.0.2 | v5.0.1 exact | Source | Gap to 32 | Gap to 28 |
|---:|---|---:|---:|---:|---|---:|---:|
| 1 | ERNIE 5.5 Flash Preview | 280B / 14B | 31.3 | n/a | AA v5.0.2 value from the 2026-12-02 @L1vsun post; AA page 404 | -0.7 | +3.3 |
| 2 | Qwen3.8-Flash-Next | 180B / 6B (AA 176B) | 28 | 28.6 | AA v5.0.2 page; exact from the v5.0.1 capture | -4.0 | 0 |
| 3 | GLM-5.3-Flash | 321.3B / 16.74B (AA 320B / 18B) | 28 | 27.8 | AA v5.0.2 page; exact from the v5.0.1 capture | -4.0 | 0 |
| 4 | MiMo-V2.6-Flash | 309B / 15B | 27 | 26.7 | AA v5.0.2 page; exact from the v5.0.1 capture | -5.0 | -1.0 |
| 5 | Hy4 Flash | 220B / 12B | 24 | n/p | AA v5.0.2 page | -8.0 | -4.0 |
| ref | DeepSeek V4.1 Flash-1017 (baseline, not light) | 763B / 16B | 32 | 32.6 | AA v5.0.2 page; exact from the v5.0.1 capture | 0 | +4.0 |

Reading notes:

- ERNIE is the only light model above 28. Its 31.3 is 0.7 below DeepSeek and 3.3 above the Qwen4 tier, but the value comes from a 2026-12-02 X post because AA's model page returns 404, and its per-bench row and 2026-11-26 evaluation date are unverified
- Both 28s: Qwen3.8 is 28.6 on v5.0.1 and GLM is 27.8, so one is 0.6 above the line and one 0.2 below; v5.0.2 displays 28 for both, and both sit at the Qwen4 tier
- Ling-3.2-air (124B / 5.5B, 23) is the first light model below the 24 cut; MiMo-V2.6-Flash (27) is the nearest light miss of 28

No AA index:

| Model | Total / active | Evidence | Placement |
|---|---:|---|---|
| Qwen4-35B-A3B | 35B / 3B, plus a 20B n-gram table and 2B MTP (56.8B file) | Vendor: DeepSWE 61.8 against Qwen3.8's 58.7; trails GPQA 86.9 against 91.7, TB 4.1 21.2 against 24.2, FrontierCode 16.1 against 27.1, AA-Briefcase 1486 against 1567 | At the Qwen3.8 tier, AA 28 |
| KRAFTON Raon-1 mini | 28.8B / 4.3B | Vendor: AIME 2026 96.7, GPQA 86.0; MMLU-Pro 76.5 in the preview article, not 82.7; AA-LCR 67.3 has no source | No composite; not placed |
| DeepSeek V4 Flash 0731 | 284B / 13B | Retired 2026-09-10; the AA v5.0.2 deprecated page has no composite, per-bench HLE 38.6, GPQA 90.8, SciCode 50.3, AA-LCR 79.7 | Superseded checkpoint at the Qwen3.8 / GLM tier, not above ERNIE |

## Fit and recipes

Rig: one RTX PRO 6000 96 GB (97,887 MiB, 82-84 GiB usable); the RTX PRO 5000 72 GB (73,415 MiB) adds up to a 165.3 GiB pair when free; WSL2, no GPU peer-to-peer, so every two-card recipe is a layer split.

| Model | Path and size | Engine | Speed, label | Fit |
|---|---|---|---|---|
| Qwen3.8-Flash-Next | Strata IQ3_S 88.8 GB download (83.6 GB main + 5.2 GB MTP) | Strata v0.1.44.1, sm_120 build | 187.1 tok/s median (166.3-250.0), 180.9 in the 5-turn agent session, first token 0.20 s - measured here 2026-10-16 | One card, 58,456 MiB at 262,144 tokens, 155 s startup. vLLM NVFP4 135.3 GB at 89.3-101.6 and FreeToken 135.3 GB at 87.2 - measured here. Out by the 2026-12-04 decision |
| GLM-5.3-Flash | llama.cpp UD-Q3_K_XL 147.5 GB (137.4 GiB) | llama.cpp with MTP PR #29928 | 53.3 tok/s central (45.0-65.3) on the free pair, 24.8 on one card - estimate | Pair; 27.9 GiB spare on the free pair, 2.2 GiB if the other project holds 26 GiB; keep `-ub 512` |
| Qwen4-35B-A3B | FP8 39.7 GB + 20.5 GB host n-gram table; 4-bit 20.5-24.7 GB; 3-bit 17.2-19.4 GB; Unsloth per-quant 21.3-62.3 GB plus a 41.0 GB engram file | vLLM day-0 (Blackwell/Hopper), llama.cpp, Ollama, MLX-VLM, LiteRT-LM, Unsloth | 514 tok/s at 1 request, 336 at 4 on one B300 with FP8 - reported, 288 GB card, not this rig; none measured here | One card, comfortable; out with Qwen |
| KRAFTON Raon-1 mini | BF16 57.6 GB (53.6 GiB) or Q4_K_M | KRAFTON vLLM fork (upstream PR #64217 closed unmerged), KRAFTON llama.cpp branch, MLX | 2.18x with DFlash2 on one B300 - vendor; no absolute tok/s, none on 96 GB-class | One card by size; fork-only engine |
| Hy4 Flash | Maya-XS 44.8 GB plus a 63.4 GB n-gram table on SSD | Project Maya | None recorded | Fits by size; WSL2 support not stated; quality 24 |
| ERNIE 5.5 Flash Preview | MXFP4 155 GB (144.4 GiB) official; Q3_K_M 141.56 GB (131.8 GiB) community | vLLM 0.32.0 + plugin, SGLang; llama.cpp is an unmerged draft | None measured here; the M5 Ultra 43.9 / 538 tok/s figures are unverified | No clean fit: 20.9 GiB pair spare is below the vendor 288 GB / 2 x B200 192 GB floor; Q3_K_M plausible but unbenchmarked; IQ2_XXS 81.8 GB fits one card but is community and reported broken |
| MiMo-V2.6-Flash | Not priced in the scan | Not established | None | 309B; no recipe |

- GLM alternatives: EXL3 125.3 GB at 64.1 tok/s pair / 36.7 one card (estimate, 48.6 GiB pair spare); Maya-M 116 GB at 81.0 tok/s on one card plus 20-30 GB host RAM (reported; OS not stated; Maya states Not WSL2)
- Only Qwen3.8-Flash-Next has a measured speed on this rig; every other figure is reported, vendor or an estimate
- The measured Qwen3.8 recipe is report 14's Strata block, kept as the reference recipe; the GLM command is in the Answer

## Answer

No light model meets all three conditions.

- ERNIE 5.5 Flash Preview is the only light model within 2 points of DeepSeek's 32 and above the Qwen4 tier: 31.3 is 0.7 below DeepSeek and 3.3 above the tier
- Its fit is unproven: the official MXFP4 checkpoint is 144.4 GiB, which leaves 20.9 GiB of the 165.3 GiB pair but is below the vendor floor of one 288 GB GPU or 2 x B200 192 GB; the community Q3_K_M path is unbenchmarked and the 2-bit path is reported broken
- Qwen3.8-Flash-Next and GLM-5.3-Flash sit at the Qwen4 tier, not above it, and 4 points below DeepSeek
- MiMo-V2.6-Flash (27) and Hy4 Flash (24) are below the tier

Exclusions:

- Qwen3.8-Flash-Next is out by the Star Colonel's 2026-12-04 decision rejecting ACC-SERVE-1: DeepSeek first, Qwen out for now, to reopen when Qwen returns to scope. This removes the only light model with a measured recipe on this rig
- Qwen4-35B-A3B was released on the scan day and is not named in that decision; it is a Qwen model, so it stays out while the Qwen exclusion stands
- MiniMax-M3.1-Flash is ruled out for the 93% AA-Omniscience hallucination rate; at 428B total it fails the light definition before the score is considered

The next candidate is GLM-5.3-Flash, 28 on v5.0.2 (27.8 on v5.0.1), at the Qwen4 tier and 4 points below DeepSeek. It has the highest score among light models that fit and are not excluded. Download 147.5 GB UD-Q3_K_XL, free the RTX PRO 5000, and expect 53.3 tok/s single-stream central (45.0-65.3, estimate), 1.75x the DeepSeek baseline's 30.51 and below the Qwen3.8 measured 187.1.

```bash
CUDA_VISIBLE_DEVICES=0,1 /home/lab/src/llama.cpp/build/bin/llama-server \
  -m /home/lab/models/glm53-flash/UD-Q3_K_XL/GLM-5.3-Flash-UD-Q3_K_XL-00001-of-00004.gguf \
  -ngl 99 -sm layer -ts 59/41 -ub 512 -c 262144 -fa on --jinja \
  --spec-type draft-mtp -np 4 \
  --host 127.0.0.1 --port 8080 --alias glm-5.3-flash
```

- `-ub 512` avoids open issue #28282 (illegal memory access on sm_120); the `-ub 2048` setting fails
- The pair has 27.9 GiB spare on the free 165.3 GiB budget and 2.2 GiB if the other project holds 26 GiB on the PRO 6000
- A one-card candidate below the bar: Hy4 Flash (24, four below the tier); Qwen4-35B-A3B is the comfortable one-card fit but is out with Qwen

## Sources

Local, read 2026-12-04:

- `tmp/workflows/deepseek-v41-light-models/scan.md` and `verify.md` - the scan and its corrections
- `reports/research/deepseek-v41/14-alternatives-2026-12-04.md` - Qwen3.8, GLM-5.3-Flash and MiniMax recipes, measured speeds and exclusions
- `.claude/skills/my-gpu/references/recipes/r13-qwen38-flash-next-strata.md` - Qwen3.8 Strata sizes and measured speed
- `.claude/skills/my-gpu/references/recipes/r15-deepseek-v4-flash-ista225.md` - DeepSeek baseline measurements
- `reports/research/glm-53-flash/03-fit-analysis.md` - GLM fit arithmetic and speed estimates
- `docs/acc-crit.md`, ACC-SERVE-1 - the 2026-12-04 Qwen decision

Web, read 2026-12-04:

1. Artificial Analysis, DeepSeek V4.1 Flash-1017 - https://artificialanalysis.ai/models/deepseek-v4-1-flash-1017
2. Artificial Analysis, Qwen3.8-Flash-Next - https://artificialanalysis.ai/models/qwen3-8-flash-next
3. Artificial Analysis, GLM-5.3-Flash - https://artificialanalysis.ai/models/glm-5-3-flash
4. Artificial Analysis, MiMo-V2.6-Flash - https://artificialanalysis.ai/models/mimo-v2-6-flash
5. Artificial Analysis, Tencent Hy4 Flash - https://artificialanalysis.ai/models/tencent-hy4-flash
6. AA Intelligence Index v5.0.1 leaderboard capture, snapshot 2026-11-23 - https://atlas.village.dev/benchmarks/aa-intelligence-index-v5-0-1
7. @L1vsun, 2026-12-02 post with ERNIE 5.5 Flash Preview at 31.3 on v5.0.2, as recorded in `scan.md` source S1
8. Hugging Face, Qwen4-35B-A3B - https://huggingface.co/Qwen/Qwen4-35B-A3B
9. Hugging Face, KRAFTON/Raon-1-mini - https://huggingface.co/KRAFTON/Raon-1-mini
10. Hugging Face, tencent/Hy4-flash - https://huggingface.co/tencent/Hy4-flash
11. Qwen4-35B-A3B launch coverage, 2026-12-04 - https://www.chinaz.com/ainews/32709.shtml
12. OrcaRouter, Raon-1 mini vLLM support and benchmark table - https://www.orcarouter.ai/blog/raon-1-mini-vllm-support
13. vLLM, ERNIE 5.5 Flash Preview day-0 support - https://vllm.ai/blog/2026-11-24-ernie-5-5-flash-preview
14. ERNIE 5.5 Flash Preview VRAM and quant ladder - https://dev.to/alanwest/how-to-run-ernie-55-flash-preview-locally-the-minimum-is-a-288-gb-gpu-4ag6

<!-- complete -->
