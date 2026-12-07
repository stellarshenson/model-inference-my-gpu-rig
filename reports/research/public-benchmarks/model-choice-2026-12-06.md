# Served-model comparison: DeepSeek V4.1 Flash-1017, Qwen3.8-Flash-Next and GLM-5.3

2026-12-06. This report collects the public benchmark scores and the measured on-rig speeds that decide `ACC-DSV-27-MODEL-CHOICE` and hypothesis `E31-H143`. It reads the workflow notes `tmp/workflows/deepseek-v41-model-choice/benchmarks.md` and `tmp/workflows/deepseek-v41-model-choice/speed.md`, and the live Artificial Analysis v5.0.2 figures carried by `reports/research/deepseek-v41/14-alternatives-2026-12-04.md`. No web access was used; the AA pages behind report 14 were read on 2026-12-04.

## Scope

- **Models** - DeepSeek V4.1 Flash-1017 (763B total, 16B active in decode), Qwen3.8-Flash-Next (180B total, 6B active) and GLM-5.3, full (753B / 40B active) and Flash (321.3B / 16.74B active) where the saved data carries it
- **Benchmarks** - the saved pages under `logs/public-benchmarks/` and the live AA v5.0.2 figures, with exact values and the source of every table
- **Speed** - the measured on-rig numbers only, against the 100 tok/s single-stream comfort target
- **Version rules** - AA Intelligence Index v5.0.2 (rebased 2026-10-27) is the comparison index; the saved AA pages carry v4.3.2 and appear only in the annex; `n/p` = not present in the saved data or not published by that runner; a lead is claimed only among rows measured on the same benchmark, version and harness in the same table, and vendor-run rows are labelled
- **Qwen 4** - no distinct Qwen 4 model exists in the saved data. Qwen3.8-Flash-Next is the Qwen 4 family model present: its HF record has `model_type: qwen4_exp` and `architectures: ["Qwen4ExpForConditionalGeneration"]`, and its card describes it as the experimental preview of the architecture that will underpin Qwen4. If the Star Colonel means a separate Qwen 4 release, this report has no data for that leg and states it as an open question in the decision inputs

## Benchmarks

### 1. Artificial Analysis Intelligence Index v5.0.2 (live)

All values are AA-run, Max effort. Source: `reports/research/deepseek-v41/14-alternatives-2026-12-04.md`, AA pages read 2026-12-04.

| Model | AA II v5.0.2 | HLE | AA-LCR | SciCode | TB 4.0 | TB 4.1 | FrontierCode 2.0 | MMMU-Pro | Source (page date) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DeepSeek V4.1 Flash-1017 | **32** | 43.3 | 82.7 | 55.9 | 33.8 | 32.3 | 28.2 | 81 | `reports/research/deepseek-v41/14-alternatives-2026-12-04.md` (2026-12-04) |
| Qwen3.8-Flash-Next | 28 | 38.0 | 79.7 | 50.6 | 25.3 | 24.2 | 27.1 | 79 | same |
| GLM-5.3 (full) | **32** | 42.3 | 79.7 | 59.0 | 41.9 | 40.9 | 21.6 | n/p | same |
| GLM-5.3-Flash | 28 | 39.9 | 80.0 | 51.6 | 32.8 | 32.8 | 17.2 | n/p (NVIDIA 76.9) | same |

- DeepSeek and GLM-5.3 (full) tie on the composite at 32. DeepSeek leads HLE, AA-LCR, FrontierCode 2.0 and MMMU-Pro. GLM-5.3 (full) leads SciCode, TB 4.0 and TB 4.1
- Qwen3.8-Flash-Next is 4 index points below the leaders and is last among the four rows on HLE, SciCode and TB 4.0
- The saved AA pages are v4.3.2 and are the source of no cell in this table

### 2. Annex: AA Intelligence Index v4.3.2 (pre-rebase, superseded, not comparable)

The scores printed on the saved AA pages captured 2026-10-17. AA rebased the index at v5 on 2026-10-27, so these values cannot be compared with section 1 or with each other across versions. They are recorded for traceability only and are excluded from every lead.

| Model | AA II v4.3.2 | HLE | AA-LCR | SciCode | TB 4.0 | FrontierCode 2.0 | MMMU-Pro | GPQA | Source (page date) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DeepSeek V4.1 Flash (max) | 39.46 | 39.25 | 84.0 | 51.85 | 26.77 | 44.03 | 76.99 | n/p | `logs/public-benchmarks/aa_model_ds41_flash.html` (saved 2026-10-17); compare pages `aa_compare_ds_glm_20261017.html`, `aa_compare_qwen_ds.html`, `aa_compare_qwen_glm.html` all carry v4.3.2 |
| Qwen3.8-Flash-Next | 39.82 | 38.04 | 79.67 | 50.58 | 25.25 | n/p | 79.77 | 92.32 | `logs/public-benchmarks/aa_model_qwen38_flash_next_record.json`, `aa_model_qwen38_flash_next.html` (saved 2026-10-17) |
| GLM-5.3-Flash | 41.81 | 39.85 | 80.0 | 51.62 | 32.83 | 41.00 | n/p | 91.21 | `logs/public-benchmarks/aa_model_glm53_flash_record.json`, `aa_model_glm53_flash.html` (saved 2026-10-17) |

The index labels are taken verbatim from the pages: "Artificial Analysis Intelligence Index v4.3.2". The raw record fields are `intelligenceIndex`, `hle`, `lcr`, `scicode`, `terminalBench40`, `frontierCode`, `mmmuPro` and `gpqa`.

### 3. LiveBench

Source: `logs/public-benchmarks/livebench_table_2026_06_25.csv` (task set 2026-06-25; table saved 2026-10-17) and category map `livebench_categories_2026_06_25.json`. The CSV carries 23 subtask scores. Category scores and Overall are computed with the site's own formula in `livebench_main.13da4572.js`: each category is the mean of its subtasks, Overall is the mean of the 7 category means.

| Model | Reasoning | Coding | Agentic Coding | Mathematics | Data Analysis | Language | IF | Overall | Source (page date) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| deepseek-v4.1-flash-max | 86.69 | **80.04** | **77.27** | **93.29** | **79.25** | **81.19** | 70.03 | **81.11** | `logs/public-benchmarks/livebench_table_2026_06_25.csv` (task set 2026-06-25; saved 2026-10-17) |
| qwen3.8-flash-next | **87.38** | 72.55 | 61.62 | 85.82 | 74.24 | 74.64 | **77.11** | 76.19 | same |
| glm-5.3 | 85.80 | 78.95 | 60.91 | 87.90 | 70.24 | 79.86 | 69.30 | 76.14 | same |
| glm-5.3-flash | 77.64 | 78.95 | 56.77 | 81.24 | 76.40 | 77.31 | 52.82 | 71.59 | same |

- DeepSeek leads Overall and 5 of 7 categories: Coding, Agentic Coding, Mathematics, Data Analysis and Language
- Qwen leads Reasoning (87.38) and IF (77.11). Its Overall (76.19) is 0.05 above GLM-5.3 full (76.14), which is not a meaningful margin
- The model keys are the CSV's own spellings; `deepseek-v4.1-flash-max` is the Max-effort row

### 4. LMArena

The saved HTML leaderboard files `arena_text.html` and `arena_webdev.html` are Cloudflare challenge pages and contain no data. The parquet files below are the usable saved sources.

#### 4a. Elo boards

| Model | Text overall | WebDev overall | Vision overall | Source (publish date) |
|---|---:|---:|---:|---|
| DeepSeek V4.1 Flash (Max) | 1462.85 | 1618.41 | 1276.64 | `logs/public-benchmarks/lmarena/text_latest.parquet` (2026-10-15), `webdev_latest.parquet` (2026-10-16), `vision_latest.parquet` (2026-10-09) |
| Qwen3.8-Flash-Next | n/p | **1630.33** | n/p | `logs/public-benchmarks/lmarena/webdev_latest.parquet` (2026-10-16); absent from the text and vision boards |
| GLM-5.3 (Max) | **1471.46** | 1621.14 | n/p | `logs/public-benchmarks/lmarena/text_latest.parquet` (2026-10-15), `webdev_latest.parquet` (2026-10-16); absent from the vision board |
| GLM-5.3-Flash | 1470.53 | 1605.47 | **1296.03** | `logs/public-benchmarks/lmarena/text_latest.parquet` (2026-10-15), `webdev_latest.parquet` (2026-10-16), `vision_latest.parquet` (2026-10-09) |

Ranks on the same boards: Text - GLM-5.3 27, GLM-5.3-Flash 29, DeepSeek 38. WebDev - Qwen 19, GLM-5.3 23, DeepSeek 24, GLM-5.3-Flash 27. Vision - GLM-5.3-Flash 23, DeepSeek 39.

#### 4b. Agent board

Agent uses a score, not Elo.

| Model | Score | Rank | Source (publish date) |
|---|---:|---:|---|
| DeepSeek V4.1 Flash (Max) | **0.027380** | 19 | `logs/public-benchmarks/lmarena/agent_latest.parquet` (2026-10-16) |
| GLM-5.3 (Max) | 0.017817 | 24 | same |
| GLM-5.3-Flash | -0.011621 | 33 | same |
| Qwen3.8-Flash-Next | -0.028660 | 36 | same |

Note: report 14 (2026-12-04) records later live readings - GLM-5.3 1482 text, GLM-5.3-Flash WebDev 1621-1623, Qwen3.8-Flash-Next WebDev 1625, and no DeepSeek-1017 text row. Those are later board states and are not mixed into the parquet table above.

### 5. SWE-bench family

| Variant | Runner | DeepSeek V4.1 Flash | Qwen3.8-Flash-Next | GLM-5.3 (full) | GLM-5.3-Flash | Source (page date) |
|---|---|---:|---:|---:|---:|---|
| SWE-bench Verified | Vals AI, Mini-SWE-agent | n/p | n/p | **95.40%** | 92.00% | `logs/public-benchmarks/vals_bench/swebench.html` (updated 2026-09-01) |
| SWE-bench Pro | Vendor, Claude Code harness | n/p | 62.5 | n/p | n/p | `logs/public-benchmarks/readme_qwen38_flash_next.md` (HF card last modified 2026-08-27) |
| SWE-bench Multilingual | Vendor, mini-SWE-agent | n/p | 81.0 | n/p | n/p | same Qwen card |
| SWE-bench official leaderboards | Various | absent | absent | absent | absent | `logs/public-benchmarks/swebench_home.html` (latest submission 2026-02-26) |
| SWE-rebench | Various | absent | absent | absent | absent | `logs/public-benchmarks/swerebench.html` (latest row 2026-07-24) |

- The official SWE-bench and SWE-rebench snapshots predate all three releases and contain no target rows
- The Qwen card's SWE-bench Pro and Multilingual rows are vendor-run; its comparison columns are Qwen3.8-27B, Qwen3.7-Plus, DeepSeek-V4-Flash-0731 and Claude-Opus-4.6, not DeepSeek V4.1 Flash or GLM-5.3

#### 5b. DeepSWE 1.1 (vendor-run, different scaffolds)

| Model | DeepSWE 1.1 | Scaffold | Source (page date) |
|---|---:|---|---|
| DeepSeek V4.1 Flash-1017 | **77.0** | Vendor, Mini-SWE-V2 | `reports/research/deepseek-v41/14-alternatives-2026-12-04.md` (2026-12-04) |
| GLM-5.3-Flash | 63.4 | Vendor | same report |
| Qwen3.8-Flash-Next | 58.7 | Vendor, mini-SWE-agent | same report; also `readme_qwen38_flash_next.md` |

Report 14's own warning: DeepSWE rows are vendor-run with different scaffolds, and cross-vendor differences of 1-3 points are not meaningful.

### 6. Terminal-Bench

| Version | Harness / runner | DeepSeek V4.1 Flash | Qwen3.8-Flash-Next | GLM-5.3 (full) | GLM-5.3-Flash | Source (page date) |
|---|---|---|---:|---:|---:|---|
| TB 4.0 | AA harness, v5.0.2 | 33.8 | 25.3 | **41.9** | 32.8 | `reports/research/deepseek-v41/14-alternatives-2026-12-04.md` (2026-12-04) |
| TB 4.1 | AA harness, v5.0.2 | 32.3 | 24.2 | **40.9** | 32.8 | same report |
| TB 4.0 | Vendor, Claude Code | 42.3 | n/p | n/p | n/p | same report |
| TB 4.0 | Vals AI, Mini-SWE-agent | 19.70% | n/p | **38.89%** | 37.37% | `logs/public-benchmarks/vals_bench/terminal-bench-4.html` (updated 2026-10-16) |
| TB 4.0 | Official leaderboard, Claude Code | n/p | n/p | **41.82%** | 35.76% | `logs/public-benchmarks/tbench_leaderboard.html` (rows dated 2026-08-14 and 2026-08-26; page saved 2026-10-17) |
| TB 2.1 | NVIDIA model cards, NVFP4 | 81.88% | 82.9% | n/p | **83.15%** | `logs/public-benchmarks/readme_nvidia_ds41_flash_nvfp4.md` (updated 2026-10-14), `readme_nvidia_qwen38_flash_next_nvfp4.md` (release 2026-08-31), `readme_nvidia_glm53_flash_nvfp4.md` (release 2026-09-09) |
| TB 2.1 | NVIDIA model cards, source precision (MXFP4 / FP8 / BF16) | 81.60% | **83.3%** | n/p | 82.58% | same three NVIDIA cards |

- Harness and version differences make rows non-comparable. The AA numbers are independent AA runs; the Vals numbers use Mini-SWE-agent; the official leaderboard numbers use Claude Code; the NVIDIA numbers are vendor quantization runs on GB300-class hardware
- The official Terminal-Bench leaderboard has no DeepSeek V4.1 Flash or Qwen3.8-Flash-Next entries at all
- Report 14 also records Qwen TB 2.1 86.1 (AA) and GLM-5.3-Flash TB 2.1 84.3 (vendor); those are separate readings from the NVIDIA card rows above

### 7. NVIDIA model-card evaluations

All values are percentages as printed on the cards. `n/p` means the card does not publish that benchmark.

| Model (precision) | GPQA Diamond | HLE | τ²-Bench Telecom | MMMU-Pro | SciCode | AA-LCR | IFBench | Omniscience | TB 2.1 | Source (date) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| DeepSeek V4.1 Flash (MXFP4 source) | 91.035 | n/p | n/p | 74.046 | 54.401 | 78.563 | 76.667 | n/p | 81.60 | `logs/public-benchmarks/readme_nvidia_ds41_flash_nvfp4.md` (updated 2026-10-14) |
| DeepSeek V4.1 Flash (NVFP4 + MXFP4 Engram) | 90.783 | n/p | n/p | 74.566 | 53.994 | 79.562 | 77.867 | n/p | 81.88 | same |
| GLM-5.3-Flash (BF16) | 92.17 | n/p | n/p | 76.88 | 56.21 | 71.0 | 61.3 | n/p | 82.58 | `logs/public-benchmarks/readme_nvidia_glm53_flash_nvfp4.md` (release 2026-09-09) |
| GLM-5.3-Flash (NVFP4) | 92.11 | n/p | n/p | 76.30 | 57.69 | 71.06 | 60.54 | n/p | 83.15 | same |
| Qwen3.8-Flash-Next (FP8) | 92.0 | 34.7 | 90.8 | 77.1 | 16.3 | 71.9 | 80.5 | 28.1 | 83.3 | `logs/public-benchmarks/readme_nvidia_qwen38_flash_next_nvfp4.md` (release 2026-08-31) |
| Qwen3.8-Flash-Next (NVFP4) | 91.5 | 35.4 | 90.1 | 78.3 | 18.8 | 74.1 | 81.0 | 27.6 | 82.9 | same |

- There is no NVIDIA card for GLM-5.3 (full) in the saved data; the saved GLM card is the Flash variant
- Qwen's SciCode 16.3 / 18.8 is far below its AA-run SciCode 50.6; the card's harness differs. The values are recorded exactly as printed
- Report 14 records DeepSeek GPQA 92.77 from an NVIDIA GB300 run, which differs from the card's 91.035 / 90.783. The card is the primary saved source; the 92.77 is a separate run and is not an AA-controlled score

### 8. Vals AI independent leaderboards

All values are percentages. Vals AI lists Qwen3.8-Max and Qwen3.8-27B, but not Qwen3.8-Flash-Next, so the Qwen column is `n/p` throughout.

| Benchmark | DeepSeek V4.1 Flash | Qwen3.8-Flash-Next | GLM-5.3 (full) | GLM-5.3-Flash | Page updated | Source |
|---|---:|---:|---:|---:|---|---|
| GPQA Diamond (academic, archived) | n/p | n/p | **88.13** | 86.36 | 2026-09-01 | `logs/public-benchmarks/vals_bench/gpqa.html` |
| IOI | 40.28 | n/p | **68.44** | 52.50 | 2026-10-14 | `logs/public-benchmarks/vals_bench/ioi.html` |
| LiveCodeBench | n/p | n/p | **80.53** | 80.51 | 2026-09-01 | `logs/public-benchmarks/vals_bench/lcb.html` |
| LegalBench | 83.28 | n/p | **84.84** | 83.93 | 2026-10-13 | `logs/public-benchmarks/vals_bench/legal_bench.html` |
| MMLU-Pro | n/p | n/p | **86.77** | 86.06 | 2026-09-01 | `logs/public-benchmarks/vals_bench/mmlu_pro.html` |
| MMMU-Pro | n/p | n/p | n/p | **86.01** | 2026-09-01 | `logs/public-benchmarks/vals_bench/mmmu.html` |
| SkillsBench | **69.80** | n/p | 47.51 | 40.16 | 2026-09-27 | `logs/public-benchmarks/vals_bench/skillsbench.html` |
| SWE-bench Verified | n/p | n/p | **95.40** | 92.00 | 2026-09-01 | `logs/public-benchmarks/vals_bench/swebench.html` |
| Terminal-Bench 4.0 | 19.70 | n/p | **38.89** | 37.37 | 2026-10-16 | `logs/public-benchmarks/vals_bench/terminal-bench-4.html` |
| Vibe Code Bench | **84.74** | n/p | 78.13 | 30.76 | 2026-10-16 | `logs/public-benchmarks/vals_bench/vibe-code.html` |

Vals Index aggregate (a separate cross-benchmark index, not a single benchmark): `logs/public-benchmarks/vals_index.html` (captured 2026-10-17) shows GLM 5.3 53.51% at rank 19, DeepSeek V4.1 Flash 51.32% at rank 26, and GLM 5.3 Flash 44.58% at rank 41. Qwen3.8-Flash-Next is not on that table; only Qwen3.8-Max appears (48.27%, rank 35), and Max is not one of the target models.

### 9. Vendor-reported Qwen3.8-Flash-Next model card

Source: `logs/public-benchmarks/readme_qwen38_flash_next.md` (HF card created 2026-08-24, last modified 2026-08-27 per `hf_qwen38_flash_next_api.json`; AA release date 2026-08-26). The card's other columns are Qwen3.8-27B, Qwen3.7-Plus, DeepSeek-V4-Flash-0731 and Claude-Opus-4.6 (Max). It does not compare against DeepSeek V4.1 Flash or GLM-5.3.

| Benchmark | Qwen3.8-Flash-Next |
|---|---:|
| DeepSWE 1.1 | 58.7 |
| SWE-bench Pro | 62.5 |
| SWE-bench Multilingual | 81.0 |
| NL2Repo-Bench | 48.1 |
| CoWorkBench | 73.9 |
| JobBench | 55.7 |
| Agents' Last Exam (Pass@1) | 24.3 |
| Agents' Last Exam (score) | 51.2 |
| Toolathlon Verified (Pass@1) | 73.5 |
| IFBench | 81.3 |
| GPQA Diamond | 91.7 |
| HLE | 35.9 |
| LiveCodeBench v6 | 91.9 |

The card also carries multimodal rows (ClawEval-MM, RecreationBench, AndroidWorld, OSWorld 2.0, Vision2Web, ERQA, LVBench, RealWorldQA, MathVision, CharXiv) for Qwen only; they are not repeated here.

### 10. Other independent boards

| Board | Model | Score | Source (date) |
|---|---|---:|---|
| KingBench (8-question coding/agentic suite) | Qwen3.8-Flash-Next | 56 / 80 (70.0%) | `logs/public-benchmarks/mindstudio_qwen38_flash_next_benchmarks.html` (article 2026-08-29) |
| KingBench (same suite) | GLM-5.3-Flash | **63 / 80 (78.75%)** | same article |
| Scale SEAL MCP Atlas | GLM-5.3 (full) | 84.2 (rank 5) | `logs/public-benchmarks/scale_seal.html` (page saved 2026-10-17; score created 2026-09-17) |

- The KingBench article says the two models tied on math and agentic tasks at 10/10, and Qwen lost ground on front-end and 3D rendering. DeepSeek V4.1 Flash is not in that article
- The saved MindStudio tag page also lists a 2026-08-14 article claiming GLM-5.3 scored 91% on a KingBench run; that article is not saved, so no exact table score is used here
- Scale's MCP Atlas has no DeepSeek V4.1 Flash row. Qwen3.8-2.4T-A95B is present at 84.5 (rank 4), but that is not Qwen3.8-Flash-Next

### 11. Sources with no target rows

| Source | Captured | Finding |
|---|---|---|
| `logs/public-benchmarks/aider_leaderboard.html` | 2026-10-17 | No DeepSeek V4.1 Flash, Qwen3.8-Flash-Next or GLM-5.3 row; latest entry 2025-10-03 |
| `logs/public-benchmarks/epoch_benchmarks.html` | 2026-10-17 | No model scores in the saved HTML; zero mentions of the three models |
| `logs/public-benchmarks/swebench_home.html` | 2026-10-17 | Official SWE-bench leaderboard; no target rows; latest submission 2026-02-26 |
| `logs/public-benchmarks/swerebench.html` | 2026-10-17 | SWE-rebench; no target rows; latest row 2026-07-24 |
| `logs/public-benchmarks/arena_text.html`, `arena_webdev.html` | 2026-10-17 | Cloudflare challenge pages; no leaderboard data |
| `logs/public-benchmarks/qwen_blog_qwen38_flash_next.html` | 2026-10-17 | Client-rendered shell with no readable benchmark text; the model card `readme_qwen38_flash_next.md` is the usable Qwen vendor source |

### 12. Which benchmarks each model leads

Leads are within the same table, version and harness. Ties and near-ties are stated as such. Every value traces to the table named in parentheses: section 1 = AA v5.0.2, section 3 = LiveBench, section 4 = LMArena, section 5 = SWE-bench / DeepSWE, section 6 = Terminal-Bench, section 7 = NVIDIA cards, section 8 = Vals AI, section 10 = other boards.

| Model | Benchmarks led | Notes |
|---|---|---|
| DeepSeek V4.1 Flash | AA v5.0.2: HLE 43.3, AA-LCR 82.7, FrontierCode 2.0 28.2, MMMU-Pro 81; ties GLM-5.3 (full) on the composite at 32 (section 1). LiveBench: Overall 81.11, Coding 80.04, Agentic Coding 77.27, Mathematics 93.29, Data Analysis 79.25, Language 81.19 (section 3). LMArena Agent 0.0274 (section 4b). Vals: SkillsBench 69.80, Vibe Code 84.74 (section 8) | Loses AA SciCode (55.9 vs GLM-5.3 full 59.0) and TB 4.0 / 4.1 (33.8 / 32.3 vs 41.9 / 40.9) (section 1). Loses LMArena Text to both GLM variants and WebDev to Qwen and GLM-5.3 (section 4a). Has no row on Vals GPQA, LiveCodeBench, MMLU-Pro, MMMU-Pro or SWE-bench Verified; its Vals Terminal-Bench 4.0 row is 19.70 (section 8) |
| Qwen3.8-Flash-Next | LMArena WebDev 1630.33 (all four present, section 4a). LiveBench Reasoning 87.38 and IF 77.11 (all four present, section 3); LiveBench Overall 76.19 is 0.05 above GLM-5.3 full, not a meaningful margin. Vendor-only rows: GPQA 91.7, LiveCodeBench v6 91.9, SWE-bench Pro 62.5, SWE-bench Multilingual 81.0 (section 9) | No AA v5.0.2 lead; last or near-last on HLE, SciCode, TB 4.0 and TB 4.1 (section 1). Absent from LMArena Text and Vision (section 4a). Absent from all Vals boards (section 8). Loses KingBench to GLM-5.3-Flash, 56/80 vs 63/80 (section 10) |
| GLM-5.3 (full) | AA v5.0.2: SciCode 59.0, TB 4.0 41.9, TB 4.1 40.9; ties DeepSeek on the composite at 32 (section 1). LMArena Text 1471.46 (section 4a). Vals: GPQA Diamond 88.13, IOI 68.44, LegalBench 84.84, MMLU-Pro 86.77, SWE-bench Verified 95.40, Terminal-Bench 4.0 38.89 (section 8). Official Terminal-Bench leaderboard 41.82 (section 6). Scale MCP Atlas 84.2 (section 10) | Loses HLE, AA-LCR, FrontierCode 2.0 and MMMU-Pro to DeepSeek; loses LMArena WebDev to Qwen (sections 1 and 4a). Not on the saved NVIDIA cards and not on Vals MMMU-Pro (sections 7 and 8) |
| GLM-5.3-Flash | KingBench 63/80 vs Qwen 56/80 (section 10). Vals MMMU-Pro 86.01 (only target row, section 8). NVIDIA card GPQA 92.17 (BF16) and TB 2.1 83.15 (NVFP4) are the highest source-precision GPQA and NVFP4 TB 2.1 values in the saved cards (section 7) | Second to GLM-5.3 full on most shared Vals rows (GPQA, LegalBench, MMLU-Pro, SWE-bench Verified, Terminal-Bench 4.0) and on LMArena Text and WebDev (sections 4a and 8). Lowest LiveBench Overall (71.59, section 3) and lowest Vibe Code (30.76, section 8) |

Cross-runner caveats:

- GPQA is not led by one model across runners. Within AA runs, Qwen 92.3 > GLM-5.3 91.7 > GLM-5.3-Flash 91.2 (report 14); DeepSeek's 92.77 is an NVIDIA GB300 run, and its saved NVIDIA card prints 91.035 / 90.783. The saved Vals board prints GLM-5.3 88.13 and GLM-5.3-Flash 86.36. These are not controlled against each other
- AIME exists only for GLM-5.3-Flash in the saved data: 86.67 on AIME25 (Red Hat) and 92.45 on AIME26 (RadixArk), both recorded in report 14
- The AA v4.3.2 annex is excluded from every lead above

## Speed on this rig

DeepSeek V4.1 Flash-1017 is the only one of the three models with a measured 512-token single-stream mean: 59.2 tok/s on one card and 67.2 on two cards (T8, 2026-12-06). Qwen3.8-Flash-Next's fastest measured decode is 187.1 tok/s at 100 tokens; it has no 512-token or 32-request measurement. GLM-5.3 has no on-rig trial.

Measured numbers only; `not measured` marks a cell with no trial. Half-rate point = largest tested concurrent-request level whose per-request mean stays at or above half the level-1 mean. All rates are tok/s.

| Model | Build | Cards | Single-stream 512 mean | Aggregate at 32 | Half-rate point | Source |
|---|---|---|---:|---|---|---|
| DeepSeek V4.1 Flash-1017 | Strata 0.2.13, strata-dsv41 0.1.59, ISTA IQ2_XXS 2.00 | 1 (PRO 6000) | 59.2 | 70.4 mean / 70.7 max | 4 | report 20; recipe Setup 1 |
| DeepSeek V4.1 Flash-1017 | Strata 0.2.13, ISTA 2.00, `--gpu 1,2 --dspark on --set dspark-conf=0.5` (T8) | 2 (PRO 6000 + PRO 5000) | 67.2 | not measured | not measured | T8 record, 2026-12-06 |
| DeepSeek V4.1 Flash-1017 | Strata 0.2.13, ISTA IQ2_XS 2.25 | 1 | 54.0 | 66.7 / 67.7 | 4 | report 19 |
| DeepSeek V4.1 Flash-1017 | llama.cpp c1d3746, ISTA IQ2_XXS 2.00 | 1 | 32.7 | 99.1 / 101.7 | 4 | report 10 |
| DeepSeek V4.1 Flash-1017 | llama.cpp c1d3746, ISTA IQ2_XS 2.25 | 1 | 25.3 | 82.6 / 83.1 | 2 | report 19 |
| DeepSeek V4.1 Flash-1017 | llama.cpp c1d3746, ISTA IQ2_XS 2.25, `-ts 96,72 --n-cpu-moe 6 -t 16` | 2 | 35.7 | 140.6 / 141.4 | 4 | report 19; recipe Setup 2 |
| DeepSeek V4.1 Flash-1017 | llama.cpp v1.1.1 b12977, ISTA IQ2_XXS 2.00 | 1 | 33.0 | 95.1 / 97.0 | 2 | report 23 |
| DeepSeek V4.1 Flash-1017 | llama.cpp v1.1.1 b12977, ISTA IQ2_XS 2.25 | 1 | 26.8 | 91.1 / 92.2 | 4 | report 23 |
| DeepSeek V4.1 Flash-1017 | NInfer 2026-12-03.2, WaveCut IQ1_M 1-bit | 1 | 31.4 | 280.9 / 297.1 | 8 | report 23 |
| DeepSeek V4.1 Flash-1017 | NInfer 2026-12-03.2 + DSpark, WaveCut IQ1_M 1-bit | 1 | 50.8 | 171.0 / 175.0 (24 of 96 level-32 requests refused) | 1 | report 23 |
| Qwen3.8-Flash-Next | Strata v0.1.44.1 IQ3_S, FreeToken nightly e0886ccfb, vLLM 0.31.0 and nightly (four setups) | 1 | not measured | not measured | not measured | recipe; measurements at other lengths below |
| GLM-5.3 | no build served on this rig | - | not measured | not measured | not measured | `reports/research/glm-53-flash/` (estimates only) |

Aggregate is mean / max over the three level-32 rounds. The Strata aggregate at 32 comes from a server that queues requests and decodes one at a time, so it does not convert concurrency into extra aggregate throughput.

### Qwen3.8-Flash-Next measured at other output lengths

No Qwen build ran a 512-token or concurrency protocol; these are the measurements that exist.

| Build | Output length (tokens) | Decode rate | Source |
|---|---|---|---|
| Strata v0.1.44.1, IQ3_S GGUF | 100 (short chat, 9 runs) | 187.1 median (166.3-250.0) | e33 README |
| Strata v0.1.44.1, IQ3_S GGUF | 2,048 (prose, reasoning off) | 178.5 / 183.4 | e33 `speed.jsonl` |
| Strata v0.1.44.1, IQ3_S GGUF | 8,192 (prose, default reasoning) | 177.5 | e33 `speed.jsonl` |
| Strata v0.1.44.1, IQ3_S GGUF | 64 max per turn (agent follow-up) | 180.9 median (134.2-252.3) | e33 README |
| FreeToken nightly e0886ccfb, NVFP4 | 4,096 forced | 88.1 / 87.2 / 75.5, median 87.2 | recipe Setup 2 |
| vLLM 0.31.0, NVFP4 | 2,048 streamed, one smoke run | 101.59 | recipe Setup 3 |
| vLLM nightly 0.28.1rc1.dev284 + PR 54129, MTP 3 | 1,024 / 4,096 / 4,096 forced | 89.3 / 86.8 / 91.1, median 89.3 | recipe Setup 4 |

### Speed notes

- Qwen3.8-Flash-Next has no concurrency sweep above one request, so its 32-request and half-rate cells have no measurement
- The two NInfer rows are 1-bit builds: recorded, never recommended (ruling of 2026-12-05)
- T8 ran single-stream only, so its aggregate and half-rate cells have no measurement
- GLM-5.3 has no local serve or speed trial; the GLM-5.3-Flash reports carry estimates only, not measurements

## Decision inputs for ACC-DSV-27-MODEL-CHOICE and E31-H143

### The criterion and the hypothesis

- `ACC-DSV-27-MODEL-CHOICE` (HIGH): "DeepSeek V4.1 Flash stays the served model while it beats Qwen3.8-Flash-Next and Qwen 4 at satisfactory speed" - the best served DeepSeek build is compared with Qwen3.8-Flash-Next and Qwen 4 on the public benchmarks the Star Colonel uses, and with their measured speeds on this rig; DeepSeek stays the default only while it leads and its tok/s is satisfactory; otherwise the winner replaces it
- `E31-H143 deepseek-vs-qwen`: the same comparison as a hypothesis. Prediction: DeepSeek's benchmark average at least equal to Qwen3.8-Flash-Next and Qwen 4, with a single-stream mean of 59 tok/s or more (the current best). Refuted when either Qwen model leads the average. Null while Qwen 4 data is unavailable

### Does DeepSeek lead Qwen3.8-Flash-Next on the public average?

Yes, on both published averages:

- AA Intelligence Index v5.0.2: DeepSeek **32** against Qwen **28**, a 4-point lead
- LiveBench Overall: DeepSeek **81.11** against Qwen **76.19**, a 4.92-point lead
- On the seven AA v5.0.2 sub-benchmarks DeepSeek leads Qwen in all seven: HLE 43.3 against 38.0, AA-LCR 82.7 against 79.7, SciCode 55.9 against 50.6, TB 4.0 33.8 against 25.3, TB 4.1 32.3 against 24.2, FrontierCode 2.0 28.2 against 27.1, MMMU-Pro 81 against 79
- Qwen leads three comparable non-average boards: LiveBench Reasoning 87.38 against 86.69, LiveBench IF 77.11 against 70.03, and LMArena WebDev 1630.33 against 1618.41. Its GPQA 91.7, LiveCodeBench v6 91.9, SWE-bench Pro 62.5 and SWE-bench Multilingual 81.0 are vendor-run and do not compare against DeepSeek on the Qwen card
- LMArena is a pairwise board, not an average: DeepSeek has a Text score (1462.85) and an Agent score (0.027380, rank 19); Qwen has neither a Text nor a Vision row and scores -0.028660 (rank 36) on Agent

The lead does not depend on Qwen 4, because Qwen 4 supplies no row in either average.

### Does GLM-5.3 lead either?

- AA v5.0.2: GLM-5.3 (full) **32**, equal to DeepSeek 32 and 4 above Qwen 28. A tie is not a lead
- LiveBench Overall: DeepSeek 81.11 > Qwen 76.19 > GLM-5.3 76.14. GLM-5.3 is 4.97 behind DeepSeek and 0.05 behind Qwen, the latter not a meaningful margin; it leads neither
- Vals Index aggregate: GLM-5.3 **53.51%** (rank 19) against DeepSeek **51.32%** (rank 26); Qwen3.8-Flash-Next is absent and only Qwen3.8-Max appears (48.27%, rank 35). GLM-5.3 leads DeepSeek on this aggregate, but the aggregate has no Qwen3.8-Flash-Next row, so it cannot decide this comparison
- Individual benchmarks: GLM-5.3 leads SciCode 59.0 against 55.9, TB 4.0 41.9 against 33.8, TB 4.1 40.9 against 32.3 and LMArena Text 1471.46 against 1462.85. In Vals it leads the head-to-head rows IOI 68.44 against 40.28, LegalBench 84.84 against 83.28 and Terminal-Bench 4.0 38.89 against 19.70, and is the only measured row on GPQA Diamond, LiveCodeBench, MMLU-Pro and SWE-bench Verified. DeepSeek leads HLE, AA-LCR, FrontierCode 2.0, MMMU-Pro, LiveBench Overall, LMArena Agent, Vals SkillsBench 69.80 against 47.51 and Vibe Code 84.74 against 78.13
- GLM-5.3-Flash: AA 28, equal to Qwen 28; LiveBench Overall 71.59, below Qwen 76.19; KingBench 63/80 against Qwen 56/80. It leads Qwen on the single KingBench article and on the NVIDIA NVFP4 TB 2.1 row (83.15 against 82.9), not on either public average
- Speed: GLM-5.3 has no on-rig serve and no measured tok/s. GLM-5.3-Flash has estimates only: 53.3 tok/s central on the pair (45.0-65.3) and 24.8 on one card; the 81.0 tok/s Maya-M figure is reported on a non-WSL2 host, not measured here. Neither GLM variant can meet or fail the speed limb

Answer: GLM-5.3 (full) leads neither DeepSeek nor Qwen3.8-Flash-Next on the two averages that cover all three models. It ties DeepSeek on AA v5.0.2, leads it on the Qwen-less Vals Index and on several individual benchmarks, and has no measured speed.

### The measured tok/s against the 100 tok/s comfort target

The target, set by the Star Colonel on 2026-12-05: for one user, the single-stream mean at 512 tokens, as close to 100 tok/s as possible.

| Model | Best measured build | Single-stream 512 mean | Share of 100 tok/s | Source |
|---|---|---:|---:|---|
| DeepSeek V4.1 Flash-1017 | Strata 0.2.13, ISTA IQ2_XXS 2.00, one PRO 6000 | 59.2 | 59% | report 20 (2026-12-04) |
| DeepSeek V4.1 Flash-1017 | Strata 0.2.13, ISTA 2.00, DSpark on, two cards (T8) | 67.2 | 67% | T8 record (2026-12-06) |
| Qwen3.8-Flash-Next | Strata v0.1.44.1 IQ3_S, 100-token outputs | 187.1 | 187% | e33 README (2026-10-16) |
| Qwen3.8-Flash-Next | Strata v0.1.44.1 IQ3_S, 2,048-token outputs | 178.5 / 183.4 | 179-183% | e33 `speed.jsonl` |
| GLM-5.3 | no on-rig trial | not measured | - | - |

- DeepSeek's best registered 512-token mean is 59.2 on one card (59% of the target) and 67.2 on two cards (67%). No DeepSeek build reaches 100 tok/s single stream. The next best 512-token means are 54.0 (IQ2_XS 2.25 one card), 50.8 (NInfer 1-bit with DSpark, not recommended) and 35.7 (llama.cpp 2.25 pair)
- Qwen's 187.1 is a 100-token output median over 9 runs (166.3-250.0), not a 512-token mean; the 2,048- and 8,192-token runs are 178.5-183.4 and 177.5. Its NVFP4 paths measure 87.2 median at 4,096 tokens, 101.59 on one 2,048-token smoke run and 89.3 median with MTP 3. On the Strata IQ3_S path it is above the 100 tok/s target at every measured output length, but the registered 512-token comfort protocol was not run, so this is not a like-for-like pass
- GLM-5.3 has no measured tok/s. GLM-5.3-Flash estimates are 53.3 tok/s central on the pair (45.0-65.3) and 24.8 on one card; 81.0 is a reported Maya-M figure on a non-WSL2 host, not measured here
- The hypothesis prose asks for a mean "near the 100 tok/s comfort target"; its registered band asks for 59 tok/s or more. DeepSeek meets the band at 59.2, by 0.2 tok/s, and sits at 59% of the 100 tok/s target. Both readings are recorded; the final satisfaction threshold is the Star Colonel's

### Qwen 4

- No distinct Qwen 4 model exists in the saved data. The Qwen 4 family model present is Qwen3.8-Flash-Next, architecture Qwen4Exp (`model_type: qwen4_exp`, `architectures: ["Qwen4ExpForConditionalGeneration"]`); its card describes it as the experimental preview of the architecture that will underpin Qwen4
- If the Star Colonel means a separate Qwen 4 release, its benchmark and speed data are absent and this report cannot decide that leg. That is the open question. It does not change the DeepSeek against Qwen3.8-Flash-Next reading, which is complete

### Recommended reading for the orchestrator

- **ACC-DSV-27-MODEL-CHOICE** - the benchmark limb is met against Qwen3.8-Flash-Next: DeepSeek leads both public averages. The Qwen 4 limb has no distinct data. The speed limb is the decision point: 59.2 tok/s is 59% of the 100 tok/s comfort target; if the satisfactory threshold is near 100 tok/s, DeepSeek does not meet it and no Qwen3.8-Flash-Next 512-token measurement exists to show that a replacement would; if the threshold is the registered 59 tok/s band, it is met
- **E31-H143** - recommended reading **Confirmed**, on the reading that Qwen 4 means the Qwen4Exp architecture, which is Qwen3.8-Flash-Next: DeepSeek's public average is at or above Qwen's on both averages (32 against 28; 81.11 against 76.19), and the single-stream mean is 59.2 against the 59 tok/s band. If the Star Colonel means a separate Qwen 4 release, the recommended reading is **null**, not refuted, because the hypothesis's own null clause applies while Qwen 4 data is unavailable

The orchestrator records the verdict. This report recommends a reading and does not enter one.

<!-- complete -->
