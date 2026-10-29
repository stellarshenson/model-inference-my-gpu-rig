# GLM-5.3-Flash - downloadable checkpoints and their quality

Research step 02 of the GLM-5.3-Flash workflow, dated 2026-10-16. It catalogues every downloadable checkpoint of `zai-org/GLM-5.3-Flash`, reads the precision of each component from the file headers, collects the published quality of each checkpoint against the official one, and checks which of them the workstation's existing recipes (Strata, FreeToken, vLLM, llama.cpp) can load. Every web source was read on 2026-10-16. Every local fact names the command or script that produced it.

Labels used on numbers:

- **[M-here]** - measured by this research on 2026-10-16 from Hugging Face API metadata or from safetensors and GGUF headers read by HTTP range request; no tensor data was downloaded
- **[M-x]** - measured by publisher x, on the hardware named in the row
- **[C]** - claimed on a model card or page without a reproducible method
- **[E]** - estimated by this research, with the arithmetic shown

The Star Colonel excluded 2-bit checkpoints. This report treats a file as 2-bit when its routed-expert gate and up projections (two thirds of the expert bytes) are stored in a 2-bit-class type (IQ1, IQ2, Q2_K, TQ2, EXL3 below 3.0 bpw). Those files appear only in the existence list, with no quality analysis and no recommendation.

## Summary

- Hugging Face lists 498 repositories with "Flash" in a GLM-5.3 name on 2026-10-16 [M-here]. 148 are uncensored, abliterated or otherwise behaviour-modified, 56 are re-uploads with the official FP8 dtype counts, 13 are BF16 re-uploads, 56 are Apple MLX builds, 23 are draft models, 36 are small, empty or test repositories; about 165 carry distinct quantised, re-packed or pruned weights
- Z.ai publishes two checkpoints: FP8 `zai-org/GLM-5.3-Flash` (328.4 GB; routed experts FP8 E4M3 with 128×128 block scales, 283.57 GiB) and BF16 `zai-org/GLM-5.3-Flash-BF16` (642.7 GB) [M-here]. The 34 linear-attention (KDA) layers are BF16 in both (8.72 GiB). No weight shard of either repository changed after 2026-08-26 [M-here]. There is no official 4-bit release
- NVIDIA publishes two 4-bit checkpoints: `nvidia/GLM-5.3-Flash-NVFP4` (204.5 GB, post-training W4A4) and `nvidia/GLM-5.3-Flash-FP4-Local` (177.5 GB, quantization-aware distillation, NVIDIA Open Model Agreement licence, validated by NVIDIA on 2× RTX PRO 6000 Blackwell) [3][4]. On six benchmarks NVFP4 differs from BF16 by −0.0076 to +0.0148 [M-NVIDIA, GB200]; FP4-Local scores 91.3% against 92.1% on GPQA Diamond and 92.4% against 91.9% on ToolEvalBench [M-NVIDIA]
- One shared KL protocol exists: the `malaiwah/quant-fidelity-registry` scores checkpoints against BF16 FP32 teacher logits on one 25-window panel (51,175 positions) [21]. On it the BF16 replay floor is 0.0115-0.0127 nats, the official FP8 checkpoint 0.0206, EXL3/TR3 8 bpw 0.0124, 6 bpw 0.0137, the 4-bpw class 0.0246-0.0273 and the 3-bpw class 0.0505 [M-registry contributors, H200 and 2× SM120]; satgeze reports 0.0297 for its 3.5-bpw pack on the same panel [C]. No NVFP4, MXFP4, INT4 or GGUF checkpoint has a measurement on this panel
- GGUF quality is published only on each publisher's own protocol: unsloth UD-Q4_K_XL mean KLD 0.0493 and top-1 92.22% (protocol not published), AesSedai Q4_K_M 0.0502 and Q5_K_M 0.0279 (wikitext-2, 565 × 512 tokens, against BF16 logits) [28][32]. The two scales are not comparable with the registry panel
- Upstream llama.cpp merged GLM-5.3-Flash (`glm5-next`) on 2026-09-30 (PR #27773); the MTP draft head is in draft PR #27917, still open [42][44]. Upstream vLLM merged the model in PR #53906 [45]. FreeToken lists `RedHatAI/GLM-5.3-Flash-NVFP4` as its known-good GLM-5.3-Flash checkpoint [40]
- Upstream Strata (Niko1221) has no merged GLM-5.3-Flash support: issue #2067 is open and PRs #1420 and #1476 (ports from Project Maya) are open drafts [39]. Two Strata-derived engines run the model: the LightTransport fork (branch `glm53f`), whose only published weights are 2-bit-class Q2_K/Q3_K packs, and Project Maya, which loads Maya-L (IQ3_S/IQ4_XS/Q5_K experts, 145.57 GiB) and turboderp's EXL3 3.05 and 4.05 bpw packs [36][37][38]
- Weight bytes against the free VRAM of the RTX PRO 6000 + RTX PRO 5000 pair (about 139.6 GiB while the other project holds 26 GiB, about 165.3 GiB without it [E]): no full 4-bit checkpoint fits; the largest non-2-bit files that fit in 139.6 GiB are 3-bit-class (EXL3 3.05-3.10 bpw 116.7-119.2 GiB, GSQ-RCO 3.5-bit GGUF 127.7 GiB, unsloth UD-Q3_K_XL 137.4 GiB); the 3.5-4 bpw class (145-157 GiB) fits only without the other project's process (table in the last section)

## Method

Raw data sits in `logs/glm-53-flash-hfapi/` and scripts in `logs/glm-53-flash-hfapi-scripts/` (both under the project root).

| Step | Command | Output |
|---|---|---|
| Repository census | `curl -s "https://huggingface.co/api/models?search=<term>&limit=1000"` for `GLM-5.3-Flash`, `GLM-5.3`, `GLM5.3`, `glm53`, `GLM_5.3`, `GLM-5.3F`, `glm-5p3`, `5.3-Flash`; then `grep -i flash` | `search/*.json`, `repo-ids-all.txt` (803 ids), `repo-ids.txt` (498 ids) |
| Publisher check | `curl -s "https://huggingface.co/api/models?author=<a>&search=glm&sort=createdAt&direction=-1&limit=12"` for zai-org, unsloth, bartowski, ubergarm, lmstudio-community, mradermacher, turboderp, nvidia, RedHatAI, Intel, intel-ai, amd, QuantTrio, ggml-org, mlx-community, RadixArk | `search/author_*.json` |
| Sizes, dates, dtype counts | `python3 -I fetch_api.py repo-ids.txt repos` (calls `https://huggingface.co/api/models/<repo>?blobs=true`, waits on rate limits); `python3 -I summarise.py repos > summary.txt`; `python3 -I classify.py repos > classified.tsv` | `repos/*.json`, `summary.txt`, `classified.tsv` |
| Model cards and configs | `curl -sL https://huggingface.co/<repo>/raw/main/README.md` and `.../config.json` for 239 repositories | `readme/`, `config/`, `quant-configs.txt` |
| Safetensors precision per component | `python3 -I st_headers_glm.py <repo> repos headers` (8-byte length + JSON header of every shard); `run_st_batch.sh st-batch.txt`, `run_st_batch.sh st-batch2.txt`; `python3 -I groups_brief.py headers/<repo>.groups.json` | `headers/<repo>.txt`, `.groups.json`, `.tensors.json` (37 repositories) |
| GGUF precision per component | `python3 -I gguf_headers_glm.py <repo> repos <file-prefix>` (metadata and tensor infos of every split shard); `run_gguf_batch.sh` over `gguf-batch.txt` | `headers/gguf__*.txt` (18 files) |
| EXL3 branch sizes | `curl -s "https://huggingface.co/api/models/turboderp/GLM-5.3-Flash-exl3/tree/<branch>?recursive=true"` | `turboderp-tree-*.json` |
| Official repository history | `curl -s ".../api/models/zai-org/GLM-5.3-Flash/commits/main"`; `python3 -I tree_lastcommit.py <repo> <out>` (last commit of every file) | `official-commits-*.json`, `official-tree-*.json` |
| Shared KL registry | `curl -sL https://huggingface.co/datasets/malaiwah/quant-fidelity-registry/resolve/394b6475.../data/<f>.jsonl` for measurements, artifacts, panels, pipelines, references, models | `registry/*.jsonl` |

Component groups: `routed_experts` (layers 3-44), `mtp` (layer 45, the NextN draft layer), `attn_linear` (KDA, 34 layers), `attn_sparse` (MLA + DSA indexer, layers 3, 7, ..., 43), `shared_experts`, `dense_mlp` (layers 0-2), `router`, `hc` (mHC hyper-connections), `embed_head`, `vision`.

Limits of the method:

- Precision is read from tensor dtypes, tensor-name suffixes and `quantization_config`; values were not decoded
- The census classification uses name patterns; repositories that hold weights on branches (turboderp) were sized from the branch trees
- The GitHub API was rate-limited during this run; pull-request states come from the rendered GitHub pages
- `bartowski` per-quant expert types were read for Q4_K_M and Q3_K_M only; unsloth for UD-Q2_K_XL, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_XL and UD-Q5_K_XL only

## Starting points checked

| Starting point (workflow brief) | Finding | Source |
|---|---|---|
| Created 2026-08-25, MIT, not gated | Confirmed: `createdAt` 2026-08-25T06:43:14Z, `license:mit`, `gated: false`; head commit `46a050bec1` (2026-10-15, chat template) | [M-here] `repos/zai-org_GLM-5.3-Flash.json`; [1] |
| 321,323,031,390 parameters (F8_E4M3 314.4B, BF16 6.9B, F32 0.3M) | Confirmed exactly: F8_E4M3 314,396,639,232; BF16 6,926,096,640; F32 295,518 | [M-here] API `safetensors.parameters` |
| 74 files, 328,366,173,639 bytes | Confirmed; 62 weight shards; tensor payload 328,326,771,576 bytes (305.78 GiB) in 76,108 tensors | [M-here] `st_headers_glm.py` |
| About 18B active parameters | The official card states "320B total parameters and just 18B active parameters" [C]; aj9o9 counts 17.3B active and 304.4B routed-expert parameters [C] | [1][33] |
| 45 layers, 8 of 288 routed experts | Confirmed: `num_hidden_layers` 45, `n_routed_experts` 288, `num_experts_per_tok` 8, `n_shared_experts` 1, first 3 layers dense, plus 1 MTP layer (`num_nextn_predict_layers` 1) | [M-here] `config/zai-org_GLM-5.3-Flash.json` |
| Architecture `glm5_next`, hybrid sparse and linear attention | Confirmed: 34 KDA linear-attention layers and 11 DeepSeek-sparse-attention (MLA, NoPE, indexer top-k 2048) layers at 3, 7, ..., 43; mHC with 4 streams | [M-here] config `layer_types`, `linear_attn_config` |
| Vision path | Confirmed: 24-block ViT (`glm5_next_vision`), 1.05 GiB BF16 | [M-here] header |
| Context 256k or 1,048,576 | `max_position_embeddings` 1,048,576 | [M-here] config |

## Official checkpoints

`zai-org/GLM-5.3-Flash` (FP8) and `zai-org/GLM-5.3-Flash-BF16`, both created 2026-08-25 [1][2]. The last weight-shard commit is 2026-08-26 13:07 UTC (FP8) and 11:58 UTC (BF16); every later commit changes only the chat template, card or evaluation files [M-here] `tree_lastcommit.py`. Revisions cited by third parties (`3f1971b7`, `eb9eb208`, `a6c167b6`, `f12e0fe1`) therefore hold the same weights.

| Component | FP8 checkpoint: format | FP8 GiB | BF16 checkpoint GiB |
|---|---|---:|---:|
| Routed experts, 42 layers × 288 | FP8 E4M3, FP32 inverse scale per 128×128 block | 283.57 | 567.00 |
| KDA linear attention, 34 layers | BF16 (excluded from quantization) | 8.72 | 8.72 |
| MTP layer 45 (288 experts, MLA, indexer) | FP8 128×128 / BF16 | 6.98 | 13.84 |
| Embedding and LM head | BF16 | 2.36 | 2.36 |
| Sparse attention (MLA + indexer), 11 layers | FP8 128×128 for `q_a`, `q_b`, `kv_a`, `o`; BF16 `kv_b_proj` and indexer | 1.53 | 2.56 |
| Vision tower and merger | BF16 | 1.05 | 1.05 |
| Shared experts, 42 layers | FP8 128×128 | 0.98 | 1.97 |
| Dense MLP, layers 0-2 | FP8 128×128 | 0.42 | 0.84 |
| Router, mHC, norms | BF16 / FP32 | 0.16 | 0.16 |
| **Total tensor payload** | | **305.78** | **598.51** |

Source: [M-here] `headers/zai-org_GLM-5.3-Flash.txt`, `headers/zai-org_GLM-5.3-Flash-BF16.txt`. The FP8 non-expert, non-MTP part is 15.23 GiB [E: 305.78 − 283.57 − 6.98].

`patrickbdevaney` states that the BF16 repository "is a dequantised upcast carrying no additional information" [C][47]. This research did not test it, because that needs tensor bytes.

### Official reference scores

The official card shows its benchmark table as an image; the machine-readable `.eval_results/` files give Terminal-Bench 2.1 84.3, DeepSWE 63.4, HLE with tools 55.3 and Agents' Last Exam 26.3 [C][1]. The z.ai blog page rendered empty to the fetcher. Third-party measurements of the official weights, used as baselines below:

| Measured by | Hardware and engine | Benchmark | Official-weights score | Source |
|---|---|---|---:|---|
| NVIDIA | GB200, vLLM / SGLang, temperature 1.0, 327,680 max tokens | GPQA Diamond / SciCode / MMMU Pro / AA-LCR / IFBench / Terminal-Bench 2.1 (BF16) | 0.9217 / 0.5621 / 0.7688 / 0.71 / 0.613 / 0.8258 | [3] |
| NVIDIA | not stated | GPQA Diamond (198) / ToolEvalBench (BF16) | 92.1% / 91.9% | [4] |
| Intel | 4× B300, vLLM, lm-eval 0.4.13, thinking off (BF16 row "supplied" as reference) | GSM8K strict / MMLU / PIQA / HellaSwag, average | 0.9735 / 0.8666 / 0.8292 / 0.6903, 0.8399 | [11][12] |
| Mia-AiLab | official FP8 as reference for KL | wikitext and workload KL panels | reference | [23] |
| registry (malaiwah) | vLLM cross-stack replay against BF16 teacher | KL on brandonmusic panel | FP8 0.0206 | [21] |

### Re-uploads

56 repositories carry the exact official FP8 dtype counts and 13 carry BF16 copies of 642.7 GB (for example `RedHatAI/GLM-5.3-Flash`, `unsloth/GLM-5.3-Flash-FP8`, `unsloth/GLM-5.3-Flash`, `RedHatAI/GLM-5.3-Flash-BF16`, seven `FlagRelease/...-BF16-<vendor>-FlagOS`) [M-here] `classified.tsv`. They add nothing for this workstation and are not catalogued further.

## Repository census

| Category | Repositories | Notes |
|---|---:|---|
| Official | 2 | FP8 and BF16 |
| Re-uploads (FP8 / BF16) | 56 / 13 | Same dtype counts and sizes as official |
| Behaviour-modified (uncensored, abliterated, heretic, derisked, cybersecurity, fine-tunes such as `apex-flash-1`, `RED-SNOW`) | 148 | Different weights; excluded from the quality analysis |
| Apple MLX and oMLX | 56 | Metal only |
| Quantised safetensors (NVFP4, MXFP4, MXFP8, AWQ, GPTQ, AutoRound, W4AFP8, other) | 69 | Catalogued below |
| GGUF | 56 | Catalogued below where weights are distinct |
| EXL3 and trellis formats | 26 | Plus the turboderp branch repository |
| Expert-pruned | 13 | Catalogued below |
| Draft models (DFlash2, DSpark, MTP extracts) | 23 | Not main-model weights |
| Small, empty, test or truncated | 36 | 4-layer and 0.1B test models, LoRA adapters, empty placeholders |

Source: [M-here] `classify.py`, name-pattern heuristic. unsloth, bartowski, ggml-org, nvidia, RedHatAI, Intel, intel-ai, amd, turboderp and RadixArk each published GLM-5.3-Flash files; ubergarm, lmstudio-community, mradermacher and QuantTrio have none [M-here] `search/author_*.json`.

## Checkpoint catalogue

Upload date is the Hugging Face `createdAt`; a later `lastModified` is given where it differs. Size is the repository total from the API. Precision columns come from the header read [M-here] unless marked otherwise. "Source" names the checkpoint the publisher quantised from: BF16-derived checkpoints carry the sparse-attention projections in BF16 (2.56 GiB) instead of FP8 (1.53 GiB).

### FP4 safetensors (NVFP4, MXFP4)

| Repository | Uploaded | Size | Routed experts | Shared / dense MLP | Attention (KDA / MLA) | MTP layer | Engines named by the publisher |
|---|---|---:|---|---|---|---|---|
| `nvidia/GLM-5.3-Flash-NVFP4` | 2026-09-02, changed 2026-09-29 | 204.5 GB | NVFP4 W4A4, E4M3 scale per 16 (159.47 GiB), ModelOpt 0.47 | BF16 / NVFP4 | BF16 / BF16 | BF16 (13.84 GiB) | vLLM image `glm53-flash-arm64-cu130`, SGLang `modelopt_fp4`, TP4 on GB200 [3] |
| `nvidia/GLM-5.3-Flash-FP4-Local` | 2026-10-08, changed 2026-10-16 | 177.5 GB | QAD NVFP4 with losslessly compressed (CSF) scale planes (151.36 GiB) | FP8 / FP8 | MXFP8 (4.25 GiB) / FP8 | NVFP4 experts (4.01 GiB) | community vLLM containers only: `ghcr.io/local-inference-lab/vllm:release-10152026` TP2 on 2× RTX PRO 6000, `--quantization modelopt_mixed`, B12X kernels; "approximately 166 GiB of vRAM" [4] |
| `RedHatAI/GLM-5.3-Flash-NVFP4` | 2026-08-27, changed 2026-09-18 | 197.9 GB | NVFP4 W4A4 compressed-tensors (159.47 GiB) | BF16 / BF16 | BF16 / BF16 | FP8 (7.10 GiB) | vLLM image `glm53-flash`, TP4 [5]; FreeToken known-good [40] |
| `RadixArk/GLM-5.3-Flash-NVFP4` | 2026-08-27, changed 2026-09-04 | 203.0 GB | NVFP4 W4A4, abs-max, ModelOpt 0.46 | NVFP4 / NVFP4 | BF16 / BF16 | BF16 (13.84 GiB) | SGLang `lmsysorg/sglang:glm-5.3-flash`, TP4 on 4× GB300 [6] |
| `LibertAIDAI/GLM-5.3-Flash-NVFP4` | 2026-08-26, changed 2026-08-30 | 194.7 GB | NVFP4 weight-only (W4A16) | BF16 / BF16 | BF16 / BF16 | NVFP4 experts (4.14 GiB) | not stated [7] |
| `local-inference-lab/GLM-5.3-Flash-NVFP4` | 2026-08-27, changed 2026-09-16 | 199.4 GB | QAD NVFP4 (200M-token distillation from BF16 teacher) | BF16 / BF16 | BF16 / BF16 | MXFP8 experts (7.31 GiB) | runtime supporting the mixed ModelOpt layout [8] |
| `local-inference-lab/...-NVFP4-CSF-QAD` | 2026-10-04 | 189.0 GB | as above, scale planes compressed losslessly | BF16 / BF16 | BF16 / BF16 | MXFP8 | vLLM with `--quantization nvfp4_csf`; licence LIL-1.0, not MIT [8] |
| `local-inference-lab/...-NVFP4-MXFP8-CSF-QAD` | 2026-10-03 | 177.8 GB | QAD NVFP4, CSF scales (150.90 GiB) | MXFP8 / BF16 | MXFP8 / MXFP8 | NVFP4 | vLLM `modelopt_mixed` + b12x; "GPU inference and multimodal quality evaluation have not been run" [C][8] |
| `local-inference-lab/...-NVFP4-Spark` | 2026-09-17 | 187.7 GB | NVFP4 (159.47 GiB) | MXFP8 / BF16 | MXFP8 / MXFP8 | 4.01 GiB | DGX Spark stack |
| `ormandj/GLM-5.3-Flash-W4A16-NVFP4-K32-Experts-FP8-WO` | 2026-08-31 | 178.1 GB | NVFP4 weight-only, E4M3 scale per 32 (150.61 GiB) | FP8 / BF16 | FP8 128×128 / FP8 | NVFP4 experts | `ghcr.io/ormandj/sglang-glm53-flash-sm120:v0.1.1`, two SM120 GPUs, "fits two 96 GB SM120 GPUs" [17] |
| `tenhkspark/GLM-5.3-Flash-NVFP4-h` | 2026-09-16 | 193.4 GB | NVIDIA NVFP4 W4A4 unchanged | W4A16 NVFP4 | W4A16 NVFP4 | BF16 | vLLM with author's `kda-quant` and `mla-quant` overlays [18] |
| `coolbho3k/GLM-5.3-Flash-NVFP4-Optimized` | 2026-09-03 | 187.6 GB | NVFP4, reconstruction-optimised scales | FP8 / FP8 | BF16 / FP8 | absent | patched vLLM (Marlin) [55] |
| `amd/GLM-5.3-Flash-Quark-MXFP4` | 2026-08-27, changed 2026-09-02 | 185.1 GB | OCP MXFP4 W4A4, E8M0 per 32 (150.61 GiB) | MXFP4 / FP8 | BF16 / FP8 | FP8 (6.98 GiB) | SGLang ROCm, native MXFP4 requires gfx950 (MI350X/MI355X) [9] |
| `intel-ai/GLM-5.3-Flash-MXFP4-Mixed-CT-AutoRound` (same size as `INCModel3/...`, 2026-08-31) | 2026-10-15 | 183.5 GB | MXFP4 W4A4, RTN (150.61 GiB) | MXFP8 / MXFP8 | BF16 / BF16 | MXFP4 experts | vLLM nightly ≥ v0.29.1rc0 [10][11] |
| `OneNexus/GLM-5.3-Flash-MXFP4` | 2026-08-30, changed 2026-09-14 | 195.6 GB | MXFP4 (150.61 GiB) | BF16 / BF16 | BF16 / BF16 | BF16 (13.84 GiB) | SGLang PR #39273 on 4× MI355X [13] |

Further NVFP4 copies and variants with the same expert payload (159.47 GiB): `AxionML/GLM-5.3-Flash-NVFP4` (byte size equal to RadixArk), `vcruz305/...-NVFP4`, `bullerwins/...-NVFP4`, `dabsLabs`, `mbehr90`, `tattrongvu`, `tiyuvta`, `Void-Z`, `HawkBearPig`, `shankinsonhf`, `nota-ai`, `axiomofmind` (W4A16 NVFP4) [M-here] `summary.txt`.

### INT4, INT5 and 8-bit safetensors

| Repository | Uploaded | Size | Routed experts | Shared / dense MLP | Attention (KDA / MLA) | MTP layer | Engines named by the publisher |
|---|---|---:|---|---|---|---|---|
| `Intel/GLM-5.3-Flash-W4A16-AutoRound` | 2026-08-31 | 181.5 GB | INT4 sym g128, AutoRound 200 iterations, GPTQ packing (147.29 GiB) | BF16 / BF16 | BF16 / BF16 | INT4 experts (3.85 GiB) | not stated on card [12] |
| `INCModel3/...-W4A16-RTN-AutoRound` | 2026-08-31 | 179.3 GB | INT4 g128 RTN | BF16 / BF16 (layer 0) | BF16 / BF16 | INT4 | not stated |
| `canada-quant/GLM-5.3-Flash-W4A16-MTP` | 2026-08-27, changed 2026-10-04 | 190.9 GB | INT4 GPTQ sym g128, compressed-tensors (146.18 GiB) | BF16 / BF16 | BF16 / BF16 | BF16 (13.84 GiB) | vLLM `glm53-flash-x86_64-cu130` (SM90); SM120 image `cstechdev/vllm:glm53-flash-nope-sm120-cu130-20260826-r1`, TP4 on RTX PRO 6000; upstream nightly ≥ 2026-09-08 boots it [16] |
| `wtdcode/GLM-5.3-Flash-AWQ-W4A16` | 2026-08-28 | 190.8 GB | INT4 AWQ sym g128, compressed-tensors (146.18 GiB) | BF16 / BF16 | BF16 / BF16 | BF16 | not stated [15] |
| `voska/GLM-5.3-Flash-W4A16`, `spele1100/...-AWQ-INT4` | 2026-08-29, 2026-08-31 | 190.8 GB each | INT4 g128 (same layout and byte size as wtdcode) | BF16 | BF16 | BF16 | not stated |
| `cyankiwi/GLM-5.3-Flash-AWQ-INT4` | 2026-08-29, changed 2026-09-09 | 197.2 GB | INT4 asymmetric g32 plus FP8-block and BF16 per module (166.75 GiB) | BF16+FP8 / FP8 | INT4 parts / INT4 parts | FP8 | vLLM fork `cyankiwi/vllm` branch `glm53-flash-ct`; "Stock vLLM cannot load it" [14] |
| `JANGQ-AI/GLM-5.3-Flash-W4A16` | 2026-08-30 | 194.7 GB | INT4 sym g32 (159.47 GiB) | BF16 / BF16 | BF16 / BF16 | INT4 | not stated |
| `graphistry/GLM-5.3-Flash-W4AFP8` | 2026-09-11 | 177.5 GB | INT4 g128 AWQ, static FP8 activations (146.18 GiB) | FP8 / FP8 | BF16 / FP8 | INT4 | SGLang from source + PR #39250, CUTLASS W4A8 on SM90 [57] |
| `Model-SafeTensors/GLM-5.3-Flash-INT4` | 2026-09-24 | 168.7 GB | INT4 128×128 blocks, `int4_a128` (141.82 GiB) | BF16 / FP8 | FP8 / FP8 | INT4 | no model card |
| `Justvugg/GLM-5.3-Flash-colibri-int4-g64` | 2026-08-29 | 194.7 GB | INT4 g64, colibrì container | BF16 | BF16 | INT4 | colibrì `glm53` engine only [56] |
| `spectator2026/GLM-5.3-Flash-W5-HQQ-g32` | 2026-10-05 | 243.2 GB | INT5 HQQ g32 (194.91 GiB) | BF16 | BF16 | BF16 | patched vLLM on 4× A100 [19] |
| `intel-ai/GLM-5.3-Flash-MXFP8-CT-AutoRound` | 2026-09-21 | 339.4 GB | MXFP8 W8A8, E8M0 per 32 (292.36 GiB) | MXFP8 | BF16 / BF16 | MXFP8 | vLLM nightly, TP4 on B300; needs DeepGEMM; "pipeline parallelism is gated off for this architecture" [C][11] |

### EXL3 checkpoints

Stock ExLlamaV3 (v1.4.5 or later) quantises every linear layer, attention included, at the target rate with a 6-bit head [20][25]. The TR3 and "selective" packs quantise only the routed experts and keep the rest at source precision; they need the publisher's runtime.

| Repository | Uploaded | Size | Routed experts | Other components | Engine | 
|---|---|---:|---|---|---|
| `turboderp/GLM-5.3-Flash-exl3` branch `4.05bpw` / `3.05bpw` / `sc_3.10bpw` | 2026-08-28, changed 2026-10-13 | 165.2 / 125.3 / 128.0 GB | EXL3 4.05 / 3.05 / 3.10 bpw (`sc_` = self-calibrated) | EXL3 at the same rate | ExLlamaV3 v1.4.5 or `dev` [20]; Project Maya, experimental [38] |
| `jmoney54378256438905/GLM-5.3-Flash-4.65bpw-exl3` | 2026-09-04 | 189.6 GB | EXL3 4.67 bpw `-hq` (164.95 GiB) | EXL3, head 6 bpw; MTP inline | ExLlamaV3 v1.4.5 / TabbyAPI [25] |
| `Terra3312/GLM-5.3-Flash-EXL3-4bpw-MUL1` | 2026-08-30 | 163.4 GB | EXL3 4.0 bpw, `mul1` codebook (142.17 GiB) | EXL3; head and vision 6 bpw | ExLlamaV3 |
| `brandonmusic/GLM-5.3-Flash-tr3-4bpw` (the registry names `Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw` a byte-identical mirror; `manateelazycat/...-EXL3-TR3-4bpw` is a further TR3 4-bpw repository of 175.7 GB, not compared) | 2026-08-27, changed 2026-09-10 | 175.8 GB | TR3 (EXL3 MCG) K4 | source precision | custom vLLM/B12X image `verdictai/glm53-flash-exl3-k4:r19-sm120-tp2-ep2-dcp2-v84-dflash2`, TP2/EP2 on two SM120 GPUs; ShapleyMCG licence [22] |
| `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold` | 2026-10-02 | 175.7 GB | EXL3 4 bpw, new calibration | source precision | TensorFold, 2× DGX Spark; Apache-2.0 [23] |
| `satgeze/GLM-5.3-Flash-EXL3-TR3-3.5bpw` | 2026-08-29, changed 2026-09-03 | 156.3 GB | TR3 mixed K3/K4, 3.5 bpw | source precision | author's TP2 recipe on 2× RTX PRO 6000 [26] |
| `0xSero/GLM-5.3-Flash-EXL3-Q4` / `-EXL3-3.0bpw` | 2026-08-27, changed 2026-09-07 | 187.6 / 149.6 GB | selective EXL3 4.0 / 3.0 bpw, TP4-sliced | BF16 source precision | custom loader; "Not yet run as a full server" [24] |
| `wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3-v1` / `-K3.25-v1` | 2026-08-29 / 2026-09-05 | 136.8 / 146.3 GB | EXL3 K3 / K3.25 | source precision | author's B12X/vLLM recipe; no stock-vLLM claim [59] |
| `malaiwah/GLM-5.3-Flash-TR3-6bpw` / `-8bpw` | 2026-08-28, changed 2026-09-08 | 253.7 / 331.6 GB | TR3 K6 / K8 | source precision | publisher's scorer; KL reference packs [27] |
| `anthori/GLM-5.3-Flash-EXL3-Q8Core-Q3Q4Q6` | 2026-09-10 | 187.0 GB | EXL3 mixed 3/4/6 | 8-bit core | not read |

### GGUF checkpoints (routed gate/up at 3 bits or more)

Upstream llama.cpp loads the `glm5-next` architecture since PR #27773 was merged on 2026-09-30 [42]. Files written before the merge used other tensor names; a maintainer stated on 2026-10-01 that support "does not work with Unsloth GGUFs until they are updated" [43], and unsloth replaced its shard headers on 2026-10-05 ("Update shards due to upstream changes") [M-here] `unsloth-commits.json`. Two files carry the pre-merge architecture string `glm5next` and cannot match upstream's `glm5-next` [M-here]: `lte-ai/...-Q23-assembled` and `onicubag/...-IQ6_K`.

| Repository and file | Uploaded | Size | Routed experts (gate/up, down) | Shared / attention | Engine |
|---|---|---:|---|---|---|
| `unsloth/GLM-5.3-Flash-GGUF` UD-Q6_K_XL / UD-Q5_K_XL / Q8_0 / BF16 | 2026-08-26, shards changed 2026-10-05 | 291.8 / 240.3 / 341.0 / 641.6 GB | UD-Q5_K_XL: Q5_K / Q6_K, edge layers Q8_0 (209.69 GiB) | Q8_0 / Q8_0 | upstream llama.cpp after the 2026-10-05 shard update; unsloth fork PR #61 [28][29] |
| same, UD-Q4_K_XL | same | 199.7 GB (185.98 GiB) | Q4_K / Q5_K, edge layers Q6_K (172.74 GiB) | Q8_0 / Q8_0 | same |
| same, UD-IQ4_XS | same | 156.8 GB (146.04 GiB) | IQ3_S / IQ4_XS, edge Q6_K (133.82 GiB) | Q8_0 / Q8_0 | same |
| same, UD-Q3_K_XL | same | 147.5 GB (137.39 GiB) | IQ3_XXS / IQ4_XS, edge Q6_K (125.17 GiB) | Q8_0 / Q8_0 | same |
| same, UD-IQ3_XXS | same | 120.4 GB | not read | not read | same |
| `bartowski/GLM-5.3-Flash-BF16-GGUF` Q8_0 to IQ3_XXS (16 files, 341.5-138.8 GB) | 2026-09-30 | Q4_K_M 200.8 GB, Q3_K_M 155.0 GB | Q4_K_M: Q4_K, Q6_K, Q5_K (173.65 GiB); Q3_K_M: Q3_K, Q4_K, Q5_K (130.99 GiB) | Q8_0 / Q8_0; MTP Q4_0 | llama.cpp release b11279; MTP with `--spec-type draft-mtp` [C][30] |
| `ggml-org/GLM-5.3-Flash-GGUF` Q4_K | 2026-10-03, changed 2026-10-08 | 181.4 GB | Q4_K (159.47 GiB) | Q8_0 / Q8_0; MTP in separate `mtp-*.gguf` (Q8_0 9.3 GB, Q4_0 4.9 GB) | upstream llama.cpp / `llama serve` [31] |
| `AesSedai/GLM-5.3-Flash-GGUF` Q5_K_M / Q4_K_M / IQ4_XS | 2026-08-30 | 240.8 / 202.0 / 159.2 GB | Q4_K_M: Q4_K / Q5_K (171.28 GiB); IQ4_XS: IQ3_S / IQ4_XS (131.41 GiB) | Q8_0 / Q8_0 | made for PR #27773 before its merge; upstream compatibility after the naming change not verified [32] |
| `antirez/glm-5.3-flash-gguf` Q4_K / FP8 | 2026-08-27 | 190.9 / 327.2 GB | Q4_K (159.47 GiB) / FP8 | Q8_0 / BF16 KDA | no model card; arch `glm5-next`; an ELVEZ derivative names a ds4-based engine [52] |
| `peasantsmith/GLM-5.3-Flash-Maya-GGUF` Maya-L | 2026-10-07 | 156.3 GB (145.57 GiB) | IQ3_S / IQ4_XS, sensitive layers Q5_K, GPTQ-style error-feedback rounding from FP8 statistics | Q6_K / Q6_K | Project Maya [35][38] |
| `pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF` 3.5-bit | 2026-09-13 | 137.1 GB (127.65 GiB) | GSQ grid in Q3_K containers, some Q2_K and Q4_K (Q3_K 101.51 GiB) | Q8_0 / Q8_0 | llama.cpp at PR #27773 commit + `native-f32-mmf.patch` [34] |
| `onicubag/GLM-5.3-Flash-IQ6_K-GGUF` | 2026-09-26 | 266.4 GB | IQ6_K (ggml type 141, ik_llama.cpp type) | IQ6_K / Q8_0 | arch `glm5next`; card has no runtime statement [60] |
| `elvezjp/GLM-5.3-Flash-ELVEZ-KDA-Q8_0-gguf` | 2026-09-15 | 186.6 GB | antirez Q4_K | KDA requantised BF16 → Q8_0 | ELVEZ's ds4 fork, Metal only [52] |
| `DevQuasar/zai-org.GLM-5.3-Flash-GGUF` Q3_K_M to Q8_0 | 2026-08-26 | 149.4-333.3 GB | not read | not read | made before the upstream merge |

### Expert-pruned checkpoints

| Repository | Uploaded | Size | Experts kept per layer | Precision | Engine | Quality evidence |
|---|---|---:|---|---|---|---|
| `OpenMOSE/GLM-5.3-Flash-REAP-250B-A18B` | 2026-08-27 | 264.9 GB | 228 of 288 (domain-aware REAP); MTP keeps 288 | FP8 128×128, unchanged | transformers; engines that size MTP from `n_routed_experts` "may fail" [C][46] | KL 0.453, top-1 86.0%, perplexity 4.181 vs 4.068 [M-OpenMOSE] |
| `inference-optimization/GLM-5.3-Flash-MEP50` | 2026-08-26 | 172.4 GB | 144 (router-weight magnitude) | FP8 | not stated [50] | none |
| `patrickbdevaney/GLM-5.3-Flash-REAP50-FP8-v2` / `-NVFP4-v2` / `-GGUF` | 2026-08-29 to 2026-10-12 | 344.9 / 205.9 / 433.5 GB (repos hold several versions) | 144 (REAP, scalar healing) | FP8 / NVFP4 / IQ3_M-Q4_K_S | patched llama.cpp fork for GGUF [47] | top-1 0.842, top-k KL 0.6503 on 241,516 held-out tokens vs unpruned FP8 [M-patrickbdevaney] |
| `autotrust/GLM5.3-Flash-E256` / `E224` / `E192-DGX-Spark` | 2026-10-06 to 2026-10-09 | 177.5 / 175.9 / 139.5 GB | 256 / 224 / 192 | NVFP4 W4A4, BF16 rest | vLLM 0.31.0, 2× DGX Spark (measured on 1× B200) [48] | E224: GPQA Diamond 90.9%, AIME 2025 88.3% [M-autotrust, B200] |
| `lapadatbogdan/GLM-5.3-Flash-REAP144-Coder-GGUF` | 2026-10-13 | 272.1 GB | 144, Python agentic sessions only | Q8 to IQ2_XXS | llama.cpp `79e2e74`; Maya | KL 0.73 to the full model; card warns of loops and arithmetic errors outside Python [C][49] |
| `Asilarkness/...-Agentic-NVFP4-112E` and two `...-Pruned` NVFP4 repos | 2026-09-03 to 2026-10-13 | 66.5-73.6 GB | 112 | NVFP4 | not read | none; two of the three are behaviour-modified |

### 2-bit files (listed only as existing)

Excluded by the Star Colonel. No quality analysis follows.

| Repository | Files |
|---|---|
| `unsloth/GLM-5.3-Flash-GGUF` | UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS, UD-Q2_K_XL (93.1-108.7 GB; UD-Q2_K_XL gate/up IQ2_XS [M-here]) |
| `bartowski/GLM-5.3-Flash-BF16-GGUF` | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M, Q2_K (74.8-125.7 GB) |
| `ggml-org/GLM-5.3-Flash-GGUF` | Q2_K, Q2_K_S |
| `AesSedai/GLM-5.3-Flash-GGUF` | IQ2_S, IQ3_S (gate/up IQ2_S) |
| `aj9o9/GLM-5.3-Flash-GGUF` | AJ-IQ2_XXS, AJ-IQ3_XXS (gate/up IQ2_S) |
| `antirez/glm-5.3-flash-gguf` | Q2 (IQ2_XXS / Q2_K, 96.5 GB) |
| `lte-ai/GLM-5.3-Flash-Strata-Q2Q3-Experts` | Q23-assembled, REAP224, REAP50, `experts-q22/q23` sidecars (gate/up Q2_K) |
| `peasantsmith/GLM-5.3-Flash-Maya-GGUF` | Maya-S, Maya-S24, Maya-M (gate/up IQ2_XXS / IQ2_S) |
| `kyuz0/GLM-5.3-Flash-Mixed-Q2-Q4-GGUF` | layers 3-28 IQ2_XXS / Q2_K |
| `turboderp/GLM-5.3-Flash-exl3` | 2.05bpw, sc_2.10bpw, sc_2.60bpw |
| Other EXL3 and trellis | `0xSero/...-TR3-2.0bpw`, `0xSero/...-EXL3-Spark`, `r0b0tlab/...-2.25bpw-sm121`, `NicSir/...-2.72bpw`, `philbert440/GLM-5.3-Flash-EXL3` (about 2.1 bpw, V100 tile order), `yamz-labs/GLM-5.3-Flash-EXL3-Yamz`, `TheDrainFlorist/...-VQ-2.7bpw`, `beamster/...-Sushi-2bpw` and `-2.4bpw` |
| Other GGUF | `YTan2000/...-TQ3_4S` (2-bit routed experts per card), `autotrust/GLM-5.3-Flash-GGUF-DGX-Spark`, `sayyidfareed/...-Spark-Q2XL-MTP`, `D9010/...-86GB`, `Baekpica/...-VQ-GGUF`; `pfeifferj` and `neuralll` GSQ-RCO 3.0-bit (overall 2.9996 bpw; expert type mix not read, may fall under the exclusion) |

### Formats outside this workstation's CUDA stack

- Apple: 56 MLX and oMLX repositories, `beamster` Sushi packs, `OpensourceWTF` streaming repack (card not read), ELVEZ Metal file
- AMD: `amd/GLM-5.3-Flash-Quark-MXFP4` and `OneNexus` (native MXFP4 on gfx950 only), `amd/GLM-5.3-Flash-EXTENSOR` (EXTENSOR 3.0.0 runtime, "not compatible with llama.cpp" [54]), `PaoAI/...-ROCmFP4-STRIX-*`, `djdeniro/...-8xR9700`
- DGX Spark packs: `jarrelscy/GLM-5.3-Flash-NestQuant-1.5-4bit` (decode KLD 0.0901 over 8,188 positions [M-jarrelscy] [51]), `local-inference-lab/...-Spark`, `autotrust`, `r0b0tlab`

## Quality against the official checkpoint

### One shared protocol: the brandonmusic BF16 teacher-logit panel

The registry `malaiwah/quant-fidelity-registry` (revision `394b6475`, last changed 2026-09-10) records KL divergence measurements with their pipelines and receipts [21]. The panel `panel--glm53.brandonmusic.final25` holds 25 windows of 2,048 tokens (51,175 scored positions) from an author-built corpus over general, legal, code-agentic and reasoning text; the reference is `zai-org/GLM-5.3-Flash-BF16@a6c167b6` FP32 logits; KL(reference ‖ candidate) is computed over the full vocabulary in float64. The registry marks the panel's contamination guard as weak (role separation only).

| Checkpoint | Mean KL (nats) | Top-1 agreement | Lane and pipeline | Comparability |
|---|---:|---:|---|---|
| BF16 against itself, same stack | 0.0000 | 100% | H200, transformers layer-outer | floor, strict |
| BF16 streaming floor | 0.0115 | - | H200 single-GPU streaming scorer (EP8 emulated) | floor for the streaming rows |
| BF16 replay floor, cross-stack | 0.0127 | 96.65% | vLLM replay against a teacher captured on transformers/B200 | floor for the cross-stack row |
| Official FP8 `zai-org/GLM-5.3-Flash@3f1971b7`, cross-stack | 0.0206 | 95.63% | same as the row above | advisory |
| `malaiwah/GLM-5.3-Flash-TR3-8bpw` | 0.0124 | - | streaming | advisory |
| `malaiwah/GLM-5.3-Flash-TR3-6bpw` | 0.0137 | 96.56% | streaming; 0.0137 also on the packed TP4 scorer (strict) | advisory / strict |
| `brandonmusic/GLM-5.3-Flash-tr3-4bpw` | 0.0246 | - | author's packed scorer, sealed EP8 lane | advisory |
| `Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw` (byte-identical mirror of brandonmusic) | 0.0255 | 95.31% | streaming | advisory |
| `turboderp/GLM-5.3-Flash-exl3` 4.05bpw (stock ExLlamaV3, all linears quantised) | 0.0255 | 95.10% | streaming | advisory |
| `0xSero/GLM-5.3-Flash-EXL3-Q4` | 0.0273 | - | packed TP4 scorer | advisory |
| `satgeze/GLM-5.3-Flash-EXL3-TR3-3.5bpw` | 0.0297 | - | five-run gate, card states the 4-bpw reference as 0.024555 | [C][26] |
| `0xSero/GLM-5.3-Flash-EXL3-3.0bpw` | 0.0505 | 93.00% | streaming | advisory |
| `wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3-v1` | 0.0506 | 93.09% | H200, transformers layer-outer | advisory |

Source: [M-registry contributors] `registry/measurements.jsonl`, rows `measurement--glm53.*.brandonmusic-final25`; satgeze from its card. The registry pipelines run on one H200 (streaming and layer-outer lanes) or on the authors' own two-GPU SM120 stacks.

How to read it:

- Rows on different lanes include different stack noise: the BF16 model replayed on another stack already scores 0.0115-0.0127, so only the excess over the matching floor is quantisation loss [21]
- The registry's NVFP4 rows (0.0548-0.0605 on a single 2,047-token window, against 0.0246 for official FP8 on the same window and runtime) belong to a non-downloadable brandonmusic build that also quantises attention; the registry states "No downloadable checkpoint exists" for it [21]
- No public NVFP4, MXFP4, INT4 or GGUF GLM-5.3-Flash checkpoint is on this panel

### Publisher KL and perplexity on their own protocols

These numbers are not comparable across rows unless the protocol column matches.

| Checkpoint | Reference | Protocol | Result | Source |
|---|---|---|---|---|
| unsloth UD-Q6_K_XL / UD-Q5_K_XL / UD-Q4_K_XL / UD-IQ4_XS / UD-Q3_K_XL / UD-IQ3_XXS | not stated | not published (corpus, context, base logits and hardware absent) | mean KLD 0.0190 / 0.0271 / 0.0493 / 0.1167 / 0.1597 / 0.2838; top-1 95.23 / 94.35 / 92.22 / 88.18 / 86.25 / 81.63% | [C][29] |
| AesSedai Q5_K_M / Q4_K_M / IQ4_XS | BF16 logits | wikitext-2 test, 565 chunks × 512 tokens, `llama-perplexity --kl-divergence`, 8× RTX PRO 6000 Max-Q, `n_seq=16` | KLD 0.0279 / 0.0502 / 0.1174; PPL +0.55% / +1.83% / +6.98%; same top token 92.22% for Q4_K_M | [M-AesSedai][32] |
| `0xSero/GLM-5.3-Flash-EXL3-Q4` | BF16 source | wikitext-2-raw-v1 test, 32 × 2,048 tokens (65,504 positions), 4× RTX 3090 | forward KL 0.0658, top-1 91.70%, PPL 3.2755 vs 3.1994 (+2.38%) | [M-0xSero][24] |
| `Mia-AiLab/...-EXL3-4bpw-TensorFold` vs brandonmusic TR3-4bpw | official FP8 (rev `eb9eb208`), reference log-probs stored as FP16 | wikitext-2 16 × 2,048 and a workload set 24 × 4,096 in the chat template, as served by TensorFold on 2× DGX Spark | KL 0.0903 / 0.3150 against 0.0990 / 0.3271 | [M-Mia-AiLab][23] |
| `spectator2026/GLM-5.3-Flash-W5-HQQ-g32` | BF16 | wikitext / multi-turn agentic text | KL 0.042 / 0.081 | [M-spectator2026][19] |
| `pfeifferj` GSQ-RCO 3.5-bit | Q8_0 converted from FP8 (MTP excluded) | 8 × 1,024-token contexts, 4,088 tokens; KL approximate (reference cache stores quantised log-probabilities) | PPL 3.5431 vs 3.3909 (+4.49%), KL 0.0713 | [M-pfeifferj][34] |
| `peasantsmith` Maya-L | official FP8 run layer by layer in PyTorch | 7,672 held-out positions, quants through Project Maya's engine | same top token 90.0%, KL 0.188 | [M-peasantsmith][35] |
| `tenhkspark/GLM-5.3-Flash-NVFP4-h` | stock `nvidia/GLM-5.3-Flash-NVFP4` | inline Japanese probe, same serving stack | perplexity ratio 1.051 | [M-tenhkspark][18] |

Protocol caveat: aj9o9 reports that `llama-perplexity` with more than one sequence per batch (`n_seq` > 1) returned `nan` or diverging values on this architecture with llama.cpp PR #27752 at commit `24652c57a`, and uses `-b 512` [C][33]. AesSedai's table used `n_seq=16` on a later build [M-here] `readme/AesSedai_kld_Q4_K_M.md`. Whether the defect affects AesSedai's numbers is not established.

### Task benchmarks with a matched baseline

| Checkpoint | Baseline | Protocol and hardware | Checkpoint / baseline | Source |
|---|---|---|---|---|
| `nvidia/GLM-5.3-Flash-NVFP4` | BF16 | GPQA Diamond, SciCode, MMMU Pro, AA-LCR, IFBench, Terminal-Bench 2.1; temperature 1.0, top-p 0.95, up to 327,680 tokens; GB200 | 0.9211 / 0.9217, 0.5769 / 0.5621, 0.763 / 0.7688, 0.7106 / 0.71, 0.6054 / 0.613, 0.8315 / 0.8258 | [M-NVIDIA][3] |
| `nvidia/GLM-5.3-Flash-FP4-Local` | BF16 | GPQA Diamond (198), ToolEvalBench; hardware not stated | 91.3% / 92.1%, 92.4% / 91.9% | [M-NVIDIA][4] |
| `intel-ai/...-MXFP8-CT-AutoRound` | BF16 (reference table supplied, not re-run) | lm-eval 0.4.13, vLLM TP4 on 4× B300, thinking off, `max_model_len` 8,192; GSM8K 5-shot chat, MMLU/PIQA/HellaSwag 0-shot log-likelihood | average 0.8411 / 0.8399 (GSM8K 0.9742, MMLU 0.8668, PIQA 0.8313, HellaSwag 0.6919) | [M-Intel][11] |
| `intel-ai/...-MXFP4-Mixed-CT-AutoRound` | same | same | average 0.8366 / 0.8399 (99.61%); MMLU 0.8581 / 0.8666 | [M-Intel][10] |
| `Intel/GLM-5.3-Flash-W4A16-AutoRound` | same | same | average 0.8386 / 0.8399 (99.84%); GSM8K 0.9712 / 0.9735 | [M-Intel][12] |
| `OneNexus/GLM-5.3-Flash-MXFP4` | `amd/...-Quark-MXFP4` | greedy, fixed subsets; 4× MI355X, SGLang | GSM8K-500 98.0 / 98.2%, MMLU-500 85.6 / 84.6%, GPQA 70.2 / 66.7% (p = 0.458 and 0.265; 43-61 truncations per set) | [M-OneNexus][13] |
| `ormandj/...-W4A16-NVFP4-K32-Experts-FP8-WO` | BF16 served the same way | GSM8K 1,319, zero-shot, greedy, two SM120 GPUs | 96.9%, "within repetition spread" of BF16 | [C][17] |
| `peasantsmith` Maya-L | official FP8 | ARC-E, ARC-C, HellaSwag, WinoGrande, PIQA, 400 questions each, log-likelihood scoring | average 81.8 / 82.5 (99.2%) | [M-peasantsmith][35] |
| `pfeifferj` GSQ-RCO 3.5-bit | Q8_0 from FP8 | MMLU-Pro, 2,000 stratified questions, zero-shot single-token log-probabilities, no reasoning | 60.55% / 61.95% (−1.40 pp, exact p = 0.0241) | [M-pfeifferj][34] |
| `Mia-AiLab/...-4bpw-TensorFold` | brandonmusic TR3-4bpw | GSM8K-250 greedy, HumanEval 164 greedy, HumanEval+/MBPP+ 542 thinking on; 2× DGX Spark | 98.8 / 98.0%, 95.7 / 97.6%, 86.5 / 86.3%; neither difference significant per the card | [M-Mia-AiLab][23] |
| `canada-quant/GLM-5.3-Flash-W4A16-MTP` | an EXL3 checkpoint on the same 2× DGX Spark | AIME 2026, n = 120, max thinking, 131,072-token budget | 85.0% / 80.0% | [M-canada-quant][16] |

### Task benchmarks without a matched baseline

| Checkpoint | Protocol and hardware | Score | Source |
|---|---|---|---|
| `RedHatAI/GLM-5.3-Flash-NVFP4` | lm-eval and lighteval via vLLM, 3 seeds (8 for AIME) | GSM8K Platinum 97.74%, MATH-500 94.87%, AIME 2025 86.67%, GPQA Diamond 90.57% | [M-RedHatAI][5] |
| `RadixArk/GLM-5.3-Flash-NVFP4` | SGLang TP4 on 4× GB300, temperature 1.0 | GSM8K 97.14% (1,319 × 4 seeds), AIME 2026 92.45% (1,920 generations), Terminal-Bench 2.1 83.1% (74 of 89, terminus-2 agent) | [M-RadixArk][6] |
| `amd/GLM-5.3-Flash-Quark-MXFP4` | sgl-eval, thinking, 4× MI350X | GSM8K 97.19% (1,282 of 1,319) | [M-AMD][9] |
| `canada-quant/GLM-5.3-Flash-W4A16-MTP` | H100 TP4 and RTX PRO 6000 TP4 | AIME 2025 0.8833 (H100) and 0.8083 / 0.8000 (RTX PRO 6000); GPQA Diamond 0.8586 on both; GSM8K 0.9704-0.9750 | [M-canada-quant][16] |
| `satgeze/GLM-5.3-Flash-EXL3-TR3-3.5bpw` | 2× RTX PRO 6000 TP2 | GSM8K 96.89, MATH-500 77.8, HumanEval 82.3 raw | [M-satgeze][26] |

canada-quant attributes its RTX PRO 6000 AIME 2025 gap (0.8083 against 0.8833 on H100) to about 63% token-budget exhaustion and about 37% "SM120 kernel numerics (near-tie argmax flips vs SM90)" [C][16].

## Strata and the my-gpu recipes against these checkpoints

The workstation's recipes are in `.claude/skills/my-gpu/references/recipes/`. The table maps each to GLM-5.3-Flash checkpoints. Engine performance on this host is the subject of the engine reports, not of this one.

| Recipe | Engine | GLM-5.3-Flash support on 2026-10-16 | Checkpoints it loads | Source |
|---|---|---|---|---|
| r13 | Strata (Niko1221) | Not merged upstream: issue #2067 open (2026-10-12); draft PRs #1420 "Add optional GLM-5.3-Flash support from Project Maya" (2026-10-07) and #1476 (2026-10-08) open; PRs #1315 and #1770 closed. The README read on 2026-10-16 names only the Qwen3.8-Flash-Next family | none upstream | [39] |
| r13 variant | LightTransport Strata fork, branch `glm53f` | Working fork, "October 2026" release notes; build with `-DCMAKE_CUDA_ARCHITECTURES=120`; tested on RTX 5060 Ti 16 GB, RX 9070 XT, RTX 3070, 2× V100; no RTX PRO card tested | `lte-ai/GLM-5.3-Flash-Strata-Q2Q3-Experts` (Q23, REAP224, REAP50 files) and unsloth UD-Q2_K_XL shards plus sidecars: all 2-bit-class, so excluded; other GGUFs untested ("other engines have not been tested" is the card's statement for the sidecars) | [36][37] |
| r13 variant | Project Maya (`mw00/project-maya`), "Maya's engine started from Strata's and was rewritten for GLM-5.3-Flash" | Released, latest version in its benchmark table v1.1.13; NVIDIA compute capability 7.0 or newer, Blackwell needs CUDA 12.8+, up to 16 GPUs; OpenAI and Anthropic APIs | Maya-L (not 2-bit), Maya-S/S24/M (2-bit), turboderp EXL3 3.05 and 4.05 bpw (experimental, NVIDIA only) | [38] |
| r11 | FreeToken | Supported: `docs/models.md` lists GLM-5.3-Flash with `RedHatAI/GLM-5.3-Flash-NVFP4` as known-good, "other checkpoints of the same architectures work too" [C]; vision tower streamed under `--mm-encoder-weights host` | HF safetensors only: RedHatAI NVFP4 tested by FreeToken; official FP8 and other NVFP4 not listed | [40] |
| r10, r4 | vLLM | Merged in PR #53906 (shown beside the merge line: 2026-09-03); first tag v0.29.1rc0 [C][11]; DSA indexer needs DeepGEMM, pipeline parallelism gated off, TP must divide 64 heads [C][11] | official FP8 and BF16; compressed-tensors NVFP4 and INT4 (RedHatAI, canada-quant, wtdcode, voska, Intel MXFP4/MXFP8); ModelOpt NVFP4 (NVIDIA); FP4-Local, cyankiwi, ormandj, tenhkspark and TR3 packs need forks or community images | [3][5][11][16][45] |
| r5, r9 | llama.cpp | Merged in PR #27773 on 2026-09-30 (text and vision; KDA reuses Kimi code); MTP draft head in PR #27917, open draft (`--spec-type draft-mtp`) | GGUFs with arch `glm5-next` and post-merge tensor names: ggml-org, bartowski, unsloth (after 2026-10-05), Maya; not `glm5next` files | [42][44] |
| r7 | dual-card capacity (layer split) | vLLM: pipeline parallelism gated off for `glm5_next` [C][11], so a layer split is not available there; llama.cpp layer split not verified for this architecture | - | [11] |
| r8 | speculative decoding (MTP) | The official checkpoint carries one MTP layer (6.98 GiB FP8) | MTP kept: official, most safetensors repos, unsloth, bartowski (Q4_0), Maya; removed: `coolbho3k`, `aj9o9`, `amd/...-EXTENSOR`; ggml-org ships it as separate `mtp-*.gguf` files | [M-here]; [31][33][54] |
| none yet | KTransformers | Tutorial reads the official FP8 weights directly; NVIDIA SM89 and SM120; AVX-512 FP8 CPU expert kernel; "Reserve at least 350 GB of available system memory" | official FP8 | [41] |
| none yet | ExLlamaV3 / TabbyAPI | v1.4.5 or `dev` | turboderp, jmoney, Terra3312 and other stock EXL3 packs; TR3 and selective packs need their authors' runtimes | [20][25] |

Published two-card SM120 stacks (`nvidia/...-FP4-Local`, `ormandj`, `brandonmusic`, `satgeze`) all run tensor or expert parallelism across two SM120 cards, named as 96 GB RTX PRO 6000 cards by NVIDIA, ormandj and satgeze [4][17][22][26]. On this workstation the second card has 72 GB and drives the display, and tensor parallelism across two cards ran at about 0.5× one card (rounds E23/E24, workflow brief).

## Weight bytes against the two-card VRAM pool

Free VRAM [E] from the DeepSeek V4.1 Flash research: RTX PRO 6000 97,887 MiB minus 26,336 MiB held by another project = 71,551 MiB; RTX PRO 5000 73,415 MiB minus about 2,048 MiB for the display = 71,367 MiB; sum about 139.6 GiB, or about 165.3 GiB without the other project's process (`reports/research/deepseek-v41/02-checkpoints-quality.md`, line 346). Weights only; KV cache, recurrent state, activations and CUDA graphs need additional memory.

| Weight bytes | Non-2-bit checkpoints (tensor GiB) | Status [E] |
|---|---|---|
| ≤ 139.6 GiB | turboderp EXL3 3.05bpw (116.7, branch total), sc_3.10bpw (119.2); wrldsuksgo2mars K3 (127.4, repo total); pfeifferj GSQ-RCO 3.5-bit (127.65); autotrust E192 pruned NVFP4 (129.82); unsloth UD-Q3_K_XL (137.39); 0xSero EXL3 3.0bpw (139.3, repo total, not runnable as published) | Fit while the other project runs; UD-Q3_K_XL and 0xSero leave under 2.5 GiB |
| 139.6-165.3 GiB | Maya-L (145.57); satgeze TR3 3.5bpw (145.6, repo total); unsloth UD-IQ4_XS (146.04); AesSedai IQ4_XS (148.24); bartowski Q3_K_M (144.36); Terra3312 EXL3 4bpw (152.04); turboderp 4.05bpw (153.8, branch total); Model-SafeTensors INT4 (157.12); autotrust E224 (157.71); MEP50 and REAP50-FP8 pruned (160.57); NVIDIA FP4-Local (165.24) | Fit only without the other project's 26 GiB; FP4-Local leaves no headroom |
| > 165.3 GiB | every full NVFP4, MXFP4, AWQ, GPTQ/AutoRound W4A16, Q4_K and larger GGUF, EXL3 above 4.05 bpw | Need expert offload to host RAM or streaming |

## Open questions

1. Whether `zai-org/GLM-5.3-Flash-BF16` is an exact upcast of the FP8 release (claimed by patrickbdevaney [47]); a byte-level check needs tensor samples, which this step did not download
2. KL of any NVFP4, MXFP4 or INT4 checkpoint on the brandonmusic panel; only EXL3/TR3 and official FP8 are measured there
3. Unsloth's KLD protocol (corpus, context, base logits) is not published
4. Whether AesSedai's 2026-08-30 GGUFs load in upstream llama.cpp after the tensor renaming of PR #27773, and whether `n_seq=16` affected its KLD table
5. Whether the LightTransport Strata fork or Project Maya loads non-2-bit GGUFs other than Maya-L (for example unsloth UD-Q3_K_XL or UD-IQ4_XS)
6. Whether FreeToken loads the official FP8 checkpoint or NVIDIA's NVFP4 as well as RedHatAI's

## Sources

All read on 2026-10-16.

1. Official FP8 checkpoint, card, `config.json`, `.eval_results/`, API - https://huggingface.co/zai-org/GLM-5.3-Flash, https://huggingface.co/api/models/zai-org/GLM-5.3-Flash?blobs=true
2. Official BF16 checkpoint - https://huggingface.co/zai-org/GLM-5.3-Flash-BF16
3. NVIDIA NVFP4 - https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4
4. NVIDIA FP4-Local - https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local
5. RedHatAI NVFP4 - https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4
6. RadixArk NVFP4 - https://huggingface.co/RadixArk/GLM-5.3-Flash-NVFP4
7. LibertAIDAI NVFP4 - https://huggingface.co/LibertAIDAI/GLM-5.3-Flash-NVFP4
8. Local Inference Lab NVFP4, CSF-QAD, NVFP4-MXFP8-CSF-QAD, Spark - https://huggingface.co/local-inference-lab/GLM-5.3-Flash-NVFP4 and sibling repositories
9. AMD Quark MXFP4 - https://huggingface.co/amd/GLM-5.3-Flash-Quark-MXFP4
10. Intel MXFP4 mixed - https://huggingface.co/intel-ai/GLM-5.3-Flash-MXFP4-Mixed-CT-AutoRound
11. Intel MXFP8 - https://huggingface.co/intel-ai/GLM-5.3-Flash-MXFP8-CT-AutoRound
12. Intel W4A16 AutoRound - https://huggingface.co/Intel/GLM-5.3-Flash-W4A16-AutoRound
13. OneNexus MXFP4 - https://huggingface.co/OneNexus/GLM-5.3-Flash-MXFP4
14. cyankiwi AWQ - https://huggingface.co/cyankiwi/GLM-5.3-Flash-AWQ-INT4
15. wtdcode AWQ - https://huggingface.co/wtdcode/GLM-5.3-Flash-AWQ-W4A16
16. canada-quant W4A16 and `BENCHMARKS.md` - https://huggingface.co/canada-quant/GLM-5.3-Flash-W4A16-MTP
17. ormandj two-RTX-PRO-6000 checkpoint - https://huggingface.co/ormandj/GLM-5.3-Flash-W4A16-NVFP4-K32-Experts-FP8-WO
18. tenhkspark NVFP4-h - https://huggingface.co/tenhkspark/GLM-5.3-Flash-NVFP4-h
19. spectator2026 W5 - https://huggingface.co/spectator2026/GLM-5.3-Flash-W5-HQQ-g32
20. turboderp EXL3 - https://huggingface.co/turboderp/GLM-5.3-Flash-exl3
21. Quant fidelity registry, revision 394b6475 - https://huggingface.co/datasets/malaiwah/quant-fidelity-registry
22. brandonmusic TR3 4bpw - https://huggingface.co/brandonmusic/GLM-5.3-Flash-tr3-4bpw
23. Mia-AiLab EXL3 TensorFold - https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold
24. 0xSero EXL3 Q4 and 3.0bpw - https://huggingface.co/0xSero/GLM-5.3-Flash-EXL3-Q4, https://huggingface.co/0xSero/GLM-5.3-Flash-EXL3-3.0bpw
25. jmoney EXL3 4.65bpw - https://huggingface.co/jmoney54378256438905/GLM-5.3-Flash-4.65bpw-exl3
26. satgeze TR3 3.5bpw - https://huggingface.co/satgeze/GLM-5.3-Flash-EXL3-TR3-3.5bpw
27. malaiwah TR3 6bpw and 8bpw - https://huggingface.co/malaiwah/GLM-5.3-Flash-TR3-6bpw
28. unsloth GGUF and commit history - https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF, https://huggingface.co/api/models/unsloth/GLM-5.3-Flash-GGUF/commits/main
29. unsloth guide with the KLD table - https://unsloth.ai/docs/models/glm-5.3-flash
30. bartowski GGUF - https://huggingface.co/bartowski/GLM-5.3-Flash-BF16-GGUF
31. ggml-org GGUF - https://huggingface.co/ggml-org/GLM-5.3-Flash-GGUF
32. AesSedai GGUF and KLD logs - https://huggingface.co/AesSedai/GLM-5.3-Flash-GGUF, https://huggingface.co/AesSedai/GLM-5.3-Flash-GGUF/raw/main/kld_data/wiki-test-raw/aes_sedai/GLM-5.3-Flash-Q4_K_M.md
33. aj9o9 GGUF - https://huggingface.co/aj9o9/GLM-5.3-Flash-GGUF
34. pfeifferj GSQ-RCO GGUF - https://huggingface.co/pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF
35. peasantsmith Maya GGUF - https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF
36. LightTransport Strata Q2Q3 weights - https://huggingface.co/lte-ai/GLM-5.3-Flash-Strata-Q2Q3-Experts
37. LightTransport Strata fork release notes - https://github.com/lighttransport/Strata/blob/glm53f/docs/GLM53F_RELEASE.md
38. Project Maya - https://github.com/mw00/project-maya
39. Strata repository and GLM issue search - https://github.com/Niko1221/Strata, https://github.com/Niko1221/Strata/issues?q=GLM
40. FreeToken supported models - https://raw.githubusercontent.com/FlashML-org/FreeToken/main/docs/models.md
41. KTransformers GLM-5.3-Flash tutorial - https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/kt-kernel/GLM-5.3-Flash-Tutorial.md
42. llama.cpp PR #27773 - https://github.com/ggml-org/llama.cpp/pull/27773
43. llama.cpp PR #27754 - https://github.com/ggml-org/llama.cpp/pull/27754
44. llama.cpp PR #27917 - https://github.com/ggml-org/llama.cpp/pull/27917
45. vLLM PR #53906 - https://github.com/vllm-project/vllm/pull/53906
46. OpenMOSE REAP-250B - https://huggingface.co/OpenMOSE/GLM-5.3-Flash-REAP-250B-A18B
47. patrickbdevaney REAP50 FP8 v2 and GGUF - https://huggingface.co/patrickbdevaney/GLM-5.3-Flash-REAP50-FP8-v2, https://huggingface.co/patrickbdevaney/GLM-5.3-Flash-REAP50-GGUF
48. autotrust E224 - https://huggingface.co/autotrust/GLM5.3-Flash-E224-DGX-Spark
49. lapadatbogdan REAP144 Coder - https://huggingface.co/lapadatbogdan/GLM-5.3-Flash-REAP144-Coder-GGUF
50. inference-optimization MEP50 - https://huggingface.co/inference-optimization/GLM-5.3-Flash-MEP50
51. jarrelscy NestQuant - https://huggingface.co/jarrelscy/GLM-5.3-Flash-NestQuant-1.5-4bit
52. ELVEZ KDA Q8_0 - https://huggingface.co/elvezjp/GLM-5.3-Flash-ELVEZ-KDA-Q8_0-gguf
53. YTan2000 TQ3_4S - https://huggingface.co/YTan2000/GLM-5.3-Flash-TQ3_4S
54. AMD EXTENSOR - https://huggingface.co/amd/GLM-5.3-Flash-EXTENSOR
55. coolbho3k NVFP4 Optimized - https://huggingface.co/coolbho3k/GLM-5.3-Flash-NVFP4-Optimized
56. Justvugg colibrì - https://huggingface.co/Justvugg/GLM-5.3-Flash-colibri-int4-g64
57. graphistry W4AFP8 - https://huggingface.co/graphistry/GLM-5.3-Flash-W4AFP8
58. Model-SafeTensors INT4 (no card) - https://huggingface.co/Model-SafeTensors/GLM-5.3-Flash-INT4
59. wrldsuksgo2mars EXL3 K3 - https://huggingface.co/wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3-v1
60. onicubag IQ6_K - https://huggingface.co/onicubag/GLM-5.3-Flash-IQ6_K-GGUF

<!-- complete -->
