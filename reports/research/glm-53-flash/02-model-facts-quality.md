# GLM-5.3-Flash - model facts and published quality

Research step 02 of the GLM-5.3-Flash workflow, dated 2026-10-16. It records what the official checkpoint `zai-org/GLM-5.3-Flash` contains, how many bytes a decoded token reads, how the model is prompted, and how good it is by the vendor's and by independent measurements, with every result placed next to DeepSeek V4.1 Flash where a source shows both. Every web source was read on 2026-10-16. Every local fact names the command that produced it.

Labels used on numbers:

- **[M-here]** - measured by this research on 2026-10-16 from Hugging Face API metadata or from the safetensors headers of all 62 shards, read by HTTP range request (no tensor data downloaded)
- **[M-x]** - measured by publisher x, on the hardware named in the row
- **[C]** - claimed by the model vendor; for benchmark tables this means the vendor ran its own harness, described only in footnotes
- **[E]** - estimated by this research, with the arithmetic shown

## Summary

- GLM-5.3-Flash is a 45-layer mixture-of-experts model with 321,323,031,390 parameters [M-here]: 34 Kimi Delta Attention (KDA) linear-attention layers, 11 DeepSeek Sparse Attention (DSA) layers built on multi-head latent attention without rotary position encoding, 288 routed experts plus 1 shared expert in 42 MoE layers (8 routed experts per token), 3 dense FFN layers, Manifold-Constrained Hyper-Connections (mHC, 4 streams), one MTP draft layer and a 24-layer vision encoder [W1][M-here]
- The official checkpoint stores routed experts, shared experts, dense FFN and four DSA projections in FP8 E4M3 with 128×128 F32 block scales; all KDA projections (4.68B parameters), the indexer, router, mHC, embedding, output head and vision tower stay BF16 [M-here]. The weights have not changed since 2026-08-26; only the chat template (2026-09-04, 2026-10-15) and evaluation metadata changed later [M-here]
- One decoded token reads 22.42 GB of weights in the official layout: 8.46 GB of routed experts and 13.96 GB of everything else, of which 9.37 GB is BF16 KDA attention [E]. With 4.5-bit experts and the rest as stored it is 18.71 GB; with 3.0-bit experts 17.13 GB; with every weight at 4.5 bits 9.42 GB [E]. DeepSeek V4.1 Flash reads 13.04 GB at official precision (4.51 routed + 8.52 dense) by the same method [E, DeepSeek research step 03]
- The text weights take 297.75 GiB in the official layout, 173.65 GiB with 4.5-bit experts and 120.49 GiB with 3.0-bit experts, before the MTP layer (+2.8 to +7.0 GiB) and the vision tower (+1.05 GiB) [E]
- KV cache is small: 11 DSA layers × 512 latent values per token, about 6.0-7.1 GiB at 1,048,576 tokens in FP8 and 11.0-11.7 GiB in BF16, plus a fixed KDA state of 136 MiB (F32) per sequence [E]
- Thinking cannot be disabled; `reasoning_effort` takes `low`, `high` or `max` (default `max`), and `clear_thinking` defaults to `false`, which keeps every earlier reasoning block in the prompt [W1][W4]. Recommended sampling: temperature 1.0, top_p 0.95 [W1 `generation_config.json`][W4]
- Head to head with DeepSeek V4.1 Flash on independent harnesses the result is split: Artificial Analysis Intelligence Index v4.3.2 gives GLM-5.3-Flash 42 against 39 [M-Artificial Analysis]; the Vals Index gives 44.58% against 51.32% [M-Vals AI]; NVIDIA's six-benchmark evaluations put GLM ahead on GPQA Diamond, SciCode, MMMU-Pro and Terminal-Bench 2.1 by 0.98-2.83 points and behind on AA-LCR (−7.56) and IFBench (−15.37), on different hardware [M-NVIDIA]. Every vendor-reported benchmark the two cards share favours DeepSeek V4.1 Flash, by 0.9-10.8 points, with different harnesses [C]
- GLM-5.3-Flash uses fewer output tokens per Artificial Analysis task (69k against 89k) but its hosted API decoded at 69 against 176 tokens/s [M-Artificial Analysis]

## Method

Raw data sits in `logs/glm-53-flash-facts/` and scripts in `logs/glm-53-flash-scripts/`, both under `/home/lab/workspace/learning/projects/gpu-benchmark/`.

| Step | Command | Output |
|---|---|---|
| L1 Repository metadata | `curl -s "https://huggingface.co/api/models/zai-org/GLM-5.3-Flash?blobs=true"` | `model.json` |
| L2 Config, card, template, generation and processor configs, evaluation metadata | `curl -sL https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/<file>` for `config.json`, `README.md`, `chat_template.jinja`, `generation_config.json`, `tokenizer_config.json`, `processor_config.json`, `.eval_results/*.yaml` | same names |
| L3 Safetensors headers | `python3 -I logs/glm-53-flash-scripts/st_headers_glm.py logs/glm-53-flash-facts/model.json logs/glm-53-flash-facts` (8-byte length and JSON header of every shard at commit `46a050bec1`) | `tensors.json` (76,108 tensors), `patterns.txt` |
| L4 Component sums | `python3 -I logs/glm-53-flash-scripts/components_glm.py logs/glm-53-flash-facts/tensors.json` | `components.txt` |
| L5 Per-token bytes | `python3 -I logs/glm-53-flash-scripts/per_token_bytes_glm.py logs/glm-53-flash-facts/tensors.json logs/glm-53-flash-facts/config.json` | `per-token-bytes.txt` |
| L6 Footprint | `python3 -I logs/glm-53-flash-scripts/footprint_glm.py logs/glm-53-flash-facts/tensors.json` | `footprint.txt` |
| L7 KV and state sizes | `python3 -I logs/glm-53-flash-scripts/kv_glm.py logs/glm-53-flash-facts/config.json` | `kv.txt` |
| L8 History | `curl -s "https://huggingface.co/api/models/zai-org/GLM-5.3-Flash/commits/main"`, the paged `.../tree/main?expand=true&recursive=true`, the same for `GLM-5.3-Flash-BF16`, and `curl -s "https://huggingface.co/api/models?author=zai-org&sort=createdAt&direction=-1&limit=60"` | `commits.json`, `tree.json`, `tree2.json`, `commits_bf16.json`, `zai-org-models.json` |
| L9 Blog text and tables | `curl -sL https://z.ai/blog/assets/glm-5.3-flash-nnmBGEIY.js` (the blog page is a 604-byte shell that loads this bundle; tables are data arrays in it) | `zai-blog.js`, `zai-blog-text.txt`, `blogimg/` |
| L10 Independent pages | `curl -sL` of the Artificial Analysis comparison page and both Vals AI model pages, then `grep` for the quoted values | `aa_compare.html`, `vals_glm.html`, `vals_ds.html` |

Limits of the method:

- Active parameters and per-token bytes count weights only; KV, indexer and KDA-state reads are left out (see the KV section for their size)
- The per-token figures assume batch size 1 and no speculative decoding; each MTP draft step adds its own reads (see below)
- The GitHub API was rate-limited; transformers code was read from `raw.githubusercontent.com`, and vLLM model code was not found at the guessed paths, so vLLM facts come from its recipe page

## Corrections to the starting points

| Starting point | Finding on 2026-10-16 | Source |
|---|---|---|
| Created 2026-08-25, MIT, not gated | Confirmed; head commit `46a050bec1` of 2026-10-15 | [M-here] L1 |
| 321,323,031,390 parameters (F8_E4M3 314.4B, BF16 6.9B, F32 0.3M) | Confirmed. The count excludes the 37,338 F32 block-scale tensors (19,189,248 values, 76.76 MB). Stored bytes: FP8 314.40 GB, BF16 13.85 GB, F32 77.9 MB | [M-here] L3 |
| 74 files, 328,366,173,639 bytes | Confirmed; 62 weight shards hold 328,337,455,672 bytes, of which 328,326,771,576 bytes (305.78 GiB) are tensor payload | [M-here] L1, L3 |
| About 18B active parameters | Claimed by Z.ai [W1]. From the config: 16.74B per decoded token without the embedding table, 17.38B with it, 17.94B with it and the vision encoder, 17.76B with it and the MTP layer's active part. No combination gives exactly 18B; Z.ai does not state its counting rule | [E] L5 |
| 45 layers | Confirmed, plus one MTP layer stored as `layers.45` | [M-here] L3 |
| 8 of 288 routed experts per token | Confirmed, plus 1 shared expert; MoE in layers 3-44 (42 layers) and in the MTP layer | `config.json` [W1] |
| Architecture `glm5_next`, hybrid sparse and linear attention | Confirmed: 34 KDA linear-attention layers and 11 DSA layers, every fourth layer (3, 7, …, 43) | `config.json` [W1] |
| A vision path | Confirmed: 24-layer ViT, 563,627,008 BF16 parameters; images 16-8,000 tokens, video up to 240,000 tokens at 2 fps | `config.json`, `processor_config.json` [W1] |
| Context 256k or 1,048,576 tokens | 1,048,576 in `config.json` and `tokenizer_config.json`; "1M tokens" context and 128K maximum output on the Z.ai API page. No primary source read states 256k; the OneNexus MXFP4 card capped its own benchmark runs at 262,144 tokens | [W1][W4][W18] |

## Architecture

From `config.json` (`text_config`, `vision_config`, `quantization_config`) [W1] and the tensor shapes [M-here] L3. The transformers implementation names the linear attention "Kimi-style KDA (Kimi Linear Attention)" and the sparse attention "DeepSeek-V3.2 DSA" [W6].

| Item | Value | Config key or tensor |
|---|---|---|
| Layers | 45 decoder layers + 1 MTP layer | `num_hidden_layers` 45, `num_nextn_predict_layers` 1 |
| Hidden size | 4,096 | `hidden_size` |
| Vocabulary | 154,880; embedding and output head not tied | `vocab_size`, `tie_word_embeddings` false |
| Dense FFN layers | 0, 1, 2 (SwiGLU, intermediate 12,288) | `first_k_dense_replace` 3, `intermediate_size` |
| MoE layers | 3-44 (42 layers) and the MTP layer | `mlp_layer_types` |
| Routed experts per MoE layer | 288, intermediate 2,048, 25,165,824 parameters each | `n_routed_experts`, `moe_intermediate_size` |
| Shared experts per MoE layer | 1, intermediate 2,048 | `n_shared_experts` |
| Experts per token | 8 routed + 1 shared | `num_experts_per_tok` |
| Router | sigmoid scoring, `noaux_tc` bias correction, one group, normalised top-k, scaling 2.5, F32 router dtype | `scoring_func`, `topk_method`, `n_group`, `routed_scaling_factor`, `moe_router_dtype` |
| Linear-attention (KDA) layers | 34 layers: all layers except 3, 7, 11, …, 43; 64 heads × 128 head dimension, short convolution kernel 4, forget-gate lower bound −5.0, low-rank (128) forget and output gates | `linear_attn_config` |
| Sparse-attention (DSA) layers | 11 layers: 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43 | `layer_types`, `full_attn_layers` |
| DSA attention | MLA with `q_lora_rank` 1,536, `kv_lora_rank` 512, 64 heads, qk head dim 256, v head dim 256, `qk_rope_head_dim` 0 (no rotary part; `mla_use_nope` true) | `text_config` |
| DSA indexer | own indexer in every DSA layer (`indexer_types` all `full`, no cross-layer sharing), 32 heads × 128, top-2,048 tokens chosen as 512 pools of 4 tokens ("IndexPool": 4 indexer keys pooled into 1), the tail pool always selected | `index_*` keys; [W2][W6] |
| Hyper-connections | mHC with 4 streams, 20 Sinkhorn iterations | `mhc`, `hc_mult`, `hc_sinkhorn_iters` |
| MTP layer | 1 layer: DSA attention with indexer, 288-expert MoE, `eh_proj` 8,192 → 4,096, reuses the main output head; 7,432,592,416 parameters, 7.49 GB stored | tensors `layers.45.*` [M-here] |
| Vision encoder | 24 blocks, width 1,024, 16 heads, patch 14, temporal patch 2, spatial merge 2, merger to 4,096; 563,627,008 parameters | `vision_config` |
| Context | 1,048,576 tokens | `max_position_embeddings` |
| Total parameters | 321,323,031,390 | [M-here] |

Active parameters per decoded token [E], from L5:

| Part | Parameters | Arithmetic |
|---|---:|---|
| Routed experts | 8,455,716,864 | 8 × 42 × 3 × 4,096 × 2,048 |
| Everything else read per token (KDA 4,682,897,792; DSA 1,291,868,160; output head 634,388,480; shared experts 1,056,964,608; dense FFN 452,984,832; indexer 82,190,592; router 49,557,312; mHC 35,391,870; norms 372,736) | 8,286,616,382 | sum of header tensor sizes, layers 0-44 |
| Sum | 16,742,333,246 | |
| Sum + embedding table | 17,376,721,726 | + 154,880 × 4,096 |

## Attention, KV cache and recurrent state

The DSA layers cache the 512-value compressed latent per token (no rotary key part, because `qk_rope_head_dim` is 0) and an indexer key of 128 values per token, which IndexPool turns into one key per 4 tokens [W2][W6]. The KDA layers keep a fixed-size state per sequence instead of a per-token cache. Engine layouts differ; the rows below are [E] from `config.json` (L7), not measured cache sizes.

| Cache layout | Bytes per token | At 262,144 tokens | At 1,048,576 tokens |
|---|---:|---:|---:|
| BF16 latent only, 11 layers × 512 × 2 B | 11,264 | 2.75 GiB | 11.00 GiB |
| BF16 latent + BF16 pooled indexer key (32 values per token) | 11,968 | 2.92 GiB | 11.69 GiB |
| FP8 latent + 16 B scales, FP8 unpooled indexer key + 4 B scale | 7,260 | 1.77 GiB | 7.09 GiB |
| FP8 latent + 16 B scales, FP8 pooled indexer key | 6,171 | 1.51 GiB | 6.03 GiB |

- The MTP layer adds a twelfth DSA cache when speculative decoding runs (+9%) [E]
- KDA recurrent state per sequence: 34 × 64 × 128 × 128 = 35,651,584 values, 136 MiB in F32 (the transformers code stores it as `torch.float32`) or 68 MiB in BF16; convolution state 4.8 MiB [E][W6]
- mHC carries 4 hidden streams; a layer split that hands all streams over moves 4 × 4,096 × 2 B = 32,768 B per token in BF16, not one 8,192-byte vector [E]
- Z.ai claims 4.4× less KV cache and 3.0× less attention compute than GLM-5.3, and a KV cache "slightly larger" than DeepSeek-V4-Flash and Kimi-K3 [C][W2]; the chart that carries the claim has no unit on its axis
- SGLang measured on GB300 that an FP8 KV cache with TRT-LLM DSA holds about 1.8× the tokens of BF16 at equal pool bytes, with 2.9-5.7% higher throughput and GSM8K within noise [M-SGLang cookbook, GB300][W8]. The ratio of the estimates above (11,968 / 6,171 = 1.94) agrees within 8%
- vLLM states that Hopper cannot use an FP8 KV cache for this model and that NoPE sparse MLA needs FlashInfer 0.6.17 or newer (0.6.18 in another section of the same page) [W7]

## Official checkpoint precision layout

Source: [M-here] L3, L4. Repository total 328,366,173,639 bytes; tensor payload 305.78 GiB. `quantization_config`: `quant_method` fp8, `fmt` e4m3, `weight_block_size` [128, 128], `activation_scheme` dynamic, 1,509 entries in `modules_to_not_convert` [W1].

| Component | Format | Bytes | GiB |
|---|---|---:|---:|
| Routed experts, 42 layers × 288 | FP8 E4M3 + F32 scale per 128×128 block | 304,480,124,928 | 283.57 |
| KDA linear attention, 34 layers (`q/k/v/o_proj`, gates, convolutions) | BF16; `A_log`, `dt_bias` F32 | 9,366,356,992 | 8.72 |
| MTP layer routed experts, 288 | FP8 + F32 block scales | 7,249,526,784 | 6.75 |
| DSA attention, 11 layers | `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `o_proj` FP8 + block scales; `kv_b_proj` and norms BF16 | 1,476,710,400 | 1.38 |
| Output head | BF16 | 1,268,776,960 | 1.18 |
| Embedding | BF16 | 1,268,776,960 | 1.18 |
| Vision encoder and merger | BF16 | 1,127,254,016 | 1.05 |
| Shared experts, 42 layers | FP8 + block scales | 1,057,222,656 | 0.98 |
| Dense FFN, layers 0-2 | FP8 + block scales | 453,095,424 | 0.42 |
| MTP layer non-expert part (DSA, indexer, shared expert, `eh_proj`, router, norms) | FP8 attention projections and shared expert, rest BF16 | 243,872,384 | 0.23 |
| DSA indexer, 11 layers | BF16 | 164,381,184 | 0.15 |
| Routers, 42 layers | BF16 weight + F32 correction bias | 99,138,816 | 0.09 |
| mHC mixing, 45 layers | BF16 `hc_*_fn` + F32 base and scale | 70,788,600 | 0.07 |
| Norms | BF16 | 745,472 | 0.00 |

`zai-org/GLM-5.3-Flash-BF16` holds the same 321,323,031,390 parameters in BF16 (642,676,400,791 bytes, 130 files); its `config.json` equals the FP8 one except for the missing `quantization_config` [M-here] L8, `diff` of the two configs.

## Bytes read per decoded token

Arithmetic [E] (L5): routed bytes = 8 experts × 42 layers × 25,165,824 parameters × bits / 8; "rest at same width" = 8,286,616,382 parameters × bits / 8; "rest as stored" = 13,957,216,504 bytes from the headers (FP8, BF16, F32 and scales). Batch size 1, no MTP, embedding row (8,192 B) left out.

| Layout | Routed experts | Rest of the model | Total per token |
|---|---:|---:|---:|
| Official: FP8 experts (8.002 bits incl. scales), rest as stored | 8.458 GB | 13.957 GB | 22.415 GB |
| 4.5-bit experts (NVFP4, Q4_K), rest as stored | 4.756 GB | 13.957 GB | 18.713 GB |
| 4.25-bit experts (MXFP4), rest as stored | 4.492 GB | 13.957 GB | 18.449 GB |
| 3.4375-bit experts (Q3_K), rest as stored | 3.633 GB | 13.957 GB | 17.590 GB |
| 3.0-bit experts (EXL3 3.0 bpw), rest as stored | 3.171 GB | 13.957 GB | 17.128 GB |
| 4.5-bit experts, rest at 8.5 bits (Q8_0) | 4.756 GB | 8.805 GB | 13.561 GB |
| 3.0-bit experts, rest at 8.5 bits (Q8_0) | 3.171 GB | 8.805 GB | 11.976 GB |
| Every weight at 4.5 bits | 4.756 GB | 4.661 GB | 9.418 GB |
| Every weight at 3.0 bits | 3.171 GB | 3.107 GB | 6.278 GB |

The "rest as stored" figure splits into KDA 9.366 GB, DSA 1.477 GB, output head 1.269 GB, shared experts 1.057 GB, dense FFN 0.453 GB, indexer 0.164 GB, router 0.099 GB, mHC 0.071 GB [M-here] L4. The BF16 KDA projections are 67% of it. Whether a 4-bit checkpoint also shrinks them is the quantiser's choice: NVIDIA's NVFP4 card says only the linear operators of the MoE, shared experts and dense MLP are quantised [W12].

Comparison with DeepSeek V4.1 Flash (same method, DeepSeek research step 03): 4.512 GB routed + 8.523 GB dense = 13.04 GB at official precision. Routed parameters per token are nearly equal (8.46B for GLM, 8.49B for DeepSeek); GLM reads more per token because its experts ship in FP8 instead of MXFP4 and its 4.68B linear-attention parameters ship in BF16.

Each MTP draft step reads 8 MTP experts (0.201 GB FP8), the MTP layer's other tensors (0.244 GB) and the shared output head (1.269 GB): 1.714 GB per drafted token at stored precision [E] L6.

### Weight footprint

[E] from L6: experts at the given width, all non-expert text weights as stored (15.226 GB = 14.18 GiB including embedding and output head).

| Expert width | Text model | + MTP layer (experts at the same width) | + vision tower |
|---|---:|---:|---:|
| 8.002 bits (official FP8) | 297.75 GiB | 304.73 GiB | 305.78 GiB |
| 4.5 bits | 173.65 GiB | 177.67 GiB | 178.72 GiB |
| 4.25 bits | 164.79 GiB | 168.60 GiB | 169.65 GiB |
| 3.4375 bits | 136.00 GiB | 139.12 GiB | 140.17 GiB |
| 3.0 bits | 120.49 GiB | 123.25 GiB | 124.30 GiB |

For orientation only: the DeepSeek research step 03 estimated 139.6 GiB free VRAM on the PRO 6000 + PRO 5000 pair while the other project holds 26 GiB, and 165.3 GiB without it [E]. The fit analysis for GLM-5.3-Flash belongs to a later step.

## Prompt format, sampling and reasoning modes

| Item | Value | Source |
|---|---|---|
| Recommended sampling | temperature 1.0, top_p 0.95 | `generation_config.json` [W1]; Z.ai API page [W4] |
| Stop tokens | 154820 `<\|endoftext\|>`, 154827 `<\|user\|>`, 154829 `<\|observation\|>`; pad 154820 | `generation_config.json` [W1]; token names from `tokenizer.json` `added_tokens` [M-here] |
| Reasoning effort | `reasoning_effort` = `low`, `high` or `max`; any other value or no value gives `max`; the template writes `<\|system\|>Reasoning Effort: Max` (or Low, High) at the start of every prompt | `chat_template.jinja` [W1]; card [W1] |
| Thinking on or off | Always on: the generation prompt ends with `<\|assistant\|><think>`; the Z.ai API accepts only `thinking.type: enabled` and states "thinking cannot be disabled" | `chat_template.jinja` [W1]; [W4] |
| History of reasoning | `clear_thinking` defaults to `false`: reasoning of every earlier assistant turn stays in the prompt. Z.ai recommends `clear_thinking=true` for chat and the default for agents and benchmarks | card [W1]; [W4] |
| Roles | `[gMASK]<sop>`, then `<\|system\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|observation\|>` (tool results) | `chat_template.jinja` [W1] |
| Tool calls | Tool schemas as JSON inside `<tools></tools>` in a system block; calls as `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`; results as `<tool_response>…</tool_response>` after `<\|observation\|>`, reordered to match the call order when the ids allow it; tools marked `defer_loading` are left out of the list and `tool_reference` results are expanded into schemas | `chat_template.jinja` [W1] |
| Parsers | vLLM: `--tool-call-parser glm47 --reasoning-parser glm47`; NVIDIA's SGLang command: `--reasoning-parser glm45 --tool-call-parser glm47` | [W7][W12] |
| MTP speculative decoding | vLLM: `{"method":"mtp","num_speculative_tokens":5}`; SGLang: `--speculative-algorithm EAGLE` with 5 steps, top-k 1, 6 draft tokens | [W7][W8] |

## Published quality

### Vendor benchmark table

Z.ai blog of 2026-08-26 [W2] (the model card shows the first six rows as a chart [W3]). [C]: Z.ai's own runs; harness footnotes: Terminal-Bench 2.1 in Claude Code 2.1.207 at temperature 1.0, 6 h timeout; DeepSWE with mini-swe-agent at temperature 0.95, 400K context; Agents' Last Exam with the Claude Code harness, effort max, 1M context; Toolathlon through the official service, pass@1 over 3 runs; GDPval-AA run by Artificial Analysis; vision rows at temperature 1.0, top_p 0.95, 164K-512K context. A dash means no value given.

| Benchmark | GLM-5.3-Flash | GLM-5.2 | DeepSeek-V4-Vision-Exp | Opus 4.8 | GPT-5.6 Terra | Gemini 3.7 Flash |
|---|---:|---:|---:|---:|---:|---:|
| Terminal Bench 2.1 | 84.3 | 81.0 | 83.9 | 85.0 | 87.4 | 85.8 |
| DeepSWE (v1.1) | 63.4 | 46.2 | 59.3 | 58.0 | 69.6 | 65.3 |
| NL2Repo | 56.3 | 48.9 | 57.7 | 69.7 | - | - |
| Toolathlon Verified | 78.4 | 59.9 | 75.9 | 76.2 | 74.9 | - |
| AutomationBench (v1.0.6) | 48.8 | 26.2 | 38.8 | 41.0 | 37.2 | 52.3 |
| Agents' Last Exam | 26.3 | 20.4 | 27.3 | 27.0 | 28.0 | - |
| HLE w/ Tools | 55.3 | 54.7 | 55.1 | 57.9 | - | - |
| GDPval-AA v2 (Elo) | 1773 | 1504 | 1675 | 1582 | 1571 | 1527 |
| OfficeQA Pro | 62.4 | - | 57.9 | 48.9 | - | - |
| CharXiv Reasoning (w/ tools) | 89.4 | - | 80.4 | 89.9 | 88.0 | 88.7 |
| Chartography (w/ tools) | 78.0 | - | 64.3 | 75.0 | 68.0 | 65.0 |
| BabyVision | 53.4 | - | 35.1 | 46.8 | 61.6 | 70.9 |
| MVBench | 77.8 | - | 69.4 | 67.1 | 75.0 | 82.2 |
| MMVU | 80.5 | - | 72.7 | 67.4 | 75.8 | 82.3 |
| OSWorld 2.0 | 59.1 | - | 54.9 | 54.8 | 50.2 | 47.9 |
| Vision2Web | 77.8 | - | 67.6 | 76.1 | 67.5 | 76.5 |

Base model, as published by Z.ai [C][W2]; the DeepSeek column was "evaluated using our internal evaluation framework". GLM-5.3-Flash-Base is not published on Hugging Face [M-here] L8.

| Benchmark | GLM-4.5-Base (355B-A32B) | GLM-5-Base (744B-A40B) | DeepSeek-V4-Flash-Base (284B-A13B) | GLM-5.3-Flash-Base (320B-A18B) |
|---|---:|---:|---:|---:|
| MMLU | 86.1 | 88.3 | 88.5 | 88.1 |
| BBH | 86.2 | 87.4 | 84.9 | 86.6 |
| HellaSwag | 87.1 | 88.1 | 85.3 | 87.1 |
| LiveCodeBench-Base | 28.1 | 34.4 | 29.9 | 37.6 |
| SimpleQA | 30.0 | 36.0 | 31.2 | 33.5 |

Other Z.ai claims [C][W2]: Artificial Analysis Intelligence Index v4.1.1 score 57 at \$0.045 per task (discounted price), on a chart dated 2026-08-26 that places GLM-5.3 (max) at 60, GLM-5.2 (max) at 53 and DeepSeek V4 Flash 0731 (max) at 52; Z.ai Code Bench v1.0 at max effort 29.0 against 29.5 for Claude Opus 4.8; pre-release testing under the name "ox-alpha" on OpenCode and OpenRouter. The Hugging Face `.eval_results` files repeat Terminal-Bench 2.1 84.3, DeepSWE 63.4, HLE with tools 55.3 and Agents' Last Exam 26.3 [W1].

### Side by side with DeepSeek V4.1 Flash

No source from Z.ai includes DeepSeek V4.1 Flash, because it was released on 2026-09-10, after GLM-5.3-Flash. DeepSeek's card compares V4.1 Flash with GLM-5.3, not with GLM-5.3-Flash [W14]. Four sources show both models.

**1. Artificial Analysis, Intelligence Index v4.3.2** [M-Artificial Analysis][W9]. Same harness for both; DeepSeek at "Max" reasoning.

| Evaluation | DeepSeek V4.1 Flash (Max) | GLM-5.3-Flash | Difference (GLM − DeepSeek) |
|---|---:|---:|---:|
| Intelligence Index v4.3.2 | 39 | 42 | +3 |
| AA-Briefcase v1.1 (Elo) | 1420 | 1453 | +33 |
| GDPval-AA v2.1 (Elo) | 1600 | 1644 | +44 |
| AutomationBench-AA | 69% | 60% | −9 |
| Terminal-Bench 4.0 | 27% | 33% | +6 |
| SciCode | 52% | 52% | 0 |
| Humanity's Last Exam | 39% | 40% | +1 |
| GDP.pdf | 13% | 15% | +2 |
| CritPt | 14% | 15% | +1 |
| AA-Omniscience | −5 | 7 | +12 |
| AA-LCR v1.1 (long context) | 84% | 80% | −4 |
| Output tokens per task | 89k | 69k | |
| Output speed (hosted API) | 176 tokens/s | 69 tokens/s | |
| Time per task | 353.42 s | 708.12 s | |
| Price per 1M tokens, input / output | \$0.30 / \$1.20 | \$0.15 / \$0.50 | |

The index version differs from the v4.1.1 chart in the Z.ai blog (57 points), so the two scores cannot be compared with each other.

**2. Vals AI** [M-Vals AI][W10][W11]. GLM-5.3-Flash through Fireworks AI, temperature 1, top_p 0.95, 128,000 output tokens, effort max; DeepSeek V4.1 Flash through the DeepSeek API, temperature 1, top_p 1, 384,000 output tokens, effort max. Pages do not give a test date. Benchmarks listed on both model pages:

| Benchmark | GLM-5.3-Flash | DeepSeek V4.1 Flash |
|---|---:|---:|
| Vals Index | 44.58 ± 1.41 (41/49) | 51.32 ± 1.13 (26/49) |
| Terminal-Bench 4.0 | 37.37 ± 2.67 | 19.70 ± 1.75 |
| Terminal-Bench Science | 2.86 ± 2.01 | 0.00 |
| SkillsBench | 40.16 ± 4.43 | 69.80 ± 3.88 |
| Code Migration | 20.52 ± 4.21 | 45.62 ± 4.29 |
| Vibe Code Bench v1.1 | 30.76 ± 5.28 | 84.74 ± 2.89 |
| Vibe Code Bench 1-100 | 16.03 ± 3.28 | 16.38 ± 3.19 |
| ProgramBench | 0.00 ± 0.00 | 0.50 ± 0.50 |
| IOI | 52.50 ± 2.62 | 40.28 ± 2.56 |
| ProofBench v1.1 | 21.00 ± 4.09 | 54.00 ± 5.01 |
| CyberBench v1.1 | 67.86 ± 5.57 | 73.69 ± 5.48 |
| SRE Bench | 0.76 ± 0.54 | 0.76 ± 0.54 |
| Finance Agent (v2) | 57.85 ± 2.06 | 53.48 ± 0.39 |
| Tax Agent Bench | 31.55 ± 3.35 | 26.63 ± 3.14 |
| EMB | 55.93 ± 3.56 | 57.21 ± 3.23 |
| Legal Research Bench | 45.19 ± 3.46 | 41.35 ± 3.42 |
| LegalBench | 83.93 ± 0.43 | 83.28 ± 0.46 |
| Harvey's Legal Agent Benchmark | 6.67 ± 1.65 | 6.67 ± 1.83 |
| MedScribe | 88.94 ± 1.91 | 85.50 ± 1.92 |

GLM-5.3-Flash only, on Vals [M-Vals AI][W10]: GPQA Diamond 86.36 ± 2.13, LiveCodeBench 80.51 ± 1.05, MMLU Pro 86.06 ± 0.34, MMMU Pro 86.01 ± 0.83, SWE-bench 92.00 ± 1.21. The DeepSeek V4.1 Flash page's update notes quote a different Vals Index (57.86%) and a "high" effort run that its main table does not show; the table above uses the main table.

**3. NVIDIA's NVFP4 model cards** [M-NVIDIA]. The same six benchmarks, run by the same publisher on the unquantised baseline of each model, but on different hardware and engines: GLM-5.3-Flash-BF16 on GB200 (vLLM and SGLang named), temperature 1.0, top_p 0.95, 327,680 output tokens [W12]; DeepSeek V4.1 Flash official checkpoint on GB300 with vLLM, `reasoning_effort=100` [W13].

| Benchmark | GLM-5.3-Flash (BF16) | DeepSeek V4.1 Flash (official) | Difference (GLM − DeepSeek) |
|---|---:|---:|---:|
| GPQA Diamond | 92.17 | 91.035 | +1.14 |
| SciCode | 56.21 | 54.401 | +1.81 |
| MMMU Pro | 76.88 | 74.046 | +2.83 |
| AA-LCR | 71.00 | 78.563 | −7.56 |
| IFBench | 61.30 | 76.667 | −15.37 |
| Terminal-Bench 2.1 | 82.58 | 81.60 | +0.98 |

The IFBench and AA-LCR gaps are the largest in the table; the AA-LCR direction agrees with AA-LCR v1.1 on Artificial Analysis (80% against 84%).

**4. Vendor-reported rows that both cards share** [C][W2][W14]. Different harnesses and runs; not a controlled comparison.

| Benchmark | GLM-5.3-Flash (Z.ai) | DeepSeek V4.1 Flash (DeepSeek) | Harness difference |
|---|---:|---:|---|
| Terminal-Bench 2.1 | 84.3 | 90.6 (88.0 in Claude Code) | Z.ai: Claude Code 2.1.207. DeepSeek: DeepSeek Harness Minimal; its scaffold table gives 88.0 with Claude Code, N=3 |
| DeepSWE v1.1 | 63.4 | 74.2 | Both mini-swe-agent; Z.ai 400K context, temperature 0.95; DeepSeek 1M context, temperature 1.0, N=8 |
| NL2Repo | 56.3 | 64.0 | Z.ai 1M context, 64k output; DeepSeek DeepSeek Harness Minimal |
| AutomationBench | 48.8 | 54.8 | Z.ai v1.0.6 with the PR #13 fix; DeepSeek "official scaffold" |
| Agents' Last Exam | 26.3 | 31.8 | Z.ai Claude Code harness (ALE-CLI); DeepSeek "official scaffold" |
| HLE with tools | 55.3 | 63.9 | Z.ai 300K context with context management, GPT-5.6-luna judge; DeepSeek harness not specified |
| Chartography with tools | 78.0 | 78.9 | DeepSeek: Claude Code harness, 512k context |

In DeepSeek's comparison table the GLM-5.3 column lists AutomationBench 48.8, which is GLM-5.3-Flash's value; GLM-5.3's own card gives 48.2 [W14][W15]. The BabyVision rows are not comparable: Z.ai reports 53.4 without tools, DeepSeek 89.6 with tools.

Base-model rows from two vendors (no shared harness): BBH 86.6 (GLM-5.3-Flash-Base, Z.ai) against 86.1 (DeepSeek V4.1 Flash Base, 3-shot, DeepSeek); HellaSwag 87.1 against 87.2 [C][W2][W14].

### Other independent measurements

| Measured by | Checkpoint and hardware | Result | Source |
|---|---|---|---|
| NVIDIA | NVFP4 (modelopt 0.47.0) against BF16, GB200 | GPQA 92.11 / SciCode 57.69 / MMMU Pro 76.30 / AA-LCR 71.06 / IFBench 60.54 / TB 2.1 83.15; every difference from BF16 within −0.76 to +1.48 points | [W12] |
| Red Hat | `RedHatAI/GLM-5.3-Flash-NVFP4`, vLLM, 3 seeds (8 for AIME) | GSM8K Platinum 97.74%, MATH-500 94.87%, AIME 2025 86.67%, GPQA Diamond 90.57%; no baseline on the card | [W16] |
| RadixArk | `RadixArk/GLM-5.3-Flash-NVFP4`, SGLang on 4× GB300 | GSM8K 97.14% (4 seeds), AIME 2026 92.45% (1,920 generations), Terminal-Bench 2.1 83.1% (74/89, two KVM tasks not run); no baseline on the card | [W17] |
| OneNexus | `OneNexus/GLM-5.3-Flash-MXFP4` against AMD's checkpoint, 4× MI355X | GSM8K 98.0 vs 98.2, MMLU 85.6 vs 84.6, GPQA Diamond 70.2 vs 66.7 on 500/500/198-question samples; 55 of 198 GPQA answers truncated; differences not significant (p 0.265 for GPQA) | [W18] |
| cfontes | NVFP4 on 4× DGX Spark (GB10), vLLM | Native MTP with 4 draft tokens: 27.6 tok/s single stream, acceptance length 2.23 on mixed prompts; DFlash2 drafter 36.7 tok/s, acceptance 2.93 | [W19] |

The MTP acceptance lengths of 3.81-5.12 on the `incoai/GLM-5.3-DFlash2` card belong to GLM-5.3 (744B), not to GLM-5.3-Flash; the Flash drafter card `incoai/GLM-5.3-Flash-DFlash2` says its numbers "are being re-measured" [W20]. A search result attributed an MTP-5 acceptance length of about 2.55 on 2× DGX Spark to an NVIDIA forum post; the post returned HTTP 403 and is not verified here.

## Release history

| Model | Created on Hugging Face | Parameters [M-here] | Architecture | Layers | Context (config) | Licence | Note |
|---|---|---:|---|---:|---:|---|---|
| GLM-4.7-Flash | 2026-01-19 | 31.2B | `glm4_moe_lite` | - | - | MIT | Previous "Flash" model, unrelated architecture |
| GLM-5 | 2026-02-11 | 753.9B (744B-A40B) | `glm_moe_dsa` | 78 | 202,752 | MIT | First GLM with DSA |
| GLM-5.1 | 2026-04-03 | 753.9B | `glm_moe_dsa` | 78 | 202,752 | MIT | Agentic post-training |
| GLM-5.2 | 2026-06-16 | 753.3B | `glm_moe_dsa` | 78 | 1,048,576 | MIT | 1M context, IndexShare (one indexer per 4 sparse layers), improved MTP |
| GLM-5.3 | 2026-08-25 | 753.3B | `glm_moe_dsa` | 78 | 1,048,576 | other (`glm-5.3`) | Same base model as GLM-5.2, new post-training |
| GLM-5.3-Flash (FP8) and -BF16 | 2026-08-25; blog 2026-08-26 | 321.3B (320B-A18B) | `glm5_next` | 45 + MTP | 1,048,576 | MIT | New base model (30T-token multimodal corpus), first hybrid linear/sparse GLM, first natively multimodal GLM-5 model |

Sources: [M-here] L8 (`zai-org-models.json`, configs of each repository); [W5] for the descriptions. The Z.ai API page compares GLM-5.3-Flash with "GLM-5.3 (355B total, 32B activated) … 92 layers" [W4]; those are the GLM-4.5 numbers that the blog uses [W2], and GLM-5.3's config has 78 layers.

Revisions of the Flash checkpoint [M-here] L8:

| Date | Commit | Change |
|---|---|---|
| 2026-08-25 | `3c7f1b4d38` | Repository created |
| 2026-08-26 | `545670dd4e` … `dbc994b51d` | Weights, configs and tokenizer uploaded; all 62 shards last changed on 2026-08-26 13:06-13:07 UTC; `config.json` last changed 2026-08-26 12:13 UTC |
| 2026-08-26 to 2026-08-31 | several "update" commits | Chat template, README, licence, `pipeline_tag` |
| 2026-09-04 | `690b705278` | Chat template: early `break` in the tool-result reordering check (after SGLang PR #36957) |
| 2026-09-07 | `eb9eb208eb` | `.eval_results/GLM-5.3-Flash.yaml` added |
| 2026-10-12 | `91b6921580` | Agents' Last Exam result 26.3 added |
| 2026-10-15 | `46a050bec1` | Chat template: sort-merge tool-result validation and reordering (port of GLM-5.3 #31) |

No re-trained or re-quantised revision of the Flash weights exists from Z.ai. The BF16 repository has the same template commits [M-here] L8. Z.ai also lists an API-only `glm-5.3-flashx` at "about 200 tokens/s" [W4], with no weights.

## Open questions

- Z.ai's counting rule for "18B active" (16.74B to 17.94B depending on what is counted)
- Whether 4-bit community checkpoints quantise the BF16 KDA projections, which decides whether a token reads about 18.7 GB or about 13.6 GB at 4-bit experts
- MTP acceptance length for GLM-5.3-Flash on a single-user agent workload; the only verified figure is 2.23 (4 draft tokens, NVFP4, mixed prompts)
- IFBench (61.30 against 76.67) and AA-LCR (71.0 against 78.6) are the two places where an independent harness shows GLM-5.3-Flash clearly behind DeepSeek V4.1 Flash; no source explains why

## Sources

Web sources, all read on 2026-10-16:

- [W1] Hugging Face repository `zai-org/GLM-5.3-Flash`: model card https://huggingface.co/zai-org/GLM-5.3-Flash, files `config.json`, `chat_template.jinja`, `generation_config.json`, `tokenizer_config.json`, `processor_config.json`, `.eval_results/*.yaml` under https://huggingface.co/zai-org/GLM-5.3-Flash/tree/main, and https://huggingface.co/api/models/zai-org/GLM-5.3-Flash
- [W2] Z.ai blog "GLM-5.3-Flash: Frontier Intelligence, Flash Cost", dated 2026-08-26, https://z.ai/blog/glm-5.3-flash (content read from https://z.ai/blog/assets/glm-5.3-flash-nnmBGEIY.js and the architecture image https://z-cdn-media.chatglm.cn/prompts-rich-media-resources/5.3-flash-blog/HyqVZw2wze.png and Pareto chart https://z-cdn-media.chatglm.cn/prompts-rich-media-resources/5.3-flash-blog/Sy_ehD3wzx.png)
- [W3] Benchmark chart on the card, https://raw.githubusercontent.com/zai-org/GLM-5/refs/heads/main/resources/bench_53.png
- [W4] Z.ai API documentation, https://docs.z.ai/guides/llm/glm-5.3-flash
- [W5] GLM-5 GitHub README, https://github.com/zai-org/GLM-5 (read from https://raw.githubusercontent.com/zai-org/GLM-5/main/README.md)
- [W6] Hugging Face transformers `glm5_next`, https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm5_next/modeling_glm5_next.py and https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/glm5_next.md
- [W7] vLLM recipe, https://recipes.vllm.ai/zai-org/GLM-5.3-Flash
- [W8] SGLang cookbook, https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.3-Flash
- [W9] Artificial Analysis comparison, https://artificialanalysis.ai/models/comparisons/deepseek-v4-1-flash-vs-glm-5-3-flash
- [W10] Vals AI, https://www.vals.ai/models/zai_glm-5.3-flash
- [W11] Vals AI, https://www.vals.ai/models/deepseek_deepseek-v4.1-flash
- [W12] NVIDIA NVFP4 card, https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4
- [W13] NVIDIA NVFP4 card, https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4 (values as recorded in `reports/research/deepseek-v41/02-checkpoints-quality.md`, source [2] there)
- [W14] DeepSeek V4.1 Flash card, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash (re-read; copy at `logs/glm-53-flash-facts/readme_deepseek-v41-flash.md`)
- [W15] GLM-5.3 card, https://huggingface.co/zai-org/GLM-5.3
- [W16] https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4
- [W17] https://huggingface.co/RadixArk/GLM-5.3-Flash-NVFP4
- [W18] https://huggingface.co/OneNexus/GLM-5.3-Flash-MXFP4
- [W19] https://huggingface.co/cfontes/glm-5.3-flash-dflash2-tp4
- [W20] https://huggingface.co/incoai/GLM-5.3-DFlash2 and https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2

Local sources: commands L1-L10 in the Method table; DeepSeek V4.1 Flash per-token bytes from `reports/research/deepseek-v41/03-fit-analysis.md` ("Bytes read per decode token").

<!-- complete -->
