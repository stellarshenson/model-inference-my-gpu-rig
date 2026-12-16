---
name: speculative-decoding
description: "Use when choosing speculative decoding on this rig: a trained EAGLE-3 speculator head on vLLM for prose, a generic 0.5B draft model for verbatim-copy output, model-free ngram speculation, the refuted DSpark drafter, and the cases where a draft does not pay, prose with a generic draft and batch serving."
---

# Speculative decoding (shared)

The two speculative-decoding configurations that pay on this rig, and the measurements that close every other configuration. Used by [Qwen3-8B](../models/qwen3-8b.md) for the EAGLE-3 head, [Qwen2.5-7B-Instruct](../models/qwen25-7b-instruct.md) for the copy-work target, [Qwen2.5-0.5B-Instruct](../models/qwen25-05b-instruct.md) for the generic draft and [DeepSeek V4.1 Flash-1017](../models/deepseek-v41-flash-1017.md) for the refuted DSpark drafter.

## Use when

- **Prose with a trained per-target head** - a vLLM EAGLE-3 speculator bound to its exact target gives 2.11x on prose at bs=1 (E25-H86)
- **Output that copies long verbatim spans** - a generic 0.5B draft isolated on a second card gives 1.55-1.72x single-stream and 1.21x at p8 on quote extraction and echo/reformat work (E29-H105)
- **Model-free ngram speculation on copy-dense single streams** - 3.7-5x single-stream on verbatim-copy work, never under batching (E25-H87)
- **Never on prose with a generic draft** - structurally closed: best stacked 0.61x, the whole gate x length x sampling frontier tops at 0.54x (E29-H104)
- **Never under batch serving with a standalone draft** - p8 aggregate 0.24x the no-draft baseline (E22-H71)

## Steps

```python
# (a) trained head - vLLM EAGLE-3: 2.11x on prose bs=1 (Qwen3-8B, acceptance length 2.64)
llm = LLM(model="Qwen/Qwen3-8B", dtype="bfloat16",
          speculative_config={"method": "eagle3",
                              "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
                              "num_speculative_tokens": 6})       # k=6 was the optimum (k=4/6/8 swept)
```

```bash
# (b) verbatim-copy workloads - generic 0.5B draft isolated on a second card: 1.72x single-stream
$B/llama-server -m qwen2.5-7b-instruct-q4_k_m.gguf -ngl 99 -fa on \
  -md qwen2.5-0.5b-instruct-q8_0.gguf -ngld 99 -dev CUDA1 -devd CUDA0 \
  --spec-type draft-simple --spec-draft-n-max 32 --spec-draft-p-min 0.0 \
  --parallel 1 --ctx-size 8192
```

- **When (b) applies** - only where output copies long verbatim spans (quote extraction, echo/reformat): 1.55x n16 / 1.72x n32 single-stream, 1.21x at p8 co-resident; mixed copy work is parity, prose is a loss - gate on workload
- **Copy-work settings invert the prose lore** - loose gate (p-min 0) + long drafts (n32) win because acceptance 0.94-0.97 amortizes the draft forward; greedy sampling on both sides always helps
- **EAGLE-3 head availability** - needs a published speculator per target (RedHatAI publishes several); no head → train one or fall back to (b)/no-spec

## Verify

Trained EAGLE-3 head, Qwen3-8B bf16 on the PRO 6000, vLLM 0.24.0, essay prompts, greedy, 128 tokens, k swept in one process (E25-H86):

| Draft depth k | Mean tok/s | Median tok/s | Ratio | Mean accepted length |
|---:|---:|---:|---:|---:|
| 0 (no-spec) | 87.1 | - | 1.00x | - |
| 4 | 174.7 | - | 2.00x | 2.50 |
| 6 | 184.0 | 196.5 | 2.11x | 2.64 |
| 8 | 172.9 | - | 1.98x | 2.71 |

- **Why k=6 beats k=8** - per-position acceptance at k=6 decays 282 / 172 / 95 / 66 / 53 / 40 over 391 drafts, so rejected drafts at k=8 burn verify work: aggregate falls to 159.6
- **Spread** - per-prompt throughput at k=6 spans 119-258 tok/s; acceptance is content-dependent even within one essay corpus

Copy-work stack, 7B Q4_K_M target with the 0.5B Q8_0 draft isolated on the PRO 4000, greedy, 128 tokens (E29-H105):

| Workload | Setting | tok/s | Ratio | Acceptance |
|---|---|---:|---:|---:|
| Verbatim copy | n-max 32, p-min 0 | 393.5 per stream | 1.723x (no-spec 228.4) | 0.938 |
| Verbatim copy | n-max 16, p-min 0 | 353.1 per stream | 1.546x | 0.969 |
| Verbatim copy | p8 co-resident | 598.9 aggregate | 1.213x (no-spec 493.7) | - |
| Copy mix | median over 3 templates | - | 0.977x | - |

- **Copy mix detail** - verbatim 1.55x, JSON entity extraction 0.98x, summarize-with-citations 0.37x; the win exists only where the output copies verbatim spans

Prose losses with generic drafts:

| Configuration | Result | Hypothesis |
|---|---|---|
| 0.5B draft, ungated n-max 16 | 57.5 tok/s = 0.25x baseline 226 | E17-H52 |
| 0.5B draft, gate p-min 0.75 | 109.8 tok/s = 0.49x | E17-H52, E22-H70 |
| 0.5B gated draft at p8 | 105.6 aggregate = 0.24x baseline 435.0; per stream 14.5 against 66.8; p95 11.2 s against 2.6 s | E22-H71 |
| 72B target, 24x speed ratio, gated | 27.7 against 28.2 = 0.98x | E22-H73 |
| Full 32-point gate x length x sampling frontier | maximum 121.2 tok/s = 0.536x 226 (0.519x the temp-matched 233.7) | E29-H104 |
| Best stacked generic stack | 0.613x at p1, 0.473x at p8 | E29-H105 |

- **The loss is structural** - CUDA graphs already engage on the draft (disabling them costs the spec path another 36.5%, E29-H102); host-side scheduling knobs are flat (poll -0.6%, priority -0.1%, affinity -0.7%, combined -0.7%, E29-H103); calibration cannot flip the sign (E29-H104)

Model-free ngram speculation:

| Engine, workload | Result | Hypothesis |
|---|---|---|
| llama.cpp, prose | 228.3 against 226.2 = 1.01x | E22-H69 |
| llama.cpp, verbatim quote | 884.6 median / 812.6 mean against 221.9 = 3.67-3.99x, acceptance 0.989 | E25-H87 |
| llama.cpp, summarize-with-citations | 1.03x, acceptance 0.242 | E25-H87 |
| llama.cpp, JSON entity extraction | 0.99x, 24 drafts at acceptance 0.083 | E25-H87 |
| vLLM prompt-lookup, copy bs=1 | median 371.4 against 220.7 = 1.68x | E25-H87 |
| vLLM prompt-lookup, prose bs=1 | median 189.9 = 0.86x | E25-H87 |
| vLLM prompt-lookup, b64 copy | 2,828 against 3,860 = 0.73x | E25-H87 |
| vLLM prompt-lookup, b64 prose | 1,734 against 3,955 = 0.44x | E25-H87 |

DSpark drafters on DeepSeek V4.1 Flash-1017 (per-target trained drafters, all refuted):

| Setup | Single stream | Aggregate at 32 | Hypothesis |
|---|---|---|---|
| llama.cpp, 2.00 set, drafter cross-GPU on the PRO 5000 | 128 tokens 21.9 mean (no-draft 27.3), gate raises acceptance to 0.83-0.97 and still loses 2.3 tok/s mean | 89.4 mean against the no-draft 115.1 mean (115.9 maximum) | E31-H116 |
| llama.cpp, 2.25 set, drafter on the same card | 128 tokens 24.3 mean (no-draft 23.1), 512 tokens 28.5 | 68.5 mean against the no-draft 109.0 mean (109.8 maximum) | E31-H117 |
| NInfer, WaveCut IQ1_M, embedded DSpark | 50.8 at 512 tokens against 31.4 = 1.62x, 73.1% drafts accepted | 175.0 maximum against 297.1 no-draft, 24 of 96 requests refused | E31-H120 |

- **DSpark is necessary but not sufficient** - the per-target drafter costs more target forwards than the accepted tokens save; ungated acceptance was 0.46-0.52 on the 128-token runs (E31-H116, E31-H117)
- **NInfer's drafter trades capacity for speed** - one decoding request at a time; the server refuses more than 8 lanes, the half-rate point falls from (8, 512) to (1, 512), and the 1-bit build is not recommended (E31-H120)

## Traps

- **Generic drafts on prose are structurally closed** - best stacked 0.61x, 32-point frontier 0.54x, and neither CPU-side fixes nor calibration move the sign; do not spend a trial on a new gate or thread setting
- **The copy-work optimum is the opposite of the prose optimum** - loose gate p-min 0, long drafts n32, greedy on both sides; tightening the gate or shortening the draft loses the copy win
- **Standalone drafts never stack with batching** - p8 0.24x on prose (E22-H71); ngram collapses at b64 to 0.73x copy and 0.44x prose (E25-H87)
- **The vLLM draft_model cross-arm is unavailable on the GPTQ pair** - vLLM 0.24's vocab guard rejects a target `lm_head` padded to 152064 against a draft vocab of 151936, with no bypass flag (E29-H105)
- **A trained head needs a published speculator** - check the head's target match before planning the trial; no head means train one or use copy work
- **NInfer's DSpark serves one decoding request at a time** - the aggregate falls from 297.1 to 175.0 and 24 of 96 requests are refused with HTTP 429 (E31-H120)
- **Mixed copy work is parity** - 0.977x; the win exists only where output copies verbatim spans, so gate on the workload before enabling speculation

## Sources

- Old recipe [r8-speculative-decoding.md](../../../tmp/workflows/recipes-per-model/before/docs-recipes/r8-speculative-decoding.md) (absorbed as this file)
- [SOTA design](../../quantized-inference-sota.md): Pipeline "Speculative decoding - the law", Performance "Speculative decoding - the closed file"
- my-gpu `SKILL.md`: Recipe - language models (decoders), the Speculative-decoding-law bullet
- Ledger [quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md): E17-H52, E22-H69, E22-H70, E22-H71, E22-H73, E25-H86, E25-H87, E29-H102 to E29-H105, E31-H116, E31-H117, E31-H120 (`hypothesis-tools show`)
- Reports: `reports/research/deepseek-v41/21-dspark-2026-12-04.md`, `22-dspark225-2026-12-04.md`, `23-others-2026-12-05.md`
