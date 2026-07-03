# R8 - Speculative decoding: the two cases that pay

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence rounds E17, E22, E25, E29 in the [experiments log](../experiments/quantized-inference-experiments.md).

Skip generic drafts on prose - structurally closed (best 0.61x; the whole gate x length x sampling frontier tops at 0.54x). These two configurations win:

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
