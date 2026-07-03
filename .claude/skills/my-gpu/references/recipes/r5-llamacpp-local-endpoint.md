# R5 - Decoder local / small endpoint: llama.cpp (28.5 tok/s 72B interactive)

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence rounds E12, E17, E22 in the [experiments log](../experiments/quantized-inference-experiments.md).

Q4_K_M is the interactive winner at every size - 4-bit moves the fewest bytes and single-stream decode is pure weight bandwidth. This is the run side; build the binaries first per [`r9-llamacpp-build-recipe.md`](r9-llamacpp-build-recipe.md).

```bash
B=vendor/llama.cpp/build/bin
# single stream (7B: 213 tok/s P6; 72B: 28.5 tok/s - beats vLLM fp8's 19.2)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-cli -m model-q4_k_m.gguf -ngl 99 -fa on

# small-team endpoint: slots + quantized KV (70-78% of engine throughput)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-server -m model-q4_k_m.gguf \
  -ngl 99 -fa on --parallel 16 --ctx-size 32768 \
  --cache-type-k q8_0 --cache-type-v q8_0 --host 0.0.0.0 --port 8080
```

- **Operating point** - slot scaling is monotone (7B P6: p8 496 → p16 831 → p32 1,140 gen tok/s); a 24 GB card serves 16 users at reading speed (505 aggregate); `--ctx-size` divides across slots
- **KV q8_0** - halves KV memory for 4-6% throughput; needs a `GGML_CUDA_FA_ALL_QUANTS=ON` build
- **Q4 batch dip** - Q4_K_M has a local dip at exactly B8 (627 vs Q8_0's 790); serving ~8 streams, use Q8_0 or size slots to 16
- **Switch to vLLM** ([r4](r4-vllm-serving-quant-ladder.md)) when aggregate throughput dominates - continuous batching is ~8x slots at high concurrency
- **GPU enumeration trap** - llama.cpp lists CUDA devices fastest-first, not PCI order; always pin with `CUDA_DEVICE_ORDER=PCI_BUS_ID`
