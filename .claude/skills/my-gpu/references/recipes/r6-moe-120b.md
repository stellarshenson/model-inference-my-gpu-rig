# R6 - MoE: the 120B capacity class (242 tok/s bs=1 on one 96 GB card)

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence round E24 (H80-H85) in the [experiments log](../experiments/quantized-inference-experiments.md).

Decode bills only active experts - gpt-oss-120b (5.1B active, native MXFP4) decodes 8.5x a dense 72B on the same card.

```bash
B=vendor/llama.cpp/build/bin
# one 96 GB card, fully resident (60.6 GB): 242 tok/s bs=1, 387 aggregate p8
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 $B/llama-server \
  -m gpt-oss-120b-mxfp4-00001-of-00003.gguf -ngl 99 -fa on --parallel 8 --ctx-size 16384

# 24 GB card - spill experts to host RAM: full offload 24.3 tok/s, best 32.4 at ncmoe=24
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 $B/llama-bench \
  -m gpt-oss-120b-mxfp4-00001-of-00003.gguf -ngl 99 --n-cpu-moe 24 -fa 1 -p 512 -n 128
```

- **The ≤ 90% rule** - tune `--n-cpu-moe` so GPU residency stays ≤ ~90% VRAM; oversubscribing hits a VMM-thrash cliff (0.36 tok/s)
- **vLLM path** - serves the same class via MARLIN mxfp4 on sm_120 (248.5 bs=1, 8,232 b64); needs the [r0 env](r0-toolchain-env.md) + `VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0`
- **The active-param law** - a 30B-A3B decodes 4.6x a dense 32B at matched file bytes (~2.15x routed-expert scatter tax); the batching-first law transfers unchanged (MoE b128/b1 52.7x ≈ dense)
- **Never dual-card MoE** - TP-2 and EP-2 both land ~0.5x the single card here, EP-2 is 0.961x plain TP-2 (no P2P - see [r7](r7-dual-card-capacity.md))
