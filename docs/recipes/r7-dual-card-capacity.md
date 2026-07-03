# R7 - Beyond one card: capacity pooling (123B on 96+24 GB)

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence rounds E23 (H74-H78) and E24-H85 in the [experiments log](../experiments/quantized-inference-experiments.md).

Without GPU P2P (any WSL2 box; check `nvidia-smi topo -m`), pool cards for capacity only - the SHM latency floor (~74 us) kills TP/EP.

```bash
# GGUF bigger than your biggest card: uneven layer split (100.6 GB Q6_K → 11.2 tok/s bs=1)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 $B/llama-bench \
  -m mistral-large-q6_k-00001-of-00003.gguf -ngl 999 --split-mode layer -ts 82/18 -fa 1 -p 512 -n 128
# llama-bench wants -ts 82/18 (slash); commas mean separate sweep configs. Size the ratio to VRAM.

# high-concurrency 72B: uneven pipeline parallelism (448 b32 / 832 b64 vs 275 solo)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0     # big card = stage 0
export VLLM_PP_LAYER_PARTITION=64,16                             # 80 layers split by VRAM ratio
export NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0              # WSL2 dual-card NCCL
# + r0 env; then: LLM(model=..., pipeline_parallel_size=2, gpu_memory_utilization=0.92)
```

- **PP-2 is a concurrency lever** - b16 is *slower* than solo (227.9 vs 275); deploy it only for b32+ serving
- **Replication** - two independent servers (one per card) + client-side routing is the only near-lossless two-card speed mode (0.98x the matched sum)
- **Speed parallelism is dead without P2P** - TP-2 0.5-0.6x solo, EP-2 0.96x TP-2; latency floor is the wall, not bandwidth
- **Portability** - with real P2P (NVLink / datacenter PCIe) re-measure TP before writing it off; the no-speed law is a no-P2P result
