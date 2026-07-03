#!/usr/bin/env bash
# E27-H98: same-arch size bisect at ~280M (FacebookAI/xlm-roberta-base, XLM-R, 279M) on PRO 6000 (card idx 1).
# Three configs: compiled bf16, int8-dyn+compile, fp8-dyn+compile. attn sdpa, b32 s256.
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

MODEL=FacebookAI/xlm-roberta-base
CHUNKS=reports/results/chunks.json
COMMON="--model $MODEL --attn sdpa --batch 32 --seq 256 --chunks $CHUNKS --compile default"

echo "=== E27-H98 start $(date) ==="
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader

for spec in "bf16:bf16_compile" "ao-int8dyn:int8dyn_compile" "ao-fp8dyn:fp8dyn_compile"; do
  method="${spec%%:*}"; tag="${spec##*:}"
  echo "=== run $tag ($method) $(date) ==="
  python3 src/scripts/qbench_worker.py $COMMON --method "$method" \
      --out "reports/results/qbench/e27_h98_${tag}.json"
done

echo "=== E27-H98 done $(date) ==="
