#!/bin/bash
# E24-H80 driver: MoE decodes at active-param speed on P6 (RTX PRO 6000, PCI idx 1)
# llama-bench tg128 + pp512 at bs=1, -fa 1 -ngl 99, -r 5, -o json; one JSON per model.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
BIN=vendor/llama.cpp/build/bin/llama-bench

declare -A MODELS=(
  [a3b]=models/gguf/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf
  [dense32b]=models/gguf/qwen2.5-32b/Qwen2.5-32B-Instruct-Q4_K_M.gguf
)

for TAG in a3b dense32b; do
  MODEL="${MODELS[$TAG]}"
  echo "=== E24-H80 $TAG start $(date -Is) ==="
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > "logs/E24-H80-vram-$TAG.log" 2>&1 &
  SMIPID=$!
  "$BIN" -m "$MODEL" -ngl 99 -fa 1 -p 512 -n 128 -r 5 -o json --progress \
    > "reports/results/qbench/e24_h80_$TAG.json" 2> "logs/E24-H80-bench-$TAG.err"
  RC=$?
  kill "$SMIPID" 2>/dev/null
  echo "=== $TAG exit $RC $(date -Is) ==="
done
echo "E24-H80 DRIVER DONE"
