#!/bin/bash
# E24-H83 driver: gpt-oss-120b expert CPU-offload frontier on P4 (RTX PRO 4000, PCI idx 0)
# Sweeps llama-bench --n-cpu-moe {36,30,24,18}; one JSON per point + VRAM sample log.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
BIN=vendor/llama.cpp/build/bin/llama-bench
MODEL=models/gguf/gpt-oss-120b/gpt-oss-120b-mxfp4-00001-of-00003.gguf

for N in 36 30 24 18; do
  echo "=== E24-H83 point ncmoe=$N start $(date -Is) ==="
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 10 > "logs/E24-H83-vram-ncmoe$N.log" 2>&1 &
  SMIPID=$!
  "$BIN" -m "$MODEL" -ngl 99 -ncmoe "$N" -p 512 -n 128 -r 3 -o json --progress \
    > "reports/results/qbench/e24_h83_ncmoe$N.json" 2> "logs/E24-H83-bench-ncmoe$N.err"
  RC=$?
  kill "$SMIPID" 2>/dev/null
  echo "=== point ncmoe=$N exit $RC ==="
done
echo "E24-H83 DRIVER DONE"
