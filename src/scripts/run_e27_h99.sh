#!/usr/bin/env bash
# E27-H99 hybrid MLP-fp4 / attn-int8 encoder quant, PRO 4000 (card 0).
set -u
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
M=jhu-clsp/mmBERT-base
for method in int8dyn nvfp4-full hybrid mlp-only; do
  echo "=== $method $(date +%T) ==="
  timeout 400 python3 src/scripts/qbench_hybrid.py --model "$M" --method "$method" \
    --compile default --attn sdpa --batch 32 --seq 256 \
    --chunks reports/results/chunks.json --out "reports/results/qbench/e27_h99_${method}.json" \
    2>&1 | grep -E "\[hybrid\]|Error|Traceback|CUDA|assert" | grep -v _pytree
done
echo "=== DONE $(date +%T) ==="
