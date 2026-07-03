#!/usr/bin/env bash
# Stage 1: in-session default-compile re-baselines for E25-H89
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1
cd /home/lab/workspace/test-gpu
M=jhu-clsp/mmBERT-base
CH=reports/results/chunks.json

echo "=== bf16 sdpa default (qbench_worker) ==="
python3 src/scripts/qbench_worker.py --model $M --method bf16 --compile default --attn sdpa \
  --batch 32 --seq 256 --chunks $CH --out reports/results/qbench/e25_h89_bf16_sdpa_default.json

echo "=== int8dyn sdpa default (qbench_worker) ==="
python3 src/scripts/qbench_worker.py --model $M --method ao-int8dyn --compile default --attn sdpa \
  --batch 32 --seq 256 --chunks $CH --out reports/results/qbench/e25_h89_int8dyn_sdpa_default.json

echo "=== mxfp8 default (qbench_alt, E19-H72 vehicle) ==="
python3 src/scripts/qbench_alt.py --model $M --kind encoder --method ao-mxfp8 --compile default \
  --batch 32 --seq 256 --out reports/results/qbench/e25_h89_mxfp8_default.json

echo "=== STAGE1 DONE ==="
