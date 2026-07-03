#!/usr/bin/env bash
# E26-H95: flex_attention block-sparse sliding window vs sdpa, mmBERT-base, P6 (card 1), compile default.
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
cd /home/lab/workspace/test-gpu
Q=reports/results/qbench
run() { echo "=== $* ==="; timeout 700 python3 e26/flex_worker.py "$@" 2>&1 | grep -a "worker\]\|flex\]\|Error\|error\|Traceback"; }

# --- re-baseline (sdpa) + flex, bf16, s1024 b32 (primary) ---
run --attn sdpa --method bf16 --batch 32 --seq 1024 --out $Q/e26_h95_bf16_sdpa_s1024_b32.json
run --attn flex --method bf16 --batch 32 --seq 1024 --fidelity --out $Q/e26_h95_bf16_flex_s1024_b32.json
# --- s256 control ---
run --attn sdpa --method bf16 --batch 32 --seq 256 --out $Q/e26_h95_bf16_sdpa_s256_b32.json
run --attn flex --method bf16 --batch 32 --seq 256 --fidelity --out $Q/e26_h95_bf16_flex_s256_b32.json
# --- b8 at s1024 ---
run --attn sdpa --method bf16 --batch 8 --seq 1024 --out $Q/e26_h95_bf16_sdpa_s1024_b8.json
run --attn flex --method bf16 --batch 8 --seq 1024 --fidelity --out $Q/e26_h95_bf16_flex_s1024_b8.json
# --- int8-dynamic stack, s1024 b32 (quant-ratio recovery) ---
run --attn sdpa --method ao-int8dyn --batch 32 --seq 1024 --out $Q/e26_h95_int8dyn_sdpa_s1024_b32.json
run --attn flex --method ao-int8dyn --batch 32 --seq 1024 --fidelity --out $Q/e26_h95_int8dyn_flex_s1024_b32.json
echo "=== E26-H95 MATRIX DONE ==="
