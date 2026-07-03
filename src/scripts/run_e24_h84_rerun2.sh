#!/bin/bash
# E24-H84 fresh rerun: MoE-vs-dense batching scaling on P6 (RTX PRO 6000, PCI idx 1).
# dense: Qwen3-4B quant fp8 (default kernels). MoE: Qwen3-30B-A3B-FP8, DeepGEMM off
# (its FP8 MoE kernels fail on sm_120 - "Unknown SF transformation").
# One engine start per model, sweep b {1,8,32,64,128}, 512-in/128-out greedy ignore_eos.
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
export CUDA_HOME=/home/lab/venvs/cuda13/lib/python3.12/site-packages/nvidia/cu13
export CC=/opt/conda/envs/cudabuild/bin/gcc
export CXX=/opt/conda/envs/cudabuild/bin/g++
export NVCC_PREPEND_FLAGS='-ccbin /opt/conda/envs/cudabuild/bin/g++'
export CPATH=/home/lab/venvs/pyinc
export HF_HUB_OFFLINE=1
PY=/home/lab/venvs/vllm/bin/python

# ---------- dense control: Qwen3-4B fp8 (default kernels) ----------
echo "=== E24-H84 dense4b start $(date -Is) ==="
$PY src/scripts/qbench_vllm_sweep.py --model Qwen/Qwen3-4B --quantization fp8 --label e24_h84_dense4b \
    --prompt-len 512 --gen-len 128 --batches 1,8,32,64,128 --gpu-mem 0.85 \
    --out reports/results/qbench/e24_h84_dense4b.json
RC2=$?
echo "=== dense4b exit $RC2 $(date -Is) ==="

# ---------- MoE: Qwen3-30B-A3B-FP8 (DeepGEMM off for sm_120) ----------
export VLLM_USE_DEEP_GEMM=0
export VLLM_MOE_USE_DEEP_GEMM=0
echo "=== E24-H84 MoE start $(date -Is) ==="
$PY src/scripts/qbench_vllm_sweep.py --model Qwen/Qwen3-30B-A3B-FP8 --label e24_h84_moe \
    --prompt-len 512 --gen-len 128 --batches 1,8,32,64,128 --gpu-mem 0.85 \
    --out reports/results/qbench/e24_h84_moe.json
RC1=$?
echo "=== MoE exit $RC1 $(date -Is) ==="

echo "=== E24-H84 RERUN2 DONE dense4b=$RC2 moe=$RC1 $(date -Is) ==="
