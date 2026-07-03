#!/bin/bash
# E24-H84 MoE-only rerun: DeepGEMM FP8 kernels fail on sm_120 ("Unknown SF transformation"),
# disable them so vLLM falls back to Triton/CUTLASS FP8. Same sweep as the main driver.
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
export VLLM_USE_DEEP_GEMM=0
export VLLM_MOE_USE_DEEP_GEMM=0
export CUDA_HOME=/home/lab/venvs/cuda13/lib/python3.12/site-packages/nvidia/cu13
export CC=/opt/conda/envs/cudabuild/bin/gcc
export CXX=/opt/conda/envs/cudabuild/bin/g++
export NVCC_PREPEND_FLAGS='-ccbin /opt/conda/envs/cudabuild/bin/g++'
export CPATH=/home/lab/venvs/pyinc
export HF_HUB_OFFLINE=1
PY=/home/lab/venvs/vllm/bin/python

echo "=== E24-H84 MoE rerun (DeepGEMM off) start $(date -Is) ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 5 > logs/E24-H84-vram-moe.log 2>&1 &
SMIPID=$!
$PY src/scripts/qbench_vllm_sweep.py --model Qwen/Qwen3-30B-A3B-FP8 --label e24_h84_moe \
    --prompt-len 512 --gen-len 128 --batches 1,8,32,64,128 --gpu-mem 0.85 \
    --out reports/results/qbench/e24_h84_moe.json
RC=$?
kill $SMIPID 2>/dev/null
echo "=== MoE rerun exit $RC $(date -Is) ==="
