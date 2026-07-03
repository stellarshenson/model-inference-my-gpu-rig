#!/bin/bash
# E24-H85: MoE EP-2 vs TP-2 vs single-P6 under WSL2 (no verified P2P).
# Model Qwen3-30B-A3B-FP8. Arms: (c) single-P6 control, (a) TP=2, (b) TP=2 + expert-parallel.
# b64 aggregate + bs=1 decode (512-in/128-out greedy). Same driver/basis as H84 for comparability.
# sm_120 MoE FP8: DeepGEMM off (Unknown SF transformation). Dual-card: WSL2 NCCL cumem fixes.
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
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
MODEL=Qwen/Qwen3-30B-A3B-FP8

# ---------- Arm (c): control single-GPU P6 ----------
echo "=== ARM C single-P6 start $(date -Is) ==="
CUDA_VISIBLE_DEVICES=1 $PY src/scripts/qbench_vllm_sweep.py --model $MODEL --label e24_h85_c_single_p6 \
    --prompt-len 512 --gen-len 128 --batches 1,64 --gpu-mem 0.85 --tp 1 \
    --out reports/results/qbench/e24_h85_c_single_p6.json
echo "=== ARM C exit $? $(date -Is) ==="

# ---------- dual-card env (WSL2 NCCL fixes + INFO logs for transport line) ----------
export NCCL_CUMEM_ENABLE=0
export NCCL_CUMEM_HOST_ENABLE=0
export VLLM_LOGGING_LEVEL=INFO
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,P2P

# ---------- Arm (a): TP=2 ----------
echo "=== ARM A tp2 start $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0,1 $PY src/scripts/qbench_vllm_sweep.py --model $MODEL --label e24_h85_a_tp2 \
    --prompt-len 512 --gen-len 128 --batches 1,64 --gpu-mem 0.85 --tp 2 \
    --out reports/results/qbench/e24_h85_a_tp2.json
echo "=== ARM A exit $? $(date -Is) ==="

# ---------- Arm (b): TP=2 + expert-parallel ----------
echo "=== ARM B tp2-ep start $(date -Is) ==="
CUDA_VISIBLE_DEVICES=0,1 $PY src/scripts/qbench_vllm_sweep.py --model $MODEL --label e24_h85_b_tp2_ep \
    --prompt-len 512 --gen-len 128 --batches 1,64 --gpu-mem 0.85 --tp 2 --enable-expert-parallel \
    --out reports/results/qbench/e24_h85_b_tp2_ep.json
echo "=== ARM B exit $? $(date -Is) ==="

echo "=== E24-H85 DRIVER DONE $(date -Is) ==="
