#!/bin/bash
# E23-H78 uneven PP-2 buys 72B KV headroom: Qwen2.5-72B fp8-dynamic, pipeline_parallel_size=2,
# VLLM_PP_LAYER_PARTITION=64,16 (P6 gets 64 layers, P4 gets 16), P6 stage first.
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1,0
export VLLM_PP_LAYER_PARTITION=64,16
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
export NCCL_CUMEM_ENABLE=0
export NCCL_CUMEM_HOST_ENABLE=0
# triton/inductor launcher toolchain (enforce_eager off needs a host compiler)
export CUDA_HOME=/home/lab/venvs/cuda13/lib/python3.12/site-packages/nvidia/cu13
export CC=/opt/conda/envs/cudabuild/bin/gcc
export CXX=/opt/conda/envs/cudabuild/bin/g++
export NVCC_PREPEND_FLAGS='-ccbin /opt/conda/envs/cudabuild/bin/g++'
export CPATH=/home/lab/venvs/pyinc
PY=/home/lab/venvs/vllm/bin/python
echo "=== E23-H78 PP-2 72B fp8 uneven 64/16 (P6 first) ==="
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  PP_LAYER_PARTITION=$VLLM_PP_LAYER_PARTITION"
$PY src/scripts/qbench_vllm_pp.py \
    --model RedHatAI/Qwen2.5-72B-Instruct-FP8-dynamic \
    --label e23_h78_pp2_72b_fp8 \
    --pp 2 --gpu-mem 0.92 \
    --prompt-len 256 --gen-len 128 \
    --batches 16,32,64 \
    --out reports/results/qbench/e23_h78_pp2_72b_fp8.json
echo "=== E23-H78 done, exit $? ==="