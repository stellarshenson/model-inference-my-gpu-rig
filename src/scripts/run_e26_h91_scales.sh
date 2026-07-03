#!/bin/bash
# E26-H91 fix attempt 1: fp8 KV + calculate_kv_scales=True (quality + throughput), unique 512/128.
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
export CUDA_HOME=/home/lab/venvs/cuda13/lib/python3.12/site-packages/nvidia/cu13
export CC=/opt/conda/envs/cudabuild/bin/gcc
export CXX=/opt/conda/envs/cudabuild/bin/g++
export NVCC_PREPEND_FLAGS='-ccbin /opt/conda/envs/cudabuild/bin/g++'
export CPATH=/home/lab/venvs/pyinc
PY=/home/lab/venvs/vllm/bin/python
echo "=== E26-H91 fix: kv fp8_e4m3 + calculate_kv_scales ==="
$PY src/scripts/qbench_kvdtype.py --kv-dtype fp8_e4m3 --calc-kv-scales --label e26_h91_kvfp8_scales \
    --out reports/results/qbench/e26_h91_kvfp8_scales.json
echo "=== E26-H91 scales driver done ==="
