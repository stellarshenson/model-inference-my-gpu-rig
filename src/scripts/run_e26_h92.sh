#!/bin/bash
# E26-H92: vLLM automatic prefix caching (APC) True vs False, shared 1024-tok prefix + unique 64-tok tail, b128.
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

echo "=== E26-H92 A: enable_prefix_caching=True ==="
$PY src/scripts/qbench_prefixcache.py --apc true \
    --label e26_h92_apc_true --out reports/results/qbench/e26_h92_apc_true.json
echo "=== E26-H92 B: enable_prefix_caching=False ==="
$PY src/scripts/qbench_prefixcache.py --apc false \
    --label e26_h92_apc_false --out reports/results/qbench/e26_h92_apc_false.json
echo "=== E26-H92 driver done ==="
