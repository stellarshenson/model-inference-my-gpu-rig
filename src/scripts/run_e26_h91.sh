#!/bin/bash
# E26-H91 driver: default-KV (auto) baseline arm, then fp8_e4m3 KV arm. One engine start each.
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

echo "=== E26-H91 arm 1: kv auto (in-session baseline) ==="
$PY src/scripts/qbench_kvdtype.py --kv-dtype auto --label e26_h91_kvauto \
    --out reports/results/qbench/e26_h91_kvauto.json
echo "=== E26-H91 arm 2: kv fp8_e4m3 ==="
$PY src/scripts/qbench_kvdtype.py --kv-dtype fp8_e4m3 --label e26_h91_kvfp8 \
    --out reports/results/qbench/e26_h91_kvfp8.json
echo "=== E26-H91 driver done ==="
