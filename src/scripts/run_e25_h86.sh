#!/bin/bash
# E25-H86 driver: in-run no-spec baseline first, then eagle3 k={4,6,8} sweep.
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

echo "=== E25-H86 baseline no-spec ==="
$PY src/scripts/qbench_eagle3.py --spec-tokens 0 --label e25_h86_nospec \
    --out reports/results/qbench/e25_h86_nospec.json
for k in 4 6 8; do
    echo "=== E25-H86 eagle3 k=$k ==="
    $PY src/scripts/qbench_eagle3.py --spec-tokens $k --label e25_h86_eagle3_k$k \
        --out reports/results/qbench/e25_h86_eagle3_k$k.json
done
echo "=== E25-H86 driver done ==="
