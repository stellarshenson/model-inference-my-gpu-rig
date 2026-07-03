#!/bin/bash
# E25-H87 arm B: vLLM ngram (prompt-lookup) vs no-spec, Qwen2.5-7B-GPTQ-Int4, copy vs prose.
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

echo "=== E25-H87 arm B: no-spec baseline (copy+prose, bs1 + b64) ==="
$PY src/scripts/qbench_ngram_vllm.py --spec-tokens 0 --label e25_h87_vllm_nospec \
    --out reports/results/qbench/e25_h87_vllm_nospec.json
echo "=== E25-H87 arm B: ngram k=8 lookup=4 (copy+prose, bs1 + b64) ==="
$PY src/scripts/qbench_ngram_vllm.py --spec-tokens 8 --prompt-lookup-max 4 --label e25_h87_vllm_ngram \
    --out reports/results/qbench/e25_h87_vllm_ngram.json
echo "=== E25-H87 arm B done ==="
