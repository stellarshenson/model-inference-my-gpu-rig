#!/bin/bash
# E27-H100: vLLM fp8 embedding serving of bge-m3 (pooling runner, continuous batching)
# vs the torch fp8-dyn+compile fixed-shape b32 s256 pipeline, in REAL tokens/s.
# Passage corpus reports/results/e27_passages.json (247 passages, mean_len 136.5 tok, pre-committed).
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

echo "=== E27-H100 start $(date) ==="
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader

for c in 32 64 128; do
  echo "=== vLLM embed fp8 concurrency=$c $(date) ==="
  $PY src/scripts/qbench_vllm_embed.py --model BAAI/bge-m3 --quantization fp8 \
      --concurrency $c --label "e27_h100_vllm_fp8_c$c" \
      --out "reports/results/qbench/e27_h100_vllm_fp8_c$c.json"
done

echo "=== E27-H100 vLLM done $(date) ==="
