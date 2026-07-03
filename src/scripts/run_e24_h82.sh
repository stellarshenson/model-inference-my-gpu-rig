#!/bin/bash
# E24-H82 driver: vLLM MXFP4 path on sm_120 (P6, RTX PRO 6000, PCI idx 1).
# Arm 1: vLLM serve openai/gpt-oss-20b (native MXFP4) offline LLM API, bs=1 decode + b64 aggregate,
#         512-in/128-out greedy; INFO logging to capture the mxfp4 kernel-dispatch line.
# Arm 2: llama.cpp cross-check on the same 20b native-MXFP4 GGUF (llama-bench, bs=1).
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
export CUDA_HOME=/home/lab/venvs/cuda13/lib/python3.12/site-packages/nvidia/cu13
export CC=/opt/conda/envs/cudabuild/bin/gcc
export CXX=/opt/conda/envs/cudabuild/bin/g++
export NVCC_PREPEND_FLAGS='-ccbin /opt/conda/envs/cudabuild/bin/g++'
export CPATH=/home/lab/venvs/pyinc
export VLLM_LOGGING_LEVEL=INFO
export HF_HUB_OFFLINE=1
PY=/home/lab/venvs/vllm/bin/python

# ---------- Arm 1: vLLM offline decode + aggregate ----------
echo "=== E24-H82 arm1 vLLM start $(date -Is) ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 5 > logs/E24-H82-vram-vllm.log 2>&1 &
SMIPID=$!
$PY src/scripts/qbench_vllm.py --model openai/gpt-oss-20b --label e24_h82_vllm_mxfp4 \
    --prompt-len 512 --gen-len 128 --n-prompts 64 --gpu-mem 0.80 \
    --out reports/results/qbench/e24_h82_vllm_mxfp4.json
RC1=$?
kill $SMIPID 2>/dev/null
echo "=== arm1 exit $RC1 $(date -Is) ==="

# ---------- Arm 2: llama.cpp cross-check (bs=1) ----------
B=vendor/llama.cpp/build/bin
MODEL=models/gguf/gpt-oss-20b/gpt-oss-20b-mxfp4.gguf
echo "=== E24-H82 arm2 llama-bench start $(date -Is) ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -l 5 > logs/E24-H82-vram-llamacpp.log 2>&1 &
SMIPID2=$!
$B/llama-bench -m "$MODEL" -ngl 99 -fa 1 -p 512 -n 128 -r 3 -o json --progress \
    > reports/results/llamacpp/e24_h82_llamacpp.json 2> logs/E24-H82-llamacpp.err
RC2=$?
kill $SMIPID2 2>/dev/null
echo "=== arm2 exit $RC2 $(date -Is) ==="

echo "=== E24-H82 DRIVER DONE arm1=$RC1 arm2=$RC2 $(date -Is) ==="
