#!/bin/bash
# E25-H88 STEP 1: pure-default engine init on PRO 6000 (idx 1), capture resolved
# compilation mode + cudagraph_mode from INFO logs, plus in-session bs=1/b128 baseline.
cd /home/lab/workspace/test-gpu
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1
export CUDA_HOME=$HOME/venvs/cuda13/lib/python3.12/site-packages/nvidia/cu13
export CC=/opt/conda/envs/cudabuild/bin/gcc
export CXX=/opt/conda/envs/cudabuild/bin/g++
export NVCC_PREPEND_FLAGS='-ccbin /opt/conda/envs/cudabuild/bin/gcc'
export CPATH=/home/lab/venvs/pyinc
export VLLM_LOGGING_LEVEL=INFO

exec /home/lab/venvs/vllm/bin/python src/scripts/qbench_vllm.py \
  --model Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 \
  --label e25_h88_step1_defaults \
  --n-prompts 128 \
  --out reports/results/qbench/e25_h88_step1_defaults.json
