#!/usr/bin/env bash
# E29-H105 Arm 2: vLLM draft_model cross-stack. One process per engine config, P6 single card.
set -u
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
W=qbench_draftmodel_vllm.py

echo "=== no-spec prose baseline ==="
$PY $W --spec-tokens 0 --workload prose    --label vllm_nospec_prose    --out reports/results/qbench/h105_vllm_nospec_prose.json
echo "=== draft_model prose k=4 ==="
$PY $W --spec-tokens 4 --workload prose    --label vllm_dm_prose_k4     --out reports/results/qbench/h105_vllm_dm_prose_k4.json
echo "=== no-spec verbatim baseline ==="
$PY $W --spec-tokens 0 --workload verbatim --label vllm_nospec_verbatim --out reports/results/qbench/h105_vllm_nospec_verbatim.json
echo "=== draft_model verbatim k=4 ==="
$PY $W --spec-tokens 4 --workload verbatim --label vllm_dm_verbatim_k4  --out reports/results/qbench/h105_vllm_dm_verbatim_k4.json
echo "[ARM2 DONE]"
