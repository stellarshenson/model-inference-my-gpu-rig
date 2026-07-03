#!/usr/bin/env bash
# E27-H96: build+bench the int8 QDQ engine (strongly-typed) and re-time the fp16 engine
# head-to-head in-session, then fidelity cosine for both vs the bf16 reference. Card 1 (P6).
set -x
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export HF_HUB_OFFLINE=1
PY=~/venvs/trt/bin/python
cd /home/lab/workspace/test-gpu

QDQ=models/onnx/mmbert-base-int8-qdq.onnx
INT8_ENGINE=models/trt/mmbert-int8-P6.plan
FP16_ENGINE=models/trt/mmbert-fp16-P6.plan
FP16_ONNX=models/onnx/mmbert-base-fp16.onnx

# 1. build + bench int8 QDQ engine (strongly-typed: precision from ONNX Q/DQ dtypes)
$PY qbench_trt.py --onnx $QDQ --engine $INT8_ENGINE --precision int8 --strongly-typed \
    --batch 32 --seq 256 --out results/qbench/e27_h96_int8_trt.json

# 2. re-time the fp16 engine in the same session (drift control; engine already built by E15)
$PY qbench_trt.py --onnx $FP16_ONNX --engine $FP16_ENGINE --precision fp16 \
    --batch 32 --seq 256 --out results/qbench/e27_h96_fp16_trt.json

# 3. fidelity cosine vs bf16 reference for both engines
$PY e27/trt_fidelity.py --engine $INT8_ENGINE --label int8-qdq \
    --out results/qbench/e27_h96_int8_fidelity.json
$PY e27/trt_fidelity.py --engine $FP16_ENGINE --label fp16 \
    --out results/qbench/e27_h96_fp16_fidelity.json
