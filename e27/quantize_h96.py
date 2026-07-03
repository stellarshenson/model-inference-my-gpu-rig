"""E27-H96: modelopt int8 QDQ PTQ on the fp16 mmBERT ONNX.
Entropy calibration over the 256-row essay set; non-quantized ops kept fp16.
Run with ~/venvs/trt/bin/python, pinned CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1."""
import os, sys, time, json
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
from modelopt.onnx.quantization import quantize

SRC = "models/onnx/mmbert-base-fp16.onnx"
OUT = "models/onnx/mmbert-base-int8-qdq.onnx"

d = np.load("e27/calib.npz")
calib = {"input_ids": d["input_ids"].astype(np.int64),
         "attention_mask": d["attention_mask"].astype(np.int64)}
print(f"[quant] calib input_ids {calib['input_ids'].shape} -> int8 entropy PTQ", flush=True)

t0 = time.time()
quantize(
    SRC,
    quantize_mode="int8",
    calibration_data=calib,
    calibration_method="entropy",
    calibration_eps=["cuda:0", "cpu"],
    high_precision_dtype="fp16",
    output_path=OUT,
)
dt = time.time() - t0
sz = os.path.getsize(OUT) // 1024 // 1024 if os.path.exists(OUT) else -1
print(f"[quant] done in {dt:.0f}s -> {OUT} ({sz} MiB)", flush=True)
