"""Export mmBERT-base to ONNX (fp32, dynamic batch/seq) for the TensorRT round (E15)."""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch
from transformers import AutoModel, AutoConfig

import sys

MODEL = "jhu-clsp/mmBERT-base"
FP16 = "--fp16" in sys.argv
OUT = "models/onnx/mmbert-base-fp16.onnx" if FP16 else "models/onnx/mmbert-base.onnx"
DEV = "cuda:0" if FP16 else "cpu"          # fp16 ops need GPU for tracing

cfg = AutoConfig.from_pretrained(MODEL)
cfg.reference_compile = False
model = AutoModel.from_pretrained(
    MODEL, config=cfg, torch_dtype=torch.float16 if FP16 else torch.float32).to(DEV).eval()

ids = torch.randint(100, 5000, (2, 256), device=DEV)
mask = torch.ones_like(ids)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
torch.onnx.export(
    model, (ids, mask), OUT,
    input_names=["input_ids", "attention_mask"],
    output_names=["last_hidden_state"],
    dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                  "attention_mask": {0: "batch", 1: "seq"},
                  "last_hidden_state": {0: "batch", 1: "seq"}},
    opset_version=17, dynamo=False,
)
print("exported", OUT, os.path.getsize(OUT) // 1024 // 1024, "MiB")
