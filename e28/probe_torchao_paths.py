# E28-H101 probe: torchao Int4WeightOnlyConfig packing formats on sm_120
import os
import sys

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import copy
import torch
from torchao.quantization import Int4WeightOnlyConfig, quantize_

fmt = sys.argv[1] if len(sys.argv) > 1 else "tile_packed_to_4d"
torch.manual_seed(0)
dev = "cuda:0"
print("GPU:", torch.cuda.get_device_name(0), "| packing_format:", fmt)

lin = torch.nn.Linear(4096, 4096, bias=False, dtype=torch.bfloat16, device=dev)
x = torch.randn(32, 4096, dtype=torch.bfloat16, device=dev)
y_ref_fp = lin(x)

qlin = copy.deepcopy(lin)
quantize_(qlin, Int4WeightOnlyConfig(group_size=128, int4_packing_format=fmt))
y = qlin(x)
torch.cuda.synchronize()
rel = ((y - y_ref_fp).norm() / y_ref_fp.norm()).item()
print(f"torchao int4 [{fmt}] vs bf16 ref: rel_fro={rel:.5f} (quant noise expected ~1e-2..1e-1)")

# tighter check vs dequantized weight
w_dq = qlin.weight.dequantize() if hasattr(qlin.weight, "dequantize") else None
if w_dq is not None:
    y_dq = x @ w_dq.t()
    rel_dq = ((y - y_dq).norm() / y_dq.norm()).item()
    print(f"torchao int4 [{fmt}] vs dequant ref: rel_fro={rel_dq:.5f}")
    print("VERDICT:", "OK" if rel_dq < 1e-2 else "MISMATCH")
