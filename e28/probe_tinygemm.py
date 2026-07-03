# E28-H101 probe: does aten._weight_int4pack_mm (tinygemm) work on sm_120?
import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch

torch.manual_seed(0)
dev = "cuda:0"
print("GPU:", torch.cuda.get_device_name(0), "cc:", torch.cuda.get_device_capability(0))

M, K, N = 32, 4096, 4096
group = 128
inner_k_tiles = 8

w = torch.randn(N, K, dtype=torch.bfloat16, device=dev)
x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)

# quantize per-group (uint4 asymmetric, tinygemm convention) via torchao helper
from torchao.quantization.utils import groupwise_affine_quantize_tensor

wq_uint8, scales_and_zeros = groupwise_affine_quantize_tensor(w, 4, group, dtype=torch.bfloat16)
# wq_uint8 is already packed uint8 [N, K/2] (two int4 per byte)
packed = torch.ops.aten._convert_weight_to_int4pack(wq_uint8, inner_k_tiles)
y = torch.ops.aten._weight_int4pack_mm(x, packed, group, scales_and_zeros)
torch.cuda.synchronize()

# reference: dequantized GEMM
from torchao.quantization.utils import groupwise_affine_dequantize_tensor

w_dq = groupwise_affine_dequantize_tensor(wq_uint8, scales_and_zeros, 4, group)
y_ref = x @ w_dq.t()
err = (y - y_ref).abs().max().item()
rel = ((y - y_ref).norm() / y_ref.norm()).item()
print(f"tinygemm _weight_int4pack_mm: max_abs_err={err:.4f} rel_fro={rel:.5f}")
print("VERDICT:", "OK" if rel < 1e-2 else "MISMATCH")
