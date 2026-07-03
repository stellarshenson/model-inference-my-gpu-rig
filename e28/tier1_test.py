# E28-H101 tier 1 runtime test: locally-rebuilt (sm_120a) MSLK bf16i4bf16_rowwise
import os
import sys

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import glob

import torch

so = glob.glob(
    "/home/lab/workspace/test-gpu/e28/build_tier1_120a/mslk_local_120a.so"
)
assert so, "extension .so not found"
torch.ops.load_library(so[0])
print("loaded", so[0])
print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))

torch.manual_seed(0)
dev = "cuda:0"
M, K, N = 32, 4096, 4096
group = 128


def int4_row_quantize(x, group_size=128):
    n_bit = 4
    to_quant = x.reshape(-1, group_size).to(torch.float)
    max_val = to_quant.amax(dim=1, keepdim=True)
    min_val = to_quant.amin(dim=1, keepdim=True)
    max_int = 2**n_bit - 1
    scales = (max_val - min_val).clamp(min=1e-6) / max_int
    zeros = min_val + scales * (2 ** (n_bit - 1))
    out = to_quant.sub(min_val).div(scales).round().clamp_(0, max_int)
    out = (out - 2 ** (n_bit - 1)).to(dtype=torch.int8).reshape(x.shape)
    scales = scales.view(x.shape[0], -1).t().contiguous()
    zeros = zeros.view(x.shape[0], -1).t().contiguous()
    return out, scales, zeros


def pack_int4(x):
    low_x = x[:, ::2]
    high_x = x[:, 1::2]
    high_x = torch.bitwise_left_shift(high_x, 4)
    low_x = torch.bitwise_and(low_x, 0xF)
    return torch.bitwise_or(low_x, high_x).contiguous()


x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
w = torch.randn(N, K, dtype=torch.bfloat16, device=dev)
wq, w_scale, w_zp = int4_row_quantize(w, group)
wq_packed = pack_int4(wq).to(device=dev)
w_scale = w_scale.to(device=dev, dtype=torch.bfloat16)
w_zp = w_zp.to(device=dev, dtype=torch.bfloat16)

# dequant reference: dequant = q * scale + zero (q is recentered by -8, zero = min + 8*scale)
w_dq = (
    wq.to(torch.float32).reshape(N, K // group, group)
    * w_scale.t().to(torch.float32).unsqueeze(-1)
    + w_zp.t().to(torch.float32).unsqueeze(-1)
).reshape(N, K)
y_ref = x.to(torch.float32) @ w_dq.t()

print("calling torch.ops.mslk.bf16i4bf16_rowwise ...", flush=True)
try:
    y = torch.ops.mslk.bf16i4bf16_rowwise(x, wq_packed, w_scale, w_zp)
    torch.cuda.synchronize()
except Exception as e:
    print("RUNTIME FAILURE:", repr(e))
    sys.exit(2)

rel = ((y.to(torch.float32) - y_ref).norm() / y_ref.norm()).item()
mx = (y.to(torch.float32) - y_ref).abs().max().item()
print(f"rel_fro={rel:.5f} max_abs={mx:.4f}")
print("VERDICT:", "OK" if rel < 1e-2 else "MISMATCH")
