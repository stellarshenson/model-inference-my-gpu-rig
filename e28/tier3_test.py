# E28-H101 tier 3 runtime test: locally-built vLLM Marlin W4A16 on sm_120
import os
import sys

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch

torch.ops.load_library("/home/lab/workspace/test-gpu/e28/build_tier3/marlin_sm120.so")
sys.path.insert(0, "/home/lab/workspace/test-gpu/e28")
from marlin_helpers import marlin_gemm, marlin_quantize, marlin_workspace

print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
torch.manual_seed(0)
dev = "cuda:0"

for dtype in (torch.float16, torch.bfloat16):
    for M, K, N in [(1, 4096, 4096), (32, 4096, 4096), (8192, 768, 2304)]:
        x = torch.randn(M, K, dtype=dtype, device=dev) / 10
        w = torch.randn(K, N, dtype=dtype, device=dev) / 10
        w_ref, q_w, s = marlin_quantize(w, 128)
        ws = marlin_workspace(N, dev)
        y = marlin_gemm(x, q_w, s, ws, K, N)
        torch.cuda.synchronize()
        y_ref = x @ w_ref
        rel = ((y.float() - y_ref.float()).norm() / y_ref.float().norm()).item()
        status = "OK" if rel < 1e-2 else "MISMATCH"
        print(f"{str(dtype):15s} M={M:5d} K={K} N={N}: rel_fro={rel:.5f} {status}")
print("DONE")
