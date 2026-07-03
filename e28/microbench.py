# E28-H101 measurement 2: int4 fused GEMM vs bf16 GEMM microbench (CUDA events)
import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import json
import sys

import torch

torch.manual_seed(0)
dev = "cuda:0"
GROUP = 128
INNER_K = 8
BACKENDS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["bf16", "tinygemm"]

# (label, K, N) mmBERT-base linears + clean bandwidth point
SHAPES = [
    ("mm_Wqkv_768x2304", 768, 2304),
    ("mm_attnout_768x768", 768, 768),
    ("mm_Wi_768x2304", 768, 2304),
    ("mm_Wo_1152x768", 1152, 768),
    ("sq_4096x4096", 4096, 4096),
]
MS = [1, 8192]  # M=1 GEMV, b32 s256 encoder tokens

if "mslk_local" in BACKENDS:
    torch.ops.load_library(
        "/home/lab/workspace/test-gpu/e28/build_tier1_120a/mslk_local_120a.so"
    )

if "marlin" in BACKENDS:
    torch.ops.load_library("/home/lab/workspace/test-gpu/e28/build_tier3/marlin_sm120.so")
    sys.path.insert(0, "/home/lab/workspace/test-gpu/e28")
    from marlin_helpers import marlin_gemm, marlin_quantize, marlin_workspace

from torchao.quantization.utils import groupwise_affine_quantize_tensor


def bench(fn, iters=200, warmup=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    stop = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        start[i].record()
        fn()
        stop[i].record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) for s, e in zip(start, stop))
    return ts[len(ts) // 2]  # median ms


def mslk_quant(w):
    n_bit = 4
    to_q = w.reshape(-1, GROUP).to(torch.float)
    mx, mn = to_q.amax(1, keepdim=True), to_q.amin(1, keepdim=True)
    scales = (mx - mn).clamp(min=1e-6) / 15
    zeros = mn + scales * 8
    q = to_q.sub(mn).div(scales).round().clamp_(0, 15)
    q = (q - 8).to(torch.int8).reshape(w.shape)
    lo, hi = q[:, ::2] & 0xF, q[:, 1::2] << 4
    packed = (lo | hi).contiguous()
    N = w.shape[0]
    return (
        packed,
        scales.view(N, -1).t().contiguous().to(torch.bfloat16),
        zeros.view(N, -1).t().contiguous().to(torch.bfloat16),
    )


results = {}
print(f"GPU: {torch.cuda.get_device_name(0)}")
for label, K, N in SHAPES:
    w = torch.randn(N, K, dtype=torch.bfloat16, device=dev)
    # tinygemm packing
    wq_u8, snz = groupwise_affine_quantize_tensor(w, 4, GROUP, dtype=torch.bfloat16)
    packed_tg = torch.ops.aten._convert_weight_to_int4pack(wq_u8, INNER_K)
    # mslk packing
    if "mslk_local" in BACKENDS:
        wq_m, ws_m, wz_m = mslk_quant(w)
    # marlin packing (expects w as [K, N])
    if "marlin" in BACKENDS:
        _, marlin_q_w, marlin_s = marlin_quantize(w.t().contiguous(), GROUP)
        marlin_ws = marlin_workspace(N, dev)
    for M in MS:
        x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
        row = {}
        t_bf16 = bench(lambda: x @ w.t())
        row["bf16_ms"] = t_bf16
        if "tinygemm" in BACKENDS:
            t = bench(
                lambda: torch.ops.aten._weight_int4pack_mm(x, packed_tg, GROUP, snz)
            )
            row["tinygemm_ms"] = t
            row["tinygemm_speedup"] = t_bf16 / t
        if "mslk_local" in BACKENDS:
            t = bench(
                lambda: torch.ops.mslk.bf16i4bf16_rowwise(x, wq_m, ws_m, wz_m)
            )
            row["mslk_local_ms"] = t
            row["mslk_local_speedup"] = t_bf16 / t
        if "marlin" in BACKENDS:
            t = bench(
                lambda: marlin_gemm(x, marlin_q_w, marlin_s, marlin_ws, K, N)
            )
            row["marlin_ms"] = t
            row["marlin_speedup"] = t_bf16 / t
        results[f"{label}_M{M}"] = row
        print(label, f"M={M}", {k: round(v, 4) for k, v in row.items()}, flush=True)

out = "/home/lab/workspace/test-gpu/e28/microbench_results.json"
json.dump(results, open(out, "w"), indent=1)
print("saved", out)
