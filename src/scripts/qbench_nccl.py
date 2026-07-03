"""E23-H74 gate: WSL2 NCCL all_reduce microbench between PCI idx 0 (RTX PRO 4000) and idx 1 (RTX PRO 6000).

Pure transport measurement, no model. Two ranks, one per card. Sweeps fp16 all_reduce at
16 KiB / 1 MiB / 64 MiB / 256 MiB / 1 GiB, 5 warmup + 20 timed iters. Reports per-op latency,
algbw = bytes/time and busbw = 2*(n-1)/n * algbw (n=2 -> equal). Also records
torch.cuda.can_device_access_peer both ways and the transport NCCL picks (NCCL_DEBUG=INFO
routed to a debug file which is parsed for 'via P2P/SHM/NET' channel lines).
"""
import os, sys, json, time, glob, argparse

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")      # PCI idx 0 and 1 ONLY - idx 2 is foreign
os.environ.setdefault("NCCL_DEBUG", "INFO")

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SIZES = [                                                  # pre-registered sweep, fp16 payloads
    ("16KiB",  16 * 1024),
    ("1MiB",   1024 * 1024),
    ("64MiB",  64 * 1024 * 1024),
    ("256MiB", 256 * 1024 * 1024),
    ("1GiB",   1024 * 1024 * 1024),
]
WARMUP, ITERS, WORLD = 5, 20, 2


def worker(rank, tmp_out):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29517"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=WORLD)
    if rank == 0:
        print(f"[init] NCCL {torch.cuda.nccl.version()} torch {torch.__version__} "
              f"rank0={torch.cuda.get_device_name(0)} rank1={torch.cuda.get_device_name(1)}", flush=True)

    rows = []
    for name, nbytes in SIZES:
        t = torch.zeros(nbytes // 2, dtype=torch.float16, device=f"cuda:{rank}")  # zeros: sum stays finite
        for _ in range(WARMUP):
            dist.all_reduce(t)
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(ITERS):
            dist.all_reduce(t)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        per_op = (t1 - t0) / ITERS
        algbw = nbytes / per_op / 1e9                       # GB/s
        busbw = 2 * (WORLD - 1) / WORLD * algbw             # n=2 -> == algbw
        rows.append({"size": name, "bytes": nbytes, "latency_us": round(per_op * 1e6, 1),
                     "algbw_GBs": round(algbw, 3), "busbw_GBs": round(busbw, 3)})
        if rank == 0:
            print(f"[sweep] {name:>7}  {per_op*1e6:10.1f} us/op  algbw {algbw:7.3f} GB/s  busbw {busbw:7.3f} GB/s", flush=True)
        del t
        torch.cuda.empty_cache()

    if rank == 0:
        json.dump(rows, open(tmp_out, "w"))
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/results/qbench/e23_h74_nccl.json")
    args = ap.parse_args()

    debug_glob = "logs/E23-H74-nccl-debug"
    os.environ["NCCL_DEBUG_FILE"] = debug_glob + ".%p.log"  # per-pid file, parsed below for transport
    for f in glob.glob(debug_glob + ".*.log"):
        os.remove(f)

    p2p_01 = torch.cuda.can_device_access_peer(0, 1)
    p2p_10 = torch.cuda.can_device_access_peer(1, 0)
    print(f"[p2p] can_device_access_peer(0,1)={p2p_01}  can_device_access_peer(1,0)={p2p_10}", flush=True)

    tmp_out = args.out + ".rows.tmp"
    mp.spawn(worker, args=(tmp_out,), nprocs=WORLD, join=True)
    rows = json.load(open(tmp_out))
    os.remove(tmp_out)

    transport_lines, transport = [], "unknown"
    for f in glob.glob(debug_glob + ".*.log"):
        for line in open(f):
            if "Channel" in line and " via " in line:
                transport_lines.append(line.strip())
    for tag in ("via P2P", "via SHM", "via NET"):
        if any(tag in l for l in transport_lines):
            transport = tag.split()[-1]
            break

    # per-token comm estimate for TP-2 7B: 56 allreduces of ~7 MB, log-log interpolation of time vs bytes
    target = 7 * 1024 * 1024
    import math
    pts = sorted((r["bytes"], r["latency_us"] * 1e-6) for r in rows)
    lo = max(p for p in pts if p[0] <= target)
    hi = min(p for p in pts if p[0] >= target)
    if lo[0] == hi[0]:
        t7 = lo[1]
    else:
        frac = (math.log(target) - math.log(lo[0])) / (math.log(hi[0]) - math.log(lo[0]))
        t7 = math.exp(math.log(lo[1]) + frac * (math.log(hi[1]) - math.log(lo[1])))
    per_token_ms = 56 * t7 * 1e3

    result = {
        "experiment": "E23-H74", "torch": torch.__version__, "nccl": list(torch.cuda.nccl.version()),
        "p2p_0_1": p2p_01, "p2p_1_0": p2p_10,
        "nccl_transport": transport, "transport_lines": transport_lines[:16],
        "table": rows,
        "peak_busbw_GBs": max(r["busbw_GBs"] for r in rows),
        "latency_16KiB_us": rows[0]["latency_us"],
        "per_token_comm_estimate_ms": round(per_token_ms, 3),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)
    print(f"[done] transport={transport} peak_busbw={result['peak_busbw_GBs']} GB/s "
          f"lat16K={result['latency_16KiB_us']} us per_token_comm={result['per_token_comm_estimate_ms']} ms")
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
