"""E26-H94: FRESH-process load + benchmark of the AOTInductor .pt2.

Measures cold-load wall time (aoti_load_package), first-inference latency, and
steady-state throughput via CUDA events (same tok/s formula as qbench_worker.bench).
No model build here - only the packaged artifact is loaded, proving warmup-free serve.
"""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--passes", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"phase": "load_bench", "pkg": a.pkg, "batch": a.batch, "seq": a.seq, "ok": False}
    try:
        # CUDA context init timed separately (fresh-process cost, not part of package load)
        t_ci = time.time()
        torch.zeros(1, device="cuda:0")
        torch.cuda.synchronize()
        rec["cuda_init_s"] = round(time.time() - t_ci, 3)
        dev = torch.cuda.get_device_name(0)
        maj, mn = torch.cuda.get_device_capability(0)
        rec["device"], rec["compute_cap"] = dev, f"{maj}.{mn}"

        # cold load of the packaged artifact
        t_load = time.time()
        model = torch._inductor.aoti_load_package(a.pkg)
        torch.cuda.synchronize()
        rec["load_s"] = round(time.time() - t_load, 3)
        print(f"[bench] {dev} cc{maj}.{mn} | loaded {a.pkg} in {rec['load_s']}s "
              f"(cuda_init {rec['cuda_init_s']}s)", flush=True)

        ids = torch.randint(100, 5000, (a.batch, a.seq), dtype=torch.long, device="cuda:0")
        mask = torch.ones((a.batch, a.seq), dtype=torch.long, device="cuda:0")

        # first-inference latency (warmup-free readiness = load_s + first_infer_s)
        t_fi = time.time()
        out = model(ids, mask)
        torch.cuda.synchronize()
        rec["first_infer_s"] = round(time.time() - t_fi, 3)
        rec["out_shape"] = list(out.shape)
        rec["out_finite"] = bool(torch.isfinite(out).all().item())
        rec["cold_ready_s"] = round(rec["load_s"] + rec["first_infer_s"], 3)

        # steady-state throughput (CUDA events, same formula as qbench_worker.bench)
        with torch.no_grad():
            for _ in range(a.warmup):
                model(ids, mask)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(a.passes)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(a.passes)]
            t_wall = time.time()
            for i in range(a.passes):
                starts[i].record()
                model(ids, mask)
                ends[i].record()
            torch.cuda.synchronize()
            wall = time.time() - t_wall
        gpu_ms = sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / a.passes
        wall_ms = wall / a.passes * 1000
        rec["gpu_ms_per_batch"] = round(gpu_ms, 3)
        rec["wall_ms_per_batch"] = round(wall_ms, 3)
        rec["host_overhead_ms"] = round(wall_ms - gpu_ms, 3)
        rec["tokens_per_s"] = a.batch * a.seq / (gpu_ms / 1000)
        rec["samples_per_s"] = a.batch / (gpu_ms / 1000)
        rec["peak_vram_mib"] = torch.cuda.max_memory_allocated() // 1024 // 1024
        rec["ok"] = True
        print(f"[bench] OK {rec['tokens_per_s']:,.0f} tok/s | gpu {gpu_ms:.2f} ms | "
              f"load {rec['load_s']}s | first_infer {rec['first_infer_s']}s | "
              f"cold_ready {rec['cold_ready_s']}s | finite={rec['out_finite']}", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-2500:]
        print(f"[bench] FAILED {rec['error']}", flush=True)

    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
