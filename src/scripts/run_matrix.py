"""Orchestrate the quantized-inference benchmark matrix.

Runs each config as an isolated qbench_worker.py subprocess on a pinned GPU (by UUID),
with a per-config timeout so a hang/crash cannot stall the matrix. Writes one JSON per
config into reports/results/qbench/ and appends progress to a log.

Usage (from project root): python src/scripts/run_matrix.py --configs configs/E01.json --log logs/E01.log
Each config dict: {id, gpu_uuid, model, method, compile, attn, batch, seq}
"""
import os, sys, json, time, subprocess, argparse
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent          # src/scripts (co-located worker)
ROOT = Path(__file__).resolve().parents[2]            # project root (reports/results/ live here)
CHUNKS = ROOT / "reports" / "results" / "chunks.json"
OUTDIR = ROOT / "reports" / "results" / "qbench"
OUTDIR.mkdir(parents=True, exist_ok=True)


def run_one(c, timeout, warmup, passes):
    out = OUTDIR / f"{c['id']}.json"
    env = {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": c["gpu_uuid"],
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    cmd = [
        sys.executable, str(SCRIPT_DIR / "qbench_worker.py"),
        "--model", c["model"], "--method", c["method"],
        "--compile", c.get("compile", "none"), "--attn", c.get("attn", "eager"),
        "--batch", str(c["batch"]), "--seq", str(c["seq"]),
        "--chunks", str(CHUNKS), "--warmup", str(warmup), "--passes", str(passes),
        "--out", str(out),
    ]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        dt = time.time() - t0
        if out.exists():
            rec = json.loads(out.read_text())
            rec["gpu_label"] = c.get("gpu_label", "")
            rec["wall_run_s"] = round(dt, 1)
            out.write_text(json.dumps(rec, indent=2))
            tok = rec.get("tokens_per_s", 0)
            status = "OK" if rec.get("ok") else f"ERR {rec.get('error','')[:50]}"
            return f"{c['id']:<34} {status:<12} {tok:>10,.0f} tok/s  ({dt:.0f}s)"
        return f"{c['id']:<34} NO_OUTPUT rc={p.returncode} ({dt:.0f}s) {p.stderr[-120:]}"
    except subprocess.TimeoutExpired:
        rec = {**c, "ok": False, "error": f"timeout>{timeout}s"}
        out.write_text(json.dumps(rec, indent=2))
        return f"{c['id']:<34} TIMEOUT>{timeout}s ({time.time()-t0:.0f}s)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--passes", type=int, default=30)
    a = ap.parse_args()

    configs = json.loads(Path(a.configs).read_text())
    log = Path(a.log)
    log.write_text(f"# matrix {a.configs} | {len(configs)} configs | start\n")
    for i, c in enumerate(configs, 1):
        line = run_one(c, a.timeout, a.warmup, a.passes)
        stamp = f"[{i}/{len(configs)}] {line}"
        print(stamp, flush=True)
        with log.open("a") as f:
            f.write(stamp + "\n")
    print("DONE", flush=True)
    with log.open("a") as f:
        f.write("DONE\n")


if __name__ == "__main__":
    main()
