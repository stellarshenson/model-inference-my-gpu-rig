"""Quantized-inference benchmark worker. Runs ONE config on ONE pinned GPU.

Parent sets CUDA_VISIBLE_DEVICES=<uuid> before this imports torch, so cuda:0 is the pinned card.
Isolated per config: a CUDA assert or quant-kernel crash cannot poison the rest of the matrix.
"""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoTokenizer, AutoModel, AutoConfig, FineGrainedFP8Config


def install_mx_contiguity_shim():
    """E27-H97: torchao 0.17.0 to_mx() asserts data_hp.is_contiguous() (mx_tensor.py:174),
    which blocks MXFP8 on XLM-R-style encoders (bge-m3) whose activations reach to_mx
    non-contiguous. to_mx reshapes data_hp immediately after the assert, so contiguating
    the input first is numerically identical (same logical values, row-major layout).
    Patch the module-global to_mx; MXTensor.to_mx (classmethod) calls it at line 603."""
    from torchao.prototype.mx_formats import mx_tensor as _mxt
    _orig_to_mx = _mxt.to_mx

    def _to_mx_contig(data_hp, *args, **kwargs):
        return _orig_to_mx(data_hp.contiguous(), *args, **kwargs)

    _mxt.to_mx = _to_mx_contig
    print("[worker] MX contiguity shim installed on mx_tensor.to_mx", flush=True)


def build_model(model_name, method, attn):
    """Return an eval model on cuda:0 for the requested precision/quant method."""
    cfg = AutoConfig.from_pretrained(model_name)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False                       # ModernBERT compile-hang guard
    common = dict(config=cfg, attn_implementation=attn)

    if method == "fp8-ft":                                  # transformers native FP8 (FineGrainedFP8Config)
        m = AutoModel.from_pretrained(model_name, quantization_config=FineGrainedFP8Config(),
                                      device_map="cuda:0", **common)
        return m.eval()

    dtype = {"fp32": torch.float32, "fp16": torch.float16}.get(method, torch.bfloat16)
    m = AutoModel.from_pretrained(model_name, torch_dtype=dtype, **common).to("cuda:0").eval()

    if method in ("fp32", "bf16", "fp16"):
        return m

    # torchao methods: quantize the bf16 model in place (Linear layers -> quantized tensors)
    from torchao.quantization import (
        quantize_, Int8WeightOnlyConfig, Int8DynamicActivationInt8WeightConfig,
        Int4WeightOnlyConfig, Float8WeightOnlyConfig, Float8DynamicActivationFloat8WeightConfig,
    )
    if method == "ao-mxfp8":
        from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
        quantize_(m, MXDynamicActivationMXWeightConfig())
        return m
    ao = {
        "ao-int8w":   Int8WeightOnlyConfig,
        "ao-int8dyn": Int8DynamicActivationInt8WeightConfig,
        "ao-int4w":   Int4WeightOnlyConfig,
        "ao-fp8w":    Float8WeightOnlyConfig,
        "ao-fp8dyn":  Float8DynamicActivationFloat8WeightConfig,
    }[method]
    quantize_(m, ao())
    return m


def make_inputs(model_name, chunks_path, batch, seq):
    """Real essay tokens, padded/truncated to `seq`, tiled to `batch` rows."""
    tok = AutoTokenizer.from_pretrained(model_name)
    chunks = json.loads(open(chunks_path).read())
    pool = (chunks * (batch // len(chunks) + 1))[:batch]
    enc = tok(pool, return_tensors="pt", padding="max_length", truncation=True, max_length=seq)
    return {k: v.to("cuda:0") for k, v in enc.items()}


def fidelity(model, model_name, chunks_path):
    """Mean-pooled, L2-normed embedding of a FIXED input (first 8 chunks, seq 256),
    so the fingerprint is comparable across methods of the same model. Analysis compares
    cosine vs the bf16 fingerprint to catch a fast-but-broken quantization."""
    tok = AutoTokenizer.from_pretrained(model_name)
    chunks = json.loads(open(chunks_path).read())[:8]
    enc = tok(chunks, return_tensors="pt", padding="max_length", truncation=True, max_length=256)
    enc = {k: v.to("cuda:0") for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc).last_hidden_state.float()          # [8, 256, H]
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)    # [8, H] mean-pool
    pooled = torch.nn.functional.normalize(pooled, dim=-1)
    return pooled.cpu().tolist()


def bench(model, enc, warmup, passes):
    ids, mask = enc["input_ids"], enc["attention_mask"]
    with torch.no_grad():
        for _ in range(warmup):
            model(input_ids=ids, attention_mask=mask)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        # GPU-time via CUDA events + wall-clock (host overhead = wall - gpu)
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(passes)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(passes)]
        t_wall = time.time()
        for i in range(passes):
            starts[i].record()
            model(input_ids=ids, attention_mask=mask)
            ends[i].record()
        torch.cuda.synchronize()
        wall = time.time() - t_wall
    gpu_ms = sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / passes
    wall_ms = wall / passes * 1000
    bs = ids.shape[0]
    return {
        "gpu_ms_per_batch": gpu_ms,
        "wall_ms_per_batch": wall_ms,
        "host_overhead_ms": wall_ms - gpu_ms,
        "tokens_per_s": bs * ids.shape[1] / (gpu_ms / 1000),
        "samples_per_s": bs / (gpu_ms / 1000),
        "peak_vram_mib": torch.cuda.max_memory_allocated() // 1024 // 1024,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True)          # fp32 bf16 fp16 fp8-ft ao-int8w ao-int8dyn ao-int4w ao-fp8w ao-fp8dyn
    ap.add_argument("--compile", default="none")        # none default reduce-overhead max-autotune
    ap.add_argument("--attn", default="eager")          # eager sdpa
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--passes", type=int, default=30)
    ap.add_argument("--shim", action="store_true")     # E27-H97: to_mx contiguity shim
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"model": a.model, "method": a.method, "compile": a.compile, "attn": a.attn,
           "batch": a.batch, "seq": a.seq, "shim": a.shim, "ok": False}
    try:
        if a.shim:
            install_mx_contiguity_shim()
        dev = torch.cuda.get_device_name(0)
        maj, mn = torch.cuda.get_device_capability(0)
        rec["device"], rec["compute_cap"] = dev, f"{maj}.{mn}"
        print(f"[worker] {dev} cc{maj}.{mn} | {a.model} {a.method} compile={a.compile} "
              f"attn={a.attn} b{a.batch} s{a.seq}", flush=True)

        enc = make_inputs(a.model, a.chunks, a.batch, a.seq)
        t0 = time.time()
        model = build_model(a.model, a.method, a.attn)
        rec["mem_after_load_mib"] = torch.cuda.memory_allocated() // 1024 // 1024
        try:
            rec["fingerprint"] = fidelity(model, a.model, a.chunks)   # correctness guardrail
        except Exception as fe:
            rec["fingerprint_error"] = f"{type(fe).__name__}: {fe}"
        if a.compile != "none":
            mode = None if a.compile == "default" else a.compile
            model = torch.compile(model, mode=mode)
        rec["load_s"] = time.time() - t0

        rec.update(bench(model, enc, a.warmup, a.passes))
        rec["ok"] = True
        print(f"[worker] OK {rec['tokens_per_s']:,.0f} tok/s | gpu {rec['gpu_ms_per_batch']:.2f} ms "
              f"| host {rec['host_overhead_ms']:.2f} ms | peak {rec['peak_vram_mib']} MiB", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-1500:]
        print(f"[worker] FAILED {rec['error']}", flush=True)

    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
