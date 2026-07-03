"""Benchmark FP8 mmBERT on ONE pinned GPU. Parent sets CUDA_VISIBLE_DEVICES=<uuid>."""
import os, sys, json, time, argparse

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")           # weights cached -> skip Hub HEAD stalls
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoTokenizer, AutoModel, AutoConfig, FineGrainedFP8Config


def load_model(model_name, precision, attn_impl):
    cfg = AutoConfig.from_pretrained(model_name)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False                  # ModernBERT compile-hang guard
    kw = dict(config=cfg, attn_implementation=attn_impl)
    if precision == "fp8":
        kw.update(quantization_config=FineGrainedFP8Config(), device_map="cuda:0")
        model = AutoModel.from_pretrained(model_name, **kw)
    else:  # bf16 baseline
        model = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16, **kw).to("cuda:0")
    return model.eval()


def benchmark(model, enc, batch_sizes, warmup, passes):
    ids, mask = enc["input_ids"], enc["attention_mask"]
    n = ids.shape[0]
    results = []
    for bs in batch_sizes:
        batches = [(ids[i:i + bs], mask[i:i + bs]) for i in range(0, n, bs)]
        with torch.no_grad():
            for j in range(warmup):                    # warmup cycles through batches
                b = batches[j % len(batches)]
                model(input_ids=b[0], attention_mask=b[1])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            for _ in range(passes):
                for b in batches:
                    model(input_ids=b[0], attention_mask=b[1])
            torch.cuda.synchronize()
            elapsed = time.time() - t0
        chunks_done = n * passes
        results.append({
            "batch_size": bs,
            "chunks_per_s": chunks_done / elapsed,
            "tokens_per_s": chunks_done * ids.shape[1] / elapsed,
            "ms_per_batch": elapsed / (len(batches) * passes) * 1000,
            "ms_per_chunk": elapsed / chunks_done * 1000,
            "peak_vram_mib": torch.cuda.max_memory_allocated() // 1024 // 1024,
        })
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--precision", default="fp8")
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--chunk-tokens", type=int, required=True)
    ap.add_argument("--batch-sizes", required=True)     # comma-separated
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev_name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    print(f"[worker] device={dev_name} cc={major}.{minor} "
          f"visible={os.environ.get('CUDA_VISIBLE_DEVICES', '?')[:22]}", flush=True)

    chunks = json.loads(open(a.chunks).read())
    tok = AutoTokenizer.from_pretrained(a.model)
    enc = tok(chunks, return_tensors="pt", padding="max_length",
              truncation=True, max_length=a.chunk_tokens).to("cuda:0")

    t0 = time.time()
    model = load_model(a.model, a.precision, a.attn)
    load_s = time.time() - t0
    print(f"[worker] loaded {a.precision} in {load_s:.1f}s", flush=True)

    batch_sizes = [int(x) for x in a.batch_sizes.split(",")]
    runs = benchmark(model, enc, batch_sizes, a.warmup, a.passes)
    for r in runs:
        print(f"[worker] bs={r['batch_size']:>3}  "
              f"{r['tokens_per_s']:>10,.0f} tok/s  "
              f"{r['ms_per_batch']:>7.2f} ms/batch  "
              f"{r['peak_vram_mib']:>6} MiB", flush=True)

    out = {
        "device": dev_name, "compute_cap": f"{major}.{minor}",
        "precision": a.precision, "load_s": load_s,
        "num_chunks": len(chunks), "chunk_tokens": a.chunk_tokens,
        "runs": runs,
    }
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"[worker] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
