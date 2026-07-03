"""E27-H100: vLLM pooling-runner embedding of a variable-length passage corpus.
Submits natural-length passages under continuous batching (max_num_seqs = concurrency),
counts REAL (unpadded) input tokens over wall time. Compares against the torch
fixed-shape b32 s256 padded pipeline in real tokens/s.
Run with ~/venvs/vllm/bin/python; GPU pinned via CUDA_VISIBLE_DEVICES by the parent."""
import os, sys, json, time, argparse, traceback, statistics

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--passages", default="reports/results/e27_passages.json")
    ap.add_argument("--concurrency", type=int, required=True)   # -> max_num_seqs
    ap.add_argument("--quantization", default="fp8")            # fp8 | none
    ap.add_argument("--gpu-mem", type=float, default=0.80)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    quant = None if a.quantization.lower() in ("none", "", "bf16") else a.quantization
    passages = json.load(open(a.passages))
    rec = {"model": a.model, "concurrency": a.concurrency, "quantization": quant,
           "n_passages": len(passages), "kind": "vllm-embed", "label": a.label, "ok": False}
    try:
        import torch
        from vllm import LLM
        rec["device"] = torch.cuda.get_device_name(0)
        maj, mn = torch.cuda.get_device_capability(0); rec["compute_cap"] = f"{maj}.{mn}"
        print(f"[embed] {rec['device']} | {a.model} quant={quant} max_num_seqs={a.concurrency}",
              flush=True)

        kwargs = dict(model=a.model, runner="pooling", dtype="bfloat16",
                      gpu_memory_utilization=a.gpu_mem, enforce_eager=False,
                      disable_log_stats=True, max_num_seqs=a.concurrency,
                      max_num_batched_tokens=32768)
        if quant:
            kwargs["quantization"] = quant
        t0 = time.time()
        llm = LLM(**kwargs)
        rec["engine_init_s"] = time.time() - t0

        # warmup (compilation / cudagraph capture)
        llm.embed(passages[:8], use_tqdm=False)
        llm.embed(passages, use_tqdm=False)

        walls, toks = [], None
        for _ in range(a.reps):
            t = time.time()
            outs = llm.embed(passages, use_tqdm=False)
            dt = time.time() - t
            walls.append(dt)
            toks = sum(len(o.prompt_token_ids) for o in outs)
        best = min(walls)
        rec.update({
            "real_tokens": int(toks),
            "mean_len": toks / len(passages),
            "wall_best_s": best,
            "wall_median_s": statistics.median(walls),
            "walls_s": walls,
            "real_tok_s_best": toks / best,
            "real_tok_s_median": toks / statistics.median(walls),
            "ok": True,
        })
        # save embeddings of first 16 passages for cross-stack cosine
        emb16 = [list(map(float, o.outputs.embedding)) for o in outs[:16]]
        rec["emb16"] = emb16
        rec["emb_dim"] = len(emb16[0]) if emb16 else None
        print(f"[embed] OK conc={a.concurrency} real {rec['real_tok_s_best']:,.0f} tok/s "
              f"(best {best*1000:.1f} ms, {toks} real tokens)", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-2000:]
        print(f"[embed] FAILED {rec['error']}", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
