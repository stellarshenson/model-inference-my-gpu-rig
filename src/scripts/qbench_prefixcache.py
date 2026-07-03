"""E26-H92: vLLM automatic prefix caching (APC) on a shared-prefix workload.
128 concurrent requests share an identical 1,024-token system prefix (Amodei-essay
text) + a unique ~64-token tail, 128-token generations. One engine start per
invocation (--apc true|false). Measures wall-clock total-token throughput
(nominal prompt+gen tokens / wall time - NOT server-credited computed-token
counts, since APC "serves" prompt tokens it never recomputes) and per-request
TTFT (RequestOutput.metrics.first_token_latency, requires disable_log_stats=False).
Run with ~/venvs/vllm/bin/python, pin GPU via CUDA_VISIBLE_DEVICES."""
import os, json, time, argparse, statistics, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def build_prompts(tok, n, prefix_len, tail_len):
    chunks = json.load(open("reports/results/chunks.json"))
    text = " ".join(" ".join(c.split()) for c in chunks)
    ids = tok(text)["input_ids"]

    prefix_ids = ids[:prefix_len]
    prefix_text = tok.decode(prefix_ids)
    separator = "\n\nRespond in the same voice, addressing: "

    buffer = 50
    tail_ids = ids[prefix_len + buffer:]
    span = len(tail_ids) - tail_len
    assert span > 0, "essay too short for tail pool"
    stride = max(8, span // n)
    tails = [tok.decode(tail_ids[(i * stride) % span: (i * stride) % span + tail_len])
             for i in range(n)]

    prompts = [prefix_text + separator + t for t in tails]
    return prompts, prefix_text + separator


def pctl(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apc", required=True, choices=["true", "false"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4")
    ap.add_argument("--prefix-len", type=int, default=1024)
    ap.add_argument("--tail-len", type=int, default=64)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--n-prompts", type=int, default=128)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    apc = a.apc == "true"
    rec = {"model": a.model, "enable_prefix_caching": apc, "label": a.label,
           "prefix_len": a.prefix_len, "tail_len": a.tail_len, "gen_len": a.gen_len,
           "n_prompts": a.n_prompts, "gpu_mem": a.gpu_mem, "kind": "vllm-prefixcache",
           "ok": False}
    try:
        import torch
        from vllm import LLM, SamplingParams
        rec["device"] = torch.cuda.get_device_name(0)
        print(f"[pfx] {rec['device']} | {a.model} enable_prefix_caching={apc}", flush=True)

        kwargs = dict(model=a.model, gpu_memory_utilization=a.gpu_mem, dtype="bfloat16",
                      enforce_eager=False, disable_log_stats=False,
                      enable_prefix_caching=apc)
        t0 = time.time()
        llm = LLM(**kwargs)
        rec["engine_init_s"] = time.time() - t0

        tok = llm.get_tokenizer()
        prompts, shared_prefix_text = build_prompts(tok, a.n_prompts, a.prefix_len, a.tail_len)
        rec["prompt_tokens_actual"] = [len(tok(p)["input_ids"]) for p in prompts]
        rec["shared_prefix_tokens_actual"] = len(tok(shared_prefix_text)["input_ids"])

        # warmup on unrelated content (no overlap with the essay-derived shared prefix),
        # then clear any cache state so both arms start cold for the timed batch
        warmup_prompt = ("This is an unrelated warmup request used only to trigger "
                          "compilation and CUDA graph capture. " * 30)[:2000]
        sp = SamplingParams(max_tokens=a.gen_len, ignore_eos=True, temperature=0)
        llm.generate([warmup_prompt], sp, use_tqdm=False)
        llm.reset_prefix_cache()

        # timed batch: identical fixed workload for both arms
        t = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.time() - t
        rec["wall_s"] = dt

        prompt_tok_counts = [len(o.prompt_token_ids) for o in outs]
        gen_tok_counts = [len(o.outputs[0].token_ids) for o in outs]
        nominal_total_tokens = sum(prompt_tok_counts) + sum(gen_tok_counts)
        rec["nominal_total_tokens"] = nominal_total_tokens
        rec["total_token_tok_s"] = nominal_total_tokens / dt          # wall-clock, total-token basis
        rec["gen_only_tok_s"] = sum(gen_tok_counts) / dt              # gen-only basis, for cross-ref

        ttfts = [o.metrics.first_token_latency for o in outs if o.metrics is not None]
        rec["ttft_n"] = len(ttfts)
        if ttfts:
            rec["ttft_mean_ms"] = statistics.mean(ttfts) * 1000
            rec["ttft_median_ms"] = statistics.median(ttfts) * 1000
            rec["ttft_p90_ms"] = pctl(ttfts, 0.90) * 1000
            rec["ttft_p99_ms"] = pctl(ttfts, 0.99) * 1000
            rec["ttft_min_ms"] = min(ttfts) * 1000
            rec["ttft_max_ms"] = max(ttfts) * 1000

        cached = [o.num_cached_tokens for o in outs if o.num_cached_tokens is not None]
        if cached:
            rec["num_cached_tokens_mean"] = statistics.mean(cached)
            rec["num_cached_tokens_max"] = max(cached)
            rec["cache_hit_frac_mean"] = statistics.mean(
                c / p for c, p in zip(cached, prompt_tok_counts))

        rec["quality_samples"] = [{"prompt_tail": p[-100:], "output": o.outputs[0].text[:200]}
                                   for p, o in zip(prompts[:3], outs[:3])]
        rec["ok"] = True
        print(f"[pfx] OK apc={apc}: wall {dt:.3f}s | total-token {rec['total_token_tok_s']:,.1f} tok/s "
              f"| gen-only {rec['gen_only_tok_s']:,.1f} tok/s | TTFT mean {rec.get('ttft_mean_ms', 0):.1f} ms "
              f"p90 {rec.get('ttft_p90_ms', 0):.1f} ms | cache_hit_frac {rec.get('cache_hit_frac_mean', 0):.3f}",
              flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1500:]
        print(f"[pfx] FAILED {rec['error']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
