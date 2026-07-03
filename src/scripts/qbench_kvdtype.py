"""E26-H91: vLLM KV-cache dtype benchmark (fp8_e4m3 vs auto) for Qwen2.5-7B-GPTQ-Int4.
One engine start per invocation. E13 shapes: 512-token prompts, 128-token generations.
Prompts are unique essay-continuation windows from reports/results/chunks.json (no prefix-cache
sharing - distinct first blocks). Run with ~/venvs/vllm/bin/python, pin GPU via
CUDA_VISIBLE_DEVICES. INFO logging kept so 'GPU KV cache size' lines land in the log."""
import os, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def build_prompts(tok, n, plen):
    chunks = json.load(open("reports/results/chunks.json"))
    text = " ".join(" ".join(c.split()) for c in chunks)
    ids = tok(text)["input_ids"]
    span = len(ids) - plen
    assert span > 0, "essay too short"
    stride = max(16, span // n)  # >= one KV block so first blocks differ
    header = "Continue the following text.\n\n"
    return [header + tok.decode(ids[(i * stride) % span:(i * stride) % span + plen])
            for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv-dtype", required=True)            # auto | fp8_e4m3
    ap.add_argument("--prompt-mode", default="unique")      # unique | repeated (H75/E17 anchor shape)
    ap.add_argument("--calc-kv-scales", action="store_true")  # dynamic fp8 KV scales (fix attempt)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4")
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--n-prompts", type=int, default=128)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"model": a.model, "kv_cache_dtype": a.kv_dtype, "label": a.label,
           "prompt_len": a.prompt_len, "gen_len": a.gen_len, "n_prompts": a.n_prompts,
           "gpu_mem": a.gpu_mem, "kind": "vllm-kvdtype", "ok": False}
    try:
        import torch
        from vllm import LLM, SamplingParams
        rec["device"] = torch.cuda.get_device_name(0)
        print(f"[kv] {rec['device']} | {a.model} kv_cache_dtype={a.kv_dtype}", flush=True)

        kwargs = dict(model=a.model, gpu_memory_utilization=a.gpu_mem, dtype="bfloat16",
                      kv_cache_dtype=a.kv_dtype, enforce_eager=False, disable_log_stats=True)
        if a.calc_kv_scales:
            kwargs["calculate_kv_scales"] = True
            rec["calculate_kv_scales"] = True
        t0 = time.time()
        llm = LLM(**kwargs)
        rec["engine_init_s"] = time.time() - t0

        tok = llm.get_tokenizer()
        if a.prompt_mode == "repeated":                     # H75/E17 anchor shape: one prompt x n
            base = "the quick brown fox jumps over the lazy dog " * (a.prompt_len // 9 + 1)
            ids = tok(base)["input_ids"][: a.prompt_len]
            prompts = [tok.decode(ids)] * a.n_prompts
        else:
            prompts = build_prompts(tok, a.n_prompts, a.prompt_len)
        rec["prompt_mode"] = a.prompt_mode
        rec["prompt_tokens_actual"] = len(tok(prompts[0])["input_ids"])

        sp = SamplingParams(max_tokens=a.gen_len, ignore_eos=True, temperature=0)
        llm.generate([prompts[0]], sp)                                  # warmup

        # bs=1 decode latency (3 reps, min)
        lat = []
        for _ in range(3):
            t = time.time(); llm.generate([prompts[0]], sp); lat.append(time.time() - t)
        rec["bs1_total_s"] = min(lat)
        rec["bs1_decode_tok_s"] = a.gen_len / min(lat)

        # b128 continuous-batching aggregate (unique prompts)
        t = time.time()
        outs = llm.generate(prompts, sp)
        dt = time.time() - t
        gen_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
        rec.update({"batch_gen_tok_s": gen_tokens / dt, "batch_s": dt, "gen_tokens": gen_tokens})

        # quality spot check: 5 natural generations (no ignore_eos)
        spq = SamplingParams(max_tokens=a.gen_len, temperature=0)
        qouts = llm.generate(prompts[:5], spq)
        rec["quality_samples"] = [{"prompt_tail": p[-120:], "output": o.outputs[0].text}
                                  for p, o in zip(prompts[:5], qouts)]
        rec["ok"] = True
        print(f"[kv] OK {a.kv_dtype}: bs1 {rec['bs1_decode_tok_s']:,.1f} tok/s | "
              f"batch{a.n_prompts} {rec['batch_gen_tok_s']:,.1f} tok/s", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1500:]
        print(f"[kv] FAILED {rec['error']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
