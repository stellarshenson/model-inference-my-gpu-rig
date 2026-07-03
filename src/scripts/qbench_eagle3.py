"""E25-H86 worker: Qwen3-8B bf16 bs=1 decode with/without trained EAGLE-3 head.
One engine config per process. Run with ~/venvs/vllm/bin/python, pin GPU via
CUDA_VISIBLE_DEVICES. Prompts: natural essay continuation from reports/results/chunks.json."""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def spec_counters(llm):
    """Cumulative spec-decode counters from V1 metrics; {} when no spec."""
    out = {}
    try:
        for m in llm.get_metrics():
            if "spec_decode" in m.name:
                if hasattr(m, "value"):
                    out[m.name] = m.value
                elif hasattr(m, "values"):
                    out[m.name] = list(m.values)
    except Exception as e:
        out["metrics_error"] = str(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-tokens", type=int, default=0)   # 0 = no speculation
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-prompts", type=int, default=8)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--prompt-words", type=int, default=384)
    ap.add_argument("--gpu-mem", type=float, default=0.80)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"model": "Qwen/Qwen3-8B", "label": a.label, "spec_tokens": a.spec_tokens,
           "gen_len": a.gen_len, "n_prompts": a.n_prompts, "kind": "eagle3", "ok": False}
    try:
        import torch
        from vllm import LLM, SamplingParams
        rec["device"] = torch.cuda.get_device_name(0)
        print(f"[eagle3] {rec['device']} | spec_tokens={a.spec_tokens}", flush=True)

        chunks = [c for c in json.load(open("reports/results/chunks.json")) if len(c.split()) > 60]
        prompts = ["Continue the following text.\n\n" + " ".join(c.split()[: a.prompt_words])
                   for c in chunks]
        warmup, prompts = prompts[0], prompts[1: 1 + a.n_prompts]

        kwargs = dict(model="Qwen/Qwen3-8B", dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
                      enforce_eager=False, disable_log_stats=False)
        if a.spec_tokens > 0:
            kwargs["speculative_config"] = {"method": "eagle3",
                                            "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
                                            "num_speculative_tokens": a.spec_tokens}
        t0 = time.time()
        llm = LLM(**kwargs)
        rec["engine_init_s"] = time.time() - t0

        sp = SamplingParams(max_tokens=a.gen_len, ignore_eos=True, temperature=0)
        llm.generate([warmup], sp)                       # warmup
        c0 = spec_counters(llm)

        per = []
        t_all = time.time()
        for p in prompts:
            t = time.time()
            llm.generate([p], sp)
            per.append(a.gen_len / (time.time() - t))
        dt_all = time.time() - t_all
        c1 = spec_counters(llm)

        per_sorted = sorted(per)
        rec.update({"per_prompt_tok_s": [round(x, 2) for x in per],
                    "mean_tok_s": sum(per) / len(per),
                    "median_tok_s": per_sorted[len(per) // 2],
                    "aggregate_tok_s": a.n_prompts * a.gen_len / dt_all, "ok": True})
        if a.spec_tokens > 0:
            d = {}
            for k in c1:
                if isinstance(c1[k], (int, float)):
                    d[k] = c1[k] - c0.get(k, 0)
            drafts = d.get("vllm:spec_decode_num_drafts", 0)
            draft_toks = d.get("vllm:spec_decode_num_draft_tokens", 0)
            accepted = d.get("vllm:spec_decode_num_accepted_tokens", 0)
            rec["spec_counters_delta"] = d
            rec["spec_counters_raw"] = c1
            if drafts:
                rec["mean_acceptance_length"] = 1.0 + accepted / drafts
            if draft_toks:
                rec["draft_acceptance_rate"] = accepted / draft_toks
        print(f"[eagle3] OK {a.label} mean {rec['mean_tok_s']:.1f} tok/s | "
              f"median {rec['median_tok_s']:.1f} | "
              f"acc_len {rec.get('mean_acceptance_length', float('nan')):.3f}", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1500:]
        print(f"[eagle3] FAILED {rec['error']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
