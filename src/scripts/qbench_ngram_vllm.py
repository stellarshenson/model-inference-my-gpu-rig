"""E25-H87 arm B: vLLM ngram (prompt-lookup) speculation, Qwen2.5-7B-GPTQ-Int4.
One engine config per process (nospec vs ngram). Measures bs=1 median tok/s and b64
aggregate for two workloads (copy-heavy vs prose control), with spec-counter deltas.
Run with ~/venvs/vllm/bin/python, GPU pinned via CUDA_VISIBLE_DEVICES."""
import os, json, time, argparse, traceback, statistics

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from qbench_ngram_server import build_prompts

MODEL = "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4"


def spec_counters(llm):
    out = {}
    try:
        for m in llm.get_metrics():
            if "spec_decode" in m.name and hasattr(m, "value"):
                out[m.name] = m.value
    except Exception as e:
        out["metrics_error"] = str(e)
    return out


def delta(c1, c0):
    d = {}
    for k in c1:
        if isinstance(c1[k], (int, float)):
            d[k] = c1[k] - c0.get(k, 0)
    drafts = d.get("vllm:spec_decode_num_drafts", 0)
    acc = d.get("vllm:spec_decode_num_accepted_tokens", 0)
    dt = d.get("vllm:spec_decode_num_draft_tokens", 0)
    d["_mean_accept_len"] = (1.0 + acc / drafts) if drafts else None
    d["_draft_accept_rate"] = (acc / dt) if dt else None
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-tokens", type=int, default=0)   # 0 = no spec
    ap.add_argument("--prompt-lookup-max", type=int, default=4)
    ap.add_argument("--label", required=True)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--bs1-prompts", type=int, default=8)
    ap.add_argument("--n-batch", type=int, default=64)
    ap.add_argument("--prompt-words", type=int, default=384)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"model": MODEL, "label": a.label, "spec_tokens": a.spec_tokens,
           "prompt_lookup_max": a.prompt_lookup_max, "gen_len": a.gen_len,
           "n_batch": a.n_batch, "kind": "ngram-vllm", "ok": False}
    try:
        import torch
        from vllm import LLM, SamplingParams
        rec["device"] = torch.cuda.get_device_name(0)
        chunks = json.load(open("reports/results/chunks.json"))
        wl_prompts = {w: build_prompts(chunks, w, a.prompt_words, a.n_batch + a.bs1_prompts + 1)
                      for w in ("copy", "prose")}  # list of (prompt, tag)

        kwargs = dict(model=MODEL, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
                      enforce_eager=False, disable_log_stats=False, max_model_len=4096)
        if a.spec_tokens > 0:
            kwargs["speculative_config"] = {"method": "ngram",
                                            "num_speculative_tokens": a.spec_tokens,
                                            "prompt_lookup_max": a.prompt_lookup_max,
                                            "prompt_lookup_min": 1}
        t0 = time.time()
        llm = LLM(**kwargs)
        rec["engine_init_s"] = time.time() - t0
        sp = SamplingParams(max_tokens=a.gen_len, ignore_eos=True, temperature=0)

        rec["workloads"] = {}
        for w, tagged in wl_prompts.items():
            warm = tagged[0][0]
            bs1_set = tagged[1:1 + a.bs1_prompts]
            batch_set = [p for p, _ in tagged[1 + a.bs1_prompts: 1 + a.bs1_prompts + a.n_batch]]
            llm.generate([warm], sp)                                    # warmup

            # bs=1 sequential (per-request, tagged, with spec-counter delta each)
            per = []
            for p, tag in bs1_set:
                c0 = spec_counters(llm)
                t = time.time(); llm.generate([p], sp); tps = a.gen_len / (time.time() - t)
                d = delta(spec_counters(llm), c0) if a.spec_tokens else None
                per.append({"tps": round(tps, 1), "template": tag,
                            "accept_len": d["_mean_accept_len"] if d else None})
            c1 = spec_counters(llm)
            vals = sorted(x["tps"] for x in per)
            per_sorted = vals

            # b64 aggregate
            c2 = spec_counters(llm)
            t = time.time(); outs = llm.generate(batch_set, sp); dt = time.time() - t
            c3 = spec_counters(llm)
            gen = sum(len(o.outputs[0].token_ids) for o in outs)

            by_t = {}
            for x in per:
                by_t.setdefault(x["template"], []).append(x["tps"])
            tmpl_stats = {t: {"median": statistics.median(v), "mean": statistics.mean(v),
                              "max": max(v), "n": len(v)} for t, v in by_t.items()}
            rec["workloads"][w] = {
                "bs1_median_tok_s": statistics.median(vals),
                "bs1_mean_tok_s": statistics.mean(vals),
                "bs1_max_tok_s": max(vals),
                "bs1_per": per, "bs1_by_template": tmpl_stats,
                "b64_aggregate_tok_s": gen / dt, "b64_gen_tokens": gen, "b64_s": dt,
                "b64_spec": delta(c3, c2) if a.spec_tokens else None,
            }
            b = rec["workloads"][w]
            print(f"[ngram-vllm] {a.label} [{w}]: bs1 median {b['bs1_median_tok_s']:.1f} "
                  f"mean {b['bs1_mean_tok_s']:.1f} max {b['bs1_max_tok_s']:.1f} "
                  f"| b64 {b['b64_aggregate_tok_s']:,.1f} tok/s "
                  f"| b64_acc {b['b64_spec']['_mean_accept_len'] if b['b64_spec'] else '-'}", flush=True)
        rec["ok"] = True
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1800:]
        print(f"[ngram-vllm] FAILED {rec['error']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
