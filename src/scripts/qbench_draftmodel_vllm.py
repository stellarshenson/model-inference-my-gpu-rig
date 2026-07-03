"""E29-H105 Arm 2: vLLM 0.24 speculative_config draft_model - 0.5B draft on 7B-GPTQ-Int4 target.
bs=1 (per-prompt decode) + b32 (batched throughput). One engine config per process.
Run with ~/venvs/vllm/bin/python; pin GPU via CUDA_VISIBLE_DEVICES=1."""
import os, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TARGET = "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4"
DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"


def spec_counters(llm):
    out = {}
    try:
        for m in llm.get_metrics():
            if "spec_decode" in m.name and hasattr(m, "value"):
                out[m.name] = m.value
    except Exception as e:
        out["metrics_error"] = str(e)
    return out


def build_prompts(workload, pw, n):
    chunks = [c for c in json.load(open("reports/results/chunks.json")) if len(c.split()) > 120]
    if workload == "prose":
        return ["Continue the following text.\n\n" + " ".join(c.split()[:pw]) for c in chunks][:n]
    else:  # verbatim
        t = ("Reproduce the following passage verbatim, word for word, exactly as written. "
             "Do not summarize or change anything.\n\nPASSAGE:\n{b}\n\nVERBATIM COPY:\n")
        return [t.format(b=" ".join(c.split()[:pw])) for c in chunks][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-tokens", type=int, default=0)   # 0 = no spec
    ap.add_argument("--workload", choices=["prose", "verbatim"], default="prose")
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-prompts", type=int, default=8)      # bs=1 loop count
    ap.add_argument("--b32", type=int, default=32)           # batched pass size
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--prompt-words", type=int, default=384)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"target": TARGET, "draft": DRAFT, "label": a.label, "workload": a.workload,
           "spec_tokens": a.spec_tokens, "gen_len": a.gen_len, "kind": "vllm-draft_model", "ok": False}
    try:
        import torch
        from vllm import LLM, SamplingParams
        rec["device"] = torch.cuda.get_device_name(0)
        prompts = build_prompts(a.workload, a.prompt_words, max(a.n_prompts, a.b32) + 1)
        warmup = prompts[0]
        bs1_prompts = prompts[1:1 + a.n_prompts]
        b32_prompts = prompts[1:1 + a.b32]

        kwargs = dict(model=TARGET, gpu_memory_utilization=a.gpu_mem,
                      enforce_eager=False, disable_log_stats=False, max_model_len=4096)
        if a.spec_tokens > 0:
            kwargs["speculative_config"] = {"method": "draft_model", "model": DRAFT,
                                            "num_speculative_tokens": a.spec_tokens}
        print(f"[dm] init {a.label} spec_tokens={a.spec_tokens} workload={a.workload}", flush=True)
        t0 = time.time()
        llm = LLM(**kwargs)
        rec["engine_init_s"] = time.time() - t0
        rec["spec_method_resolved"] = getattr(getattr(llm.llm_engine, "vllm_config", None), "speculative_config", None) and str(llm.llm_engine.vllm_config.speculative_config.method)

        sp = SamplingParams(max_tokens=a.gen_len, ignore_eos=True, temperature=0)
        llm.generate([warmup], sp)
        c0 = spec_counters(llm)

        # bs=1 decode (per-prompt)
        per = []
        for p in bs1_prompts:
            t = time.time(); llm.generate([p], sp); per.append(a.gen_len / (time.time() - t))
        per_s = sorted(per)
        rec["bs1_per_prompt_tok_s"] = [round(x, 2) for x in per]
        rec["bs1_mean_tok_s"] = sum(per) / len(per)
        rec["bs1_median_tok_s"] = per_s[len(per_s) // 2]

        # b32 batched throughput
        tb = time.time(); outs = llm.generate(b32_prompts, sp); dtb = time.time() - tb
        gen = sum(len(o.outputs[0].token_ids) for o in outs)
        rec["b32_n"] = len(b32_prompts); rec["b32_gen_tokens"] = gen
        rec["b32_aggregate_tok_s"] = gen / dtb; rec["b32_wall_s"] = dtb

        c1 = spec_counters(llm)
        if a.spec_tokens > 0:
            d = {k: c1[k] - c0.get(k, 0) for k in c1 if isinstance(c1[k], (int, float))}
            drafts = d.get("vllm:spec_decode_num_drafts", 0)
            dtoks = d.get("vllm:spec_decode_num_draft_tokens", 0)
            acc = d.get("vllm:spec_decode_num_accepted_tokens", 0)
            rec["spec_counters_delta"] = d
            if drafts: rec["mean_acceptance_length"] = 1.0 + acc / drafts
            if dtoks: rec["draft_acceptance_rate"] = acc / dtoks
        rec["ok"] = True
        print(f"[dm] OK {a.label} bs1_med {rec['bs1_median_tok_s']:.1f} mean {rec['bs1_mean_tok_s']:.1f} "
              f"| b32_agg {rec['b32_aggregate_tok_s']:.1f} | acc_len {rec.get('mean_acceptance_length','-')}", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-2000:]
        print(f"[dm] FAILED {rec['error']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
