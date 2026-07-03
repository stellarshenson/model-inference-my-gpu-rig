"""vLLM offline throughput sweep (E24-H84): one engine start per model, sweep batch
sizes within the session. Fixed prompt-len/gen-len, greedy, ignore_eos. Records
aggregate gen tok/s per batch and the b128/b1 scaling ratio. Run with the vLLM venv
python, pin GPU via CUDA_DEVICE_ORDER=PCI_BUS_ID + CUDA_VISIBLE_DEVICES."""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quantization", default=None)        # fp8 (on-the-fly dense) | None (ckpt-embedded FP8)
    ap.add_argument("--label", required=True)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--batches", default="1,8,32,64,128")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--tp", type=int, default=1)                        # tensor_parallel_size
    ap.add_argument("--enable-expert-parallel", action="store_true")    # EP for MoE
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    batches = [int(x) for x in a.batches.split(",")]
    rec = {"model": a.model, "quantization": a.quantization, "label": a.label,
           "prompt_len": a.prompt_len, "gen_len": a.gen_len, "batches": batches,
           "tensor_parallel_size": a.tp, "enable_expert_parallel": a.enable_expert_parallel,
           "kind": "vllm_sweep", "ok": False, "points": {}}
    try:
        import torch
        from vllm import LLM, SamplingParams
        rec["device"] = torch.cuda.get_device_name(0)
        rec["n_visible_gpus"] = torch.cuda.device_count()
        maj, mn = torch.cuda.get_device_capability(0); rec["compute_cap"] = f"{maj}.{mn}"
        print(f"[sweep] {rec['n_visible_gpus']}gpu rank0={rec['device']} | {a.model} "
              f"quant={a.quantization} tp={a.tp} ep={a.enable_expert_parallel}", flush=True)

        kwargs = dict(model=a.model, tensor_parallel_size=a.tp,
                      gpu_memory_utilization=a.gpu_mem, dtype="bfloat16",
                      enforce_eager=False, disable_log_stats=True)
        if a.enable_expert_parallel:
            kwargs["enable_expert_parallel"] = True
        if a.quantization:
            kwargs["quantization"] = a.quantization
        t0 = time.time()
        llm = LLM(**kwargs)
        rec["engine_init_s"] = time.time() - t0

        tok = llm.get_tokenizer()
        base = "the quick brown fox jumps over the lazy dog " * (a.prompt_len // 9 + 1)
        ids = tok(base)["input_ids"][: a.prompt_len]
        prompt = tok.decode(ids)
        sp = SamplingParams(max_tokens=a.gen_len, ignore_eos=True, temperature=0)

        for b in batches:
            prompts = [prompt] * b
            llm.generate(prompts, sp)                       # per-batch warmup (graph capture)
            t = time.time()
            outs = llm.generate(prompts, sp)
            dt = time.time() - t
            gen_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
            tok_s = gen_tokens / dt
            rec["points"][str(b)] = {"batch": b, "gen_tokens": gen_tokens,
                                     "batch_s": dt, "gen_tok_s": tok_s}
            print(f"[sweep] b{b:<4} {tok_s:>10,.1f} tok/s  ({dt:.2f}s, {gen_tokens} tok)", flush=True)

        r1 = rec["points"][str(batches[0])]["gen_tok_s"]
        rN = rec["points"][str(batches[-1])]["gen_tok_s"]
        rec["ratio_bN_b1"] = rN / r1
        rec["ratio_label"] = f"b{batches[-1]}/b{batches[0]}"
        rec["ok"] = True
        print(f"[sweep] OK {rec['ratio_label']} ratio = {rec['ratio_bN_b1']:.2f}x", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1800:]
        print(f"[sweep] FAILED {rec['error']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
