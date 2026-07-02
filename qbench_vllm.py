"""vLLM benchmark worker (E12): decode latency (bs=1) + continuous-batching throughput
for one model+quantization per process. Run with the vLLM venv python
(~/venvs/vllm/bin/python), pin GPU via CUDA_VISIBLE_DEVICES."""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quantization", default=None)        # fp8 | None (ckpt-embedded for GPTQ/AWQ)
    ap.add_argument("--label", required=True)
    ap.add_argument("--task", default="generate")          # generate | embed
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--n-prompts", type=int, default=64)   # throughput run size
    ap.add_argument("--gpu-mem", type=float, default=0.80)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"model": a.model, "quantization": a.quantization, "label": a.label, "task": a.task,
           "prompt_len": a.prompt_len, "gen_len": a.gen_len, "n_prompts": a.n_prompts,
           "kind": "vllm", "ok": False}
    try:
        import torch
        from vllm import LLM, SamplingParams
        rec["device"] = torch.cuda.get_device_name(0)
        maj, mn = torch.cuda.get_device_capability(0); rec["compute_cap"] = f"{maj}.{mn}"
        print(f"[vllm] {rec['device']} | {a.model} quant={a.quantization} task={a.task}", flush=True)

        kwargs = dict(model=a.model, gpu_memory_utilization=a.gpu_mem, dtype="bfloat16",
                      enforce_eager=False, disable_log_stats=True)
        if a.quantization:
            kwargs["quantization"] = a.quantization
        if a.task == "embed":
            kwargs["runner"] = "pooling"
        t0 = time.time()
        llm = LLM(**kwargs)
        rec["engine_init_s"] = time.time() - t0

        tok = llm.get_tokenizer()
        base = "the quick brown fox jumps over the lazy dog " * (a.prompt_len // 9 + 1)
        ids = tok(base)["input_ids"][: a.prompt_len]
        prompt = tok.decode(ids)

        if a.task == "embed":
            texts = [prompt] * a.n_prompts
            llm.embed(texts[:4])                                        # warmup
            t = time.time()
            outs = llm.embed(texts)
            dt = time.time() - t
            ntok = sum(len(o.prompt_token_ids) for o in outs)
            rec.update({"embed_tok_s": ntok / dt, "embed_s": dt, "n_tokens": ntok, "ok": True})
            print(f"[vllm] OK embed {rec['embed_tok_s']:,.0f} tok/s", flush=True)
        else:
            sp = SamplingParams(max_tokens=a.gen_len, ignore_eos=True, temperature=0)
            llm.generate([prompt], sp)                                  # warmup
            # bs=1 decode latency
            lat = []
            for _ in range(3):
                t = time.time(); llm.generate([prompt], sp); lat.append(time.time() - t)
            bs1 = min(lat)
            rec["bs1_total_s"] = bs1
            rec["bs1_decode_tok_s"] = a.gen_len / bs1
            # continuous-batching throughput
            prompts = [prompt] * a.n_prompts
            t = time.time()
            outs = llm.generate(prompts, sp)
            dt = time.time() - t
            gen_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
            rec.update({"batch_gen_tok_s": gen_tokens / dt, "batch_s": dt,
                        "gen_tokens": gen_tokens, "ok": True})
            print(f"[vllm] OK bs1 {rec['bs1_decode_tok_s']:,.1f} tok/s | "
                  f"batch{a.n_prompts} {rec['batch_gen_tok_s']:,.1f} tok/s", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1500:]
        print(f"[vllm] FAILED {rec['error']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
