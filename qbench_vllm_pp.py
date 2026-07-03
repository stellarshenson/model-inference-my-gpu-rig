"""vLLM pipeline-parallel benchmark worker (E23-H78): decode latency (bs=1) + continuous-batching
throughput for one model at pipeline_parallel_size=N with an uneven VLLM_PP_LAYER_PARTITION.
Mirrors qbench_vllm.py/qbench_vllm_tp.py's measurement basis exactly (warmup, min-of-3 bs=1,
one continuous-batching throughput pass per batch size) so numbers are comparable to the solo
72B anchors (E16-H48 bs=1 19.2, b16 275). Run with the vLLM venv python (~/venvs/vllm/bin/python),
pin GPUs via CUDA_VISIBLE_DEVICES (P6 first: 1,0); export VLLM_PP_LAYER_PARTITION plus the WSL2
NCCL fixes (NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0) before launch."""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quantization", default=None)        # fp8 | None (ckpt-embedded)
    ap.add_argument("--label", required=True)
    ap.add_argument("--pp", type=int, default=2)           # pipeline_parallel_size
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--batches", default="16,32,64")       # throughput batch sizes to sweep
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    batches = [int(b) for b in a.batches.split(",")]
    rec = {"model": a.model, "quantization": a.quantization, "label": a.label, "task": "generate",
           "pipeline_parallel_size": a.pp, "pp_layer_partition": os.environ.get("VLLM_PP_LAYER_PARTITION"),
           "prompt_len": a.prompt_len, "gen_len": a.gen_len, "batches": batches,
           "gpu_mem": a.gpu_mem, "kind": "vllm-pp", "ok": False}
    try:
        import torch
        from vllm import LLM, SamplingParams
        rec["device"] = torch.cuda.get_device_name(0)
        rec["n_visible_gpus"] = torch.cuda.device_count()
        maj, mn = torch.cuda.get_device_capability(0); rec["compute_cap"] = f"{maj}.{mn}"
        print(f"[vllm-pp] {rec['n_visible_gpus']} GPUs, rank0={rec['device']} | "
              f"{a.model} quant={a.quantization} pp={a.pp} partition={rec['pp_layer_partition']}", flush=True)

        kwargs = dict(model=a.model, pipeline_parallel_size=a.pp,
                      gpu_memory_utilization=a.gpu_mem, dtype="bfloat16",
                      enforce_eager=False, disable_log_stats=True)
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
        llm.generate([prompt], sp)                                  # warmup
        # bs=1 decode latency
        lat = []
        for _ in range(3):
            t = time.time(); llm.generate([prompt], sp); lat.append(time.time() - t)
        bs1 = min(lat)
        rec["bs1_total_s"] = bs1
        rec["bs1_decode_tok_s"] = a.gen_len / bs1
        print(f"[vllm-pp] bs1 {rec['bs1_decode_tok_s']:,.1f} tok/s", flush=True)
        # continuous-batching throughput per batch size (aggregate total-token basis)
        rec["throughput"] = {}
        for nb in batches:
            prompts = [prompt] * nb
            t = time.time()
            outs = llm.generate(prompts, sp)
            dt = time.time() - t
            gen_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
            agg = gen_tokens / dt
            rec["throughput"][str(nb)] = {"batch_gen_tok_s": agg, "batch_s": dt, "gen_tokens": gen_tokens}
            print(f"[vllm-pp] b{nb} {agg:,.1f} tok/s aggregate ({gen_tokens} tok / {dt:.2f}s)", flush=True)
        rec["ok"] = True
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1500:]
        print(f"[vllm-pp] FAILED {rec['error']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
