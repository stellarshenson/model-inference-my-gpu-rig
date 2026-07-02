"""Static-cache + compiled decode benchmark - the HF-recommended fast decode path.
Tests whether a fused low-bit kernel finally wins memory-bound bs=1 decode once the
KV cache is static and forward is compiled (the piece the E07 dynamic-cache loop lacked)."""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForCausalLM, AutoConfig


def build(model_name, method):
    dtype = {"fp16": torch.float16}.get(method, torch.bfloat16)
    m = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to("cuda:0").eval()
    if method in ("bf16", "fp16"):
        return m
    from torchao.quantization import (
        quantize_, Int8WeightOnlyConfig, Int8DynamicActivationInt8WeightConfig,
        Float8WeightOnlyConfig, Float8DynamicActivationFloat8WeightConfig,
    )
    ao = {"ao-int8w": Int8WeightOnlyConfig, "ao-int8dyn": Int8DynamicActivationInt8WeightConfig,
          "ao-fp8w": Float8WeightOnlyConfig, "ao-fp8dyn": Float8DynamicActivationFloat8WeightConfig}[method]
    quantize_(m, ao())
    return m


def gen_time(model, ids, new_tokens):
    torch.cuda.synchronize(); t = time.time()
    model.generate(ids, max_new_tokens=new_tokens, do_sample=False,
                   cache_implementation="static", use_cache=True)
    torch.cuda.synchronize()
    return time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--compile", default="reduce-overhead")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"model": a.model, "method": a.method, "compile": a.compile, "batch": a.batch,
           "prompt_len": a.prompt_len, "gen_len": a.gen_len, "kind": "decode-static", "ok": False}
    try:
        rec["device"] = torch.cuda.get_device_name(0)
        maj, mn = torch.cuda.get_device_capability(0); rec["compute_cap"] = f"{maj}.{mn}"
        print(f"[stat] {rec['device']} | {a.model} {a.method} compile={a.compile} b{a.batch}", flush=True)

        vocab = AutoConfig.from_pretrained(a.model).vocab_size
        torch.manual_seed(0)
        ids = torch.randint(0, vocab, (a.batch, a.prompt_len), device="cuda:0")

        model = build(a.model, a.method)
        rec["mem_after_load_mib"] = torch.cuda.memory_allocated() // 1024 // 1024
        model.generation_config.cache_implementation = "static"
        if a.compile != "none":
            model.forward = torch.compile(model.forward, mode=None if a.compile == "default" else a.compile,
                                          fullgraph=True)
        # warmup: two full generates trigger compile + graph capture
        for _ in range(2):
            gen_time(model, ids, a.gen_len)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

        # TTFT (prefill) = generate 1 token; full = generate gen_len; decode = difference
        ttft = min(gen_time(model, ids, 1) for _ in range(3))
        full = min(gen_time(model, ids, a.gen_len) for _ in range(3))
        decode_s = max(full - ttft, 1e-6)
        rec.update({
            "ttft_ms": ttft * 1000,
            "decode_ms_per_step": decode_s / (a.gen_len - 1) * 1000,
            "decode_tok_s": a.batch * (a.gen_len - 1) / decode_s,
            "peak_vram_mib": torch.cuda.max_memory_allocated() // 1024 // 1024,
            "ok": True,
        })
        print(f"[stat] OK TTFT {ttft*1000:.2f}ms | decode {rec['decode_tok_s']:,.1f} tok/s "
              f"({rec['decode_ms_per_step']:.2f} ms/step) | peak {rec['peak_vram_mib']}MiB", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1200:]
        print(f"[stat] FAILED {rec['error']}", flush=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
