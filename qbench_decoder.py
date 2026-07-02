"""Decoder (causal-LM) generation benchmark. Separates prefill (compute-bound) from
autoregressive decode (memory-bound, bs=1) - the regime where weight-only quant should win,
inverting the encoder result. One config, one pinned GPU, isolated subprocess."""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig


def build(model_name, method):
    dtype = {"fp16": torch.float16, "fp32": torch.float32}.get(method, torch.bfloat16)
    m = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to("cuda:0").eval()
    if method in ("bf16", "fp16", "fp32"):
        return m
    from torchao.quantization import (
        quantize_, Int8WeightOnlyConfig, Int8DynamicActivationInt8WeightConfig,
        Int4WeightOnlyConfig, Float8WeightOnlyConfig, Float8DynamicActivationFloat8WeightConfig,
    )
    ao = {"ao-int8w": Int8WeightOnlyConfig, "ao-int8dyn": Int8DynamicActivationInt8WeightConfig,
          "ao-int4w": Int4WeightOnlyConfig, "ao-fp8w": Float8WeightOnlyConfig,
          "ao-fp8dyn": Float8DynamicActivationFloat8WeightConfig}[method]
    quantize_(m, ao())
    return m


@torch.no_grad()
def prefill(model, ids):
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    out = model(input_ids=ids, use_cache=True)
    ev1.record(); torch.cuda.synchronize()
    return out.past_key_values, out.logits[:, -1:].argmax(-1), ev0.elapsed_time(ev1)


@torch.no_grad()
def decode(model, first_tok, cache, steps):
    tok = first_tok
    torch.cuda.synchronize(); t = time.time()
    for _ in range(steps):
        out = model(input_ids=tok, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        tok = out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    return (time.time() - t) / steps * 1000     # ms per decode step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--compile", default="none")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"model": a.model, "method": a.method, "compile": a.compile, "batch": a.batch,
           "prompt_len": a.prompt_len, "gen_len": a.gen_len, "kind": "decoder", "ok": False}
    try:
        rec["device"] = torch.cuda.get_device_name(0)
        maj, mn = torch.cuda.get_device_capability(0); rec["compute_cap"] = f"{maj}.{mn}"
        print(f"[dec] {rec['device']} | {a.model} {a.method} compile={a.compile} b{a.batch} "
              f"P{a.prompt_len} G{a.gen_len}", flush=True)

        tok = AutoTokenizer.from_pretrained(a.model)
        vocab = AutoConfig.from_pretrained(a.model).vocab_size
        torch.manual_seed(0)
        ids = torch.randint(0, vocab, (a.batch, a.prompt_len), device="cuda:0")

        model = build(a.model, a.method)
        rec["mem_after_load_mib"] = torch.cuda.memory_allocated() // 1024 // 1024
        if a.compile != "none":
            model = torch.compile(model, mode=None if a.compile == "default" else a.compile)

        # warmup (triggers compile if any)
        for _ in range(2):
            cache, first, _ = prefill(model, ids)
            decode(model, first, cache, 4)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

        # timed: prefill x5, decode over gen_len
        pf = sum(prefill(model, ids)[2] for _ in range(5)) / 5
        cache, first, _ = prefill(model, ids)
        step_ms = decode(model, first, cache, a.gen_len)

        rec.update({
            "prefill_ms": pf,
            "prefill_tok_s": a.batch * a.prompt_len / (pf / 1000),
            "decode_ms_per_step": step_ms,
            "decode_tok_s": a.batch / (step_ms / 1000),
            "peak_vram_mib": torch.cuda.max_memory_allocated() // 1024 // 1024,
            "ok": True,
        })
        print(f"[dec] OK prefill {pf:.2f}ms | decode {step_ms:.2f}ms/step "
              f"= {rec['decode_tok_s']:,.1f} tok/s | peak {rec['peak_vram_mib']}MiB", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1200:]
        print(f"[dec] FAILED {rec['error']}", flush=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
