"""Alternative-stack quant benchmark worker (E12): gemlite Triton uintx kernels and
bitsandbytes, for both encoder throughput and decoder generation. One process = one
config (subprocess isolation, same convention as qbench_worker.py / qbench_decoder.py)."""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, AutoConfig


def build(model_name, method, kind):
    kwargs = {}
    if method == "bnb-int8":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif method == "bnb-nf4":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    cls = AutoModelForCausalLM if kind == "decoder" else AutoModel
    cfg = AutoConfig.from_pretrained(model_name)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False                         # ModernBERT compile-hang guard
    # gemlite Triton GEMM dequantizes weights to fp16 - bf16 activations raise
    # "Both operands must be same dtype" in tl.dot, so gem-* methods load fp16
    dtype = torch.float16 if method.startswith("gem") else torch.bfloat16
    m = cls.from_pretrained(model_name, config=cfg, torch_dtype=dtype,
                            device_map="cuda:0" if method.startswith("bnb") else None, **kwargs)
    if not method.startswith("bnb"):
        m = m.to("cuda:0")
    m = m.eval()
    if method in ("bf16", "bnb-int8", "bnb-nf4"):
        return m
    from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig
    from torchao.prototype.quantization.quant_api import (
        UIntxWeightOnlyConfig, Int8DynamicActivationUIntxWeightConfig)
    from torchao.prototype.mx_formats import (
        MXDynamicActivationMXWeightConfig, NVFP4DynamicActivationNVFP4WeightConfig,
        NVFP4WeightOnlyConfig)
    ao = {
        "gem-int4w": lambda: UIntxWeightOnlyConfig(bit_width=4, group_size=128),
        "gem-int8w": lambda: UIntxWeightOnlyConfig(bit_width=8, group_size=None),
        "gem-int4a8": lambda: Int8DynamicActivationUIntxWeightConfig(bit_width=4, group_size=128),
        "ao-int8dyn": lambda: Int8DynamicActivationInt8WeightConfig(),
        "ao-mxfp8": lambda: MXDynamicActivationMXWeightConfig(),
        "ao-nvfp4": lambda: NVFP4DynamicActivationNVFP4WeightConfig(),
        "ao-nvfp4w": lambda: NVFP4WeightOnlyConfig(),
    }[method]
    quantize_(m, ao())
    return m


def bench_encoder(model, a, rec):
    torch.manual_seed(0)
    ids = torch.randint(100, 5000, (a.batch, a.seq), device="cuda:0")
    mask = torch.ones_like(ids)
    fn = lambda: model(input_ids=ids, attention_mask=mask).last_hidden_state
    if a.compile != "none":
        model.forward = torch.compile(model.forward, mode=None if a.compile == "default" else a.compile)
    with torch.no_grad():
        for _ in range(8):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        times = []
        for _ in range(20):
            s.record(); fn(); e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
    ms = sorted(times)[len(times) // 2]
    rec.update({"median_ms": ms, "tok_s": a.batch * a.seq / ms * 1000, "ok": True})
    print(f"[alt] OK {rec['tok_s']:,.0f} tok/s ({ms:.2f} ms)", flush=True)


def bench_decoder(model, a, rec):
    vocab = model.config.vocab_size
    torch.manual_seed(0)
    ids = torch.randint(0, vocab, (a.batch, a.prompt_len), device="cuda:0")
    if a.compile != "none":
        model.forward = torch.compile(model.forward, mode=None if a.compile == "default" else a.compile)

    def gen(n):
        torch.cuda.synchronize(); t = time.time()
        model.generate(ids, max_new_tokens=n, do_sample=False, use_cache=True,
                       pad_token_id=0)
        torch.cuda.synchronize()
        return time.time() - t

    for _ in range(2):
        gen(a.gen_len)
    ttft = min(gen(1) for _ in range(3))
    full = min(gen(a.gen_len) for _ in range(3))
    dec = max(full - ttft, 1e-6)
    rec.update({"ttft_ms": ttft * 1000,
                "decode_ms_per_step": dec / (a.gen_len - 1) * 1000,
                "decode_tok_s": a.batch * (a.gen_len - 1) / dec, "ok": True})
    print(f"[alt] OK TTFT {ttft*1000:.2f}ms | decode {rec['decode_tok_s']:,.1f} tok/s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", choices=["encoder", "decoder"], required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--compile", default="none")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"model": a.model, "kind": a.kind, "method": a.method, "compile": a.compile,
           "batch": a.batch, "seq": a.seq, "prompt_len": a.prompt_len, "gen_len": a.gen_len,
           "ok": False}
    try:
        rec["device"] = torch.cuda.get_device_name(0)
        maj, mn = torch.cuda.get_device_capability(0); rec["compute_cap"] = f"{maj}.{mn}"
        print(f"[alt] {rec['device']} | {a.model} {a.kind} {a.method} compile={a.compile} b{a.batch}",
              flush=True)
        model = build(a.model, a.method, a.kind)
        rec["mem_after_load_mib"] = torch.cuda.memory_allocated() // 1024 // 1024
        (bench_encoder if a.kind == "encoder" else bench_decoder)(model, a, rec)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1200:]
        print(f"[alt] FAILED {rec['error']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
