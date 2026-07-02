"""SageAttention encoder benchmark (E20): int8 QK^T attention as the last unquantized
component. Patches F.scaled_dot_product_attention with sageattn (v1 Triton, no mask
support - exact for full-attention models at fixed all-ones mask, approximate for
ModernBERT's sliding-window layers; the fidelity cosine decides admissibility).
One process = one (model, method, sage) config."""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig

ORIG_SDPA = F.scaled_dot_product_attention


def make_sage_sdpa():
    from sageattention import sageattn

    def sage_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        # sageattn: no mask arg; head_dim must be 64/96/128; fall back otherwise
        if q.dtype in (torch.float16, torch.bfloat16) and q.shape[-1] in (64, 96, 128) and dropout_p == 0.0:
            return sageattn(q, k, v, is_causal=is_causal)
        return ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                         is_causal=is_causal, scale=scale, **kw)
    return sage_sdpa


def build(model_name, method, attn):
    cfg = AutoConfig.from_pretrained(model_name)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    m = AutoModel.from_pretrained(model_name, config=cfg, torch_dtype=torch.bfloat16,
                                  attn_implementation=attn).to("cuda:0").eval()
    if method == "bf16":
        return m
    from torchao.quantization import (
        quantize_, Int8DynamicActivationInt8WeightConfig, Float8DynamicActivationFloat8WeightConfig)
    from torchao.prototype.mx_formats import (
        MXDynamicActivationMXWeightConfig, NVFP4DynamicActivationNVFP4WeightConfig)
    ao = {"ao-int8dyn": Int8DynamicActivationInt8WeightConfig,
          "ao-fp8dyn": Float8DynamicActivationFloat8WeightConfig,
          "ao-mxfp8": MXDynamicActivationMXWeightConfig,
          "ao-nvfp4": NVFP4DynamicActivationNVFP4WeightConfig}[method]
    quantize_(m, ao())
    return m


@torch.no_grad()
def fingerprint(model, ids, mask):
    hs = model(input_ids=ids, attention_mask=mask).last_hidden_state
    emb = (hs * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    return torch.nn.functional.normalize(emb.float(), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True)             # bf16 | ao-int8dyn | ao-fp8dyn
    ap.add_argument("--sage", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"model": a.model, "method": a.method, "sage": a.sage, "batch": a.batch,
           "seq": a.seq, "kind": "sage-encoder", "ok": False}
    try:
        rec["device"] = torch.cuda.get_device_name(0)
        print(f"[sage] {rec['device']} | {a.model} {a.method} sage={a.sage}", flush=True)
        torch.manual_seed(0)
        ids = torch.randint(100, 5000, (a.batch, a.seq), device="cuda:0")
        mask = torch.ones_like(ids)

        # reference fingerprint: plain bf16, stock sdpa, eager
        ref = build(a.model, "bf16", "sdpa")
        ref_emb = fingerprint(ref, ids, mask)
        del ref; torch.cuda.empty_cache()

        if a.sage:
            F.scaled_dot_product_attention = make_sage_sdpa()
        model = build(a.model, a.method, "sdpa")
        rec["cosine_vs_bf16"] = float((fingerprint(model, ids, mask) * ref_emb).sum(-1).mean())

        model.forward = torch.compile(model.forward)
        fn = lambda: model(input_ids=ids, attention_mask=mask).last_hidden_state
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
        print(f"[sage] OK {rec['tok_s']:,.0f} tok/s ({ms:.2f} ms) cosine {rec['cosine_vs_bf16']:.4f}",
              flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"; rec["trace"] = traceback.format_exc()[-1200:]
        print(f"[sage] FAILED {rec['error']}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
