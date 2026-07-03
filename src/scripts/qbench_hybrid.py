"""E27-H99 hybrid per-block-type encoder quant worker. One process = one config.

Throughput matches the E19-H72 qbench_alt.py harness (random inputs, median_ms,
compiled forward) so tok/s is comparable to the recorded PRO 4000 anchors.
Fidelity matches qbench_worker.py (real 8 chunks, mean-pool, L2-norm fingerprint):
each run builds a fresh bf16 reference in-process and reports cosine vs it.

Methods:
  bf16        - no quant (throughput + fidelity sanity; cosine == 1.0)
  int8dyn     - full Int8DynamicActivationInt8WeightConfig (in-session baseline)
  nvfp4-full  - full NVFP4DynamicActivationNVFP4WeightConfig (re-baseline 0.8907)
  hybrid      - NVFP4 on mlp.Wi/mlp.Wo, int8-dyn on attn.Wqkv/attn.Wo (main arm)
  mlp-only    - NVFP4 on mlp.Wi/mlp.Wo, attention projections left bf16 (isolation)
"""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, AutoConfig

IS_MLP  = lambda fqn: fqn.endswith("mlp.Wi") or fqn.endswith("mlp.Wo")
IS_ATTN = lambda fqn: fqn.endswith("attn.Wqkv") or fqn.endswith("attn.Wo")


def load_bf16(model_name, attn):
    cfg = AutoConfig.from_pretrained(model_name)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    m = AutoModel.from_pretrained(model_name, config=cfg, torch_dtype=torch.bfloat16,
                                  attn_implementation=attn).to("cuda:0").eval()
    return m


def apply_quant(m, method):
    from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig
    from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig
    nvfp4 = NVFP4DynamicActivationNVFP4WeightConfig
    int8  = Int8DynamicActivationInt8WeightConfig
    if method == "int8dyn":
        quantize_(m, int8(), filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear))
    elif method == "nvfp4-full":
        quantize_(m, nvfp4(), filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear))
    elif method == "hybrid":
        quantize_(m, nvfp4(), filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear) and IS_MLP(fqn))
        quantize_(m, int8(),  filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear) and IS_ATTN(fqn))
    elif method == "mlp-only":
        quantize_(m, nvfp4(), filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear) and IS_MLP(fqn))
    elif method == "bf16":
        pass
    else:
        raise ValueError(f"unknown method {method}")
    return m


def fingerprint(model, model_name, chunks_path):
    tok = AutoTokenizer.from_pretrained(model_name)
    chunks = json.loads(open(chunks_path).read())[:8]
    enc = tok(chunks, return_tensors="pt", padding="max_length", truncation=True, max_length=256)
    enc = {k: v.to("cuda:0") for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc).last_hidden_state.float()
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
    return F.normalize(pooled, dim=-1)              # [8, H]


def bench(model, a):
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
    return {"median_ms": ms, "tok_s": a.batch * a.seq / ms * 1000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--compile", default="default")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"model": a.model, "method": a.method, "compile": a.compile, "attn": a.attn,
           "batch": a.batch, "seq": a.seq, "ok": False}
    try:
        rec["device"] = torch.cuda.get_device_name(0)
        maj, mn = torch.cuda.get_device_capability(0); rec["compute_cap"] = f"{maj}.{mn}"
        print(f"[hybrid] {rec['device']} cc{rec['compute_cap']} | {a.model} {a.method} "
              f"compile={a.compile} attn={a.attn} b{a.batch} s{a.seq}", flush=True)

        # bf16 reference fingerprint (fresh model, discarded)
        ref_model = load_bf16(a.model, a.attn)
        ref_fp = fingerprint(ref_model, a.model, a.chunks)
        del ref_model; torch.cuda.empty_cache()

        # target model: load bf16, apply the method's quant, fingerprint before compile
        model = load_bf16(a.model, a.attn)
        apply_quant(model, a.method)
        rec["mem_after_load_mib"] = torch.cuda.memory_allocated() // 1024 // 1024
        q_fp = fingerprint(model, a.model, a.chunks)
        cos = F.cosine_similarity(ref_fp, q_fp, dim=-1)     # [8]
        rec["cosine_mean"] = cos.mean().item()
        rec["cosine_min"]  = cos.min().item()
        rec["cosine_per_chunk"] = [round(x, 4) for x in cos.tolist()]

        rec.update(bench(model, a))
        rec["ok"] = True
        print(f"[hybrid] OK {rec['tok_s']:,.0f} tok/s ({rec['median_ms']:.2f} ms) | "
              f"cosine mean {rec['cosine_mean']:.4f} min {rec['cosine_min']:.4f}", flush=True)
    except Exception as ex:
        rec["error"] = f"{type(ex).__name__}: {ex}"
        rec["trace"] = traceback.format_exc()[-1500:]
        print(f"[hybrid] FAILED {rec['error']}", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
