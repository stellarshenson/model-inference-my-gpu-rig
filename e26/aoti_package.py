"""E26-H94: package the int8-dynamic+sdpa mmBERT encoder into an AOTInductor .pt2.

Builds mmBERT-base bf16 + sdpa, quantizes int8-dynamic (torchao), wraps to return
last_hidden_state, exports at fixed b32 s256, and aoti_compile_and_package to a .pt2.
Fallback arm (--method bf16) packages bf16+sdpa if torchao op serialization fails.
"""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoConfig, AutoModel


class Wrap(torch.nn.Module):
    """Return the last_hidden_state tensor so export sees a tensor output (not a dataclass)."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def build(model_name, method):
    cfg = AutoConfig.from_pretrained(model_name)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    m = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16,
                                  config=cfg, attn_implementation="sdpa").to("cuda:0").eval()
    if method == "ao-int8dyn":
        from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig
        quantize_(m, Int8DynamicActivationInt8WeightConfig())
    elif method != "bf16":
        raise ValueError(f"unsupported method {method}")
    return Wrap(m).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="jhu-clsp/mmBERT-base")
    ap.add_argument("--method", default="ao-int8dyn")   # ao-int8dyn | bf16 (fallback)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--pkg", required=True)             # output .pt2 path
    ap.add_argument("--out", required=True)             # result json
    a = ap.parse_args()

    rec = {"phase": "package", "model": a.model, "method": a.method,
           "batch": a.batch, "seq": a.seq, "pkg": a.pkg, "ok": False}
    try:
        dev = torch.cuda.get_device_name(0)
        maj, mn = torch.cuda.get_device_capability(0)
        rec["device"], rec["compute_cap"] = dev, f"{maj}.{mn}"
        print(f"[pkg] {dev} cc{maj}.{mn} | {a.model} {a.method} b{a.batch} s{a.seq}", flush=True)

        model = build(a.model, a.method)
        ids = torch.randint(100, 5000, (a.batch, a.seq), dtype=torch.long, device="cuda:0")
        mask = torch.ones((a.batch, a.seq), dtype=torch.long, device="cuda:0")

        t0 = time.time()
        with torch.no_grad():
            ep = torch.export.export(model, (ids, mask))
            rec["export_s"] = round(time.time() - t0, 2)
            print(f"[pkg] exported in {rec['export_s']}s", flush=True)
            t1 = time.time()
            path = torch._inductor.aoti_compile_and_package(ep, package_path=a.pkg)
            rec["compile_package_s"] = round(time.time() - t1, 2)
        rec["build_total_s"] = round(time.time() - t0, 2)
        rec["pkg_path"] = path
        rec["pkg_size_mib"] = os.path.getsize(path) // 1024 // 1024
        rec["ok"] = True
        print(f"[pkg] OK packaged -> {path} ({rec['pkg_size_mib']} MiB) "
              f"export {rec['export_s']}s compile+pkg {rec['compile_package_s']}s", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-2500:]
        print(f"[pkg] FAILED {rec['error']}", flush=True)

    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
