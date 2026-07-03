# E28-H101 measurement 3 (tier3): e2e bs=1 decode Qwen2.5-0.5B-Instruct, int4 via
# the locally-built vLLM Marlin W4A16 kernel wired into a minimal Int4 Linear.
# Methodology mirrors e2e_int4.py (E07 anchors: bf16 eager 50.2 tok/s, compiled 95, PRO 4000).
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig

sys.path.insert(0, "/home/lab/workspace/test-gpu/e28")


class MarlinLinear(nn.Module):
    """Minimal Int4 linear backed by the locally-built vLLM Marlin (GPTQ uint4b8) kernel."""

    def __init__(self, lin: nn.Linear, group_size=128):
        super().__init__()
        from marlin_helpers import marlin_quantize, marlin_workspace

        w = lin.weight.data.to(torch.bfloat16)  # [N, K]
        N, K = w.shape
        gs = group_size if K % group_size == 0 else K
        _, q_w, s = marlin_quantize(w.t().contiguous(), gs)
        self.register_buffer("q_w", q_w)
        self.register_buffer("s", s)
        self.register_buffer(
            "workspace", marlin_workspace(N, w.device), persistent=False
        )
        self.K, self.N = K, N
        self.bias = None
        if lin.bias is not None:
            self.bias = nn.Parameter(lin.bias.data.to(torch.bfloat16))

    def forward(self, x):
        from marlin_helpers import marlin_gemm

        orig_shape = x.shape
        x2 = x.reshape(-1, self.K).to(torch.bfloat16)
        y = marlin_gemm(x2, self.q_w, self.s, self.workspace, self.K, self.N)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig_shape[:-1], self.N)


def quantize_marlin_(model):
    torch.ops.load_library("/home/lab/workspace/test-gpu/e28/build_tier3/marlin_sm120.so")
    n_replaced = 0
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and "lm_head" not in child_name:
                setattr(mod, child_name, MarlinLinear(child))
                n_replaced += 1
    return n_replaced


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
    return (time.time() - t) / steps * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"

    rec = {"model": model_name, "method": "marlin_int4", "compile": "none", "batch": 1,
           "prompt_len": a.prompt_len, "gen_len": a.gen_len, "ok": False}
    try:
        rec["device"] = torch.cuda.get_device_name(0)
        print(f"[e2e-marlin] {rec['device']} | marlin_int4", flush=True)
        vocab = AutoConfig.from_pretrained(model_name).vocab_size
        torch.manual_seed(0)
        ids = torch.randint(0, vocab, (1, a.prompt_len), device="cuda:0")

        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16).to("cuda:0").eval()
        n = quantize_marlin_(model)
        print(f"[e2e-marlin] replaced {n} Linear layers with MarlinLinear", flush=True)
        rec["mem_after_load_mib"] = torch.cuda.memory_allocated() // 1024 // 1024

        for _ in range(3):
            cache, first, _ = prefill(model, ids)
            decode(model, first, cache, 8)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

        pf = sum(prefill(model, ids)[2] for _ in range(5)) / 5
        cache, first, _ = prefill(model, ids)
        step_ms = decode(model, first, cache, a.gen_len)

        rec.update({
            "prefill_ms": pf,
            "decode_ms_per_step": step_ms,
            "decode_tok_s": 1 / (step_ms / 1000),
            "peak_vram_mib": torch.cuda.max_memory_allocated() // 1024 // 1024,
            "n_marlin_linears": n,
            "ok": True,
        })
        print(f"[e2e-marlin] OK decode {step_ms:.2f}ms/step = {rec['decode_tok_s']:.1f} tok/s "
              f"| peak {rec['peak_vram_mib']}MiB", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-2000:]
        print(f"[e2e-marlin] FAILED {rec['error']}", flush=True)
        print(rec["trace"], flush=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
