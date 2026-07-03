# E28-H101 measurement 3: e2e bs=1 decode Qwen2.5-0.5B-Instruct, int4 (tinygemm tile_packed_to_4d)
# Methodology mirrors qbench_decoder.py (E07 anchors: bf16 eager 50.2 tok/s, compiled 95, PRO 4000)
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForCausalLM, AutoConfig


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
    ap.add_argument("--method", required=True)  # bf16 | int4tile
    ap.add_argument("--compile", default="none")
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"

    rec = {"model": model_name, "method": a.method, "compile": a.compile, "batch": 1,
           "prompt_len": a.prompt_len, "gen_len": a.gen_len, "ok": False}
    try:
        rec["device"] = torch.cuda.get_device_name(0)
        print(f"[e2e] {rec['device']} | {a.method} compile={a.compile}", flush=True)
        vocab = AutoConfig.from_pretrained(model_name).vocab_size
        torch.manual_seed(0)
        ids = torch.randint(0, vocab, (1, a.prompt_len), device="cuda:0")

        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16).to("cuda:0").eval()
        if a.method == "int4tile":
            from torchao.quantization import Int4WeightOnlyConfig, quantize_
            def filt(mod, name):
                return isinstance(mod, torch.nn.Linear) and "lm_head" not in name
            quantize_(model, Int4WeightOnlyConfig(
                group_size=128, int4_packing_format="tile_packed_to_4d"), filter_fn=filt)
        rec["mem_after_load_mib"] = torch.cuda.memory_allocated() // 1024 // 1024
        if a.compile != "none":
            model = torch.compile(model, mode=None if a.compile == "default" else a.compile)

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
            "ok": True,
        })
        print(f"[e2e] OK decode {step_ms:.2f}ms/step = {rec['decode_tok_s']:.1f} tok/s "
              f"| peak {rec['peak_vram_mib']}MiB", flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-1200:]
        print(f"[e2e] FAILED {rec['error']}", flush=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
