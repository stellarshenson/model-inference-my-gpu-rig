"""E26-H95: block-sparse sliding-window flex_attention for ModernBERT (mmBERT-base) at s1024.

Patches a flex_attention implementation into transformers' MODERNBERT_ATTENTION_FUNCTION.
Local layers (layer_id % global_attn_every_n_layers != 0) get a sliding-window BlockMask
(window = local_attention//2 each side); global layers get a padding-only BlockMask. Both
BlockMasks are built ONCE in eager from the fixed benchmark input's padding pattern and
stashed per-attention-module, so create_block_mask never runs under torch.compile.

Same timing as qbench_worker.bench (CUDA events, warmup + timed passes). Records tok/s and a
fidelity cosine of the flex fingerprint vs a fresh in-process sdpa reference (the full/sliding
attention the block-sparse mask must reproduce).

Runs ONE config. Parent pins CUDA_VISIBLE_DEVICES=1 (PRO 6000) before torch imports.
"""
import os, sys, json, time, argparse, traceback

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoTokenizer, AutoModel, AutoConfig
import transformers.models.modernbert.modeling_modernbert as mb
from transformers.integrations.flex_attention import compile_friendly_flex_attention
from torch.nn.attention.flex_attention import create_block_mask


def flex_attention_forward(module, qkv, attention_mask, sliding_window_mask, position_ids,
                           local_attention, bs, dim, position_embeddings, **_kwargs):
    """Mirror sdpa_attention_forward q/k/v/rotary, then flex_attention with a precreated
    block-sparse BlockMask stashed on the module as `_flex_bm`."""
    cos, sin = position_embeddings
    query, key, value = qkv.transpose(3, 1).unbind(dim=2)          # [bs, heads, seq, head_dim]
    query, key = mb.apply_rotary_pos_emb(query, key, cos, sin)
    attn_output = compile_friendly_flex_attention(
        query, key, value, block_mask=module._flex_bm, training=False,
    )
    attn_output = attn_output.transpose(1, 2).contiguous().view(bs, -1, dim)
    return (attn_output,)


def install_flex(model, cfg, attn_mask_2d, seq):
    """Patch flex into the attention registry, build the two BlockMasks from the fixed input's
    padding, and assign each attention module its layer-appropriate mask."""
    mb.MODERNBERT_ATTENTION_FUNCTION["flex_attention"] = flex_attention_forward
    for m in model.modules():
        if isinstance(m, mb.ModernBertAttention):
            m.config._attn_implementation = "flex_attention"
    model.config._attn_implementation = "flex_attention"

    kv_valid = attn_mask_2d.to("cuda:0").bool()                    # [bs, seq]  True = real token
    window = cfg.local_attention // 2                              # 64

    def pad_mod(b, h, q_idx, kv_idx):
        return kv_valid[b, kv_idx]

    def local_mod(b, h, q_idx, kv_idx):
        return kv_valid[b, kv_idx] & ((q_idx - kv_idx).abs() <= window)

    B = kv_valid.shape[0]
    bm_global = create_block_mask(pad_mod, B=B, H=None, Q_LEN=seq, KV_LEN=seq, device="cuda:0")
    bm_local = create_block_mask(local_mod, B=B, H=None, Q_LEN=seq, KV_LEN=seq, device="cuda:0")

    n_local = n_global = 0
    for m in model.modules():
        if isinstance(m, mb.ModernBertAttention):
            if m.local_attention != (-1, -1):
                m._flex_bm = bm_local
                n_local += 1
            else:
                m._flex_bm = bm_global
                n_global += 1
    print(f"[flex] window={window} local_layers={n_local} global_layers={n_global} "
          f"local_sparsity={bm_local.sparsity():.1f}% global_sparsity={bm_global.sparsity():.1f}%",
          flush=True)
    return n_local, n_global


def build_model(model_name, method, attn):
    cfg = AutoConfig.from_pretrained(model_name)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    m = AutoModel.from_pretrained(model_name, config=cfg, torch_dtype=torch.bfloat16,
                                  attn_implementation=("sdpa" if attn == "flex" else attn)).to("cuda:0").eval()
    if method == "ao-int8dyn":
        from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig
        quantize_(m, Int8DynamicActivationInt8WeightConfig())
    return m, cfg


def make_inputs(model_name, chunks_path, batch, seq):
    tok = AutoTokenizer.from_pretrained(model_name)
    chunks = json.loads(open(chunks_path).read())
    pool = (chunks * (batch // len(chunks) + 1))[:batch]
    enc = tok(pool, return_tensors="pt", padding="max_length", truncation=True, max_length=seq)
    return {k: v.to("cuda:0") for k, v in enc.items()}, enc["attention_mask"]


def fingerprint(model, model_name, chunks_path, seq):
    """Mean-pooled, L2-normed last_hidden_state on first 8 chunks (padded to seq)."""
    tok = AutoTokenizer.from_pretrained(model_name)
    chunks = json.loads(open(chunks_path).read())[:8]
    enc = tok(chunks, return_tensors="pt", padding="max_length", truncation=True, max_length=seq)
    enc = {k: v.to("cuda:0") for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc).last_hidden_state.float()
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
    return torch.nn.functional.normalize(pooled, dim=-1)


def bench(model, enc, warmup, passes):
    ids, mask = enc["input_ids"], enc["attention_mask"]
    with torch.no_grad():
        for _ in range(warmup):
            model(input_ids=ids, attention_mask=mask)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(passes)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(passes)]
        t_wall = time.time()
        for i in range(passes):
            starts[i].record()
            model(input_ids=ids, attention_mask=mask)
            ends[i].record()
        torch.cuda.synchronize()
        wall = time.time() - t_wall
    gpu_ms = sum(s.elapsed_time(e) for s, e in zip(starts, ends)) / passes
    wall_ms = wall / passes * 1000
    bs = ids.shape[0]
    return {
        "gpu_ms_per_batch": gpu_ms,
        "wall_ms_per_batch": wall_ms,
        "host_overhead_ms": wall_ms - gpu_ms,
        "tokens_per_s": bs * ids.shape[1] / (gpu_ms / 1000),
        "samples_per_s": bs / (gpu_ms / 1000),
        "peak_vram_mib": torch.cuda.max_memory_allocated() // 1024 // 1024,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="jhu-clsp/mmBERT-base")
    ap.add_argument("--method", default="bf16")        # bf16 | ao-int8dyn
    ap.add_argument("--attn", default="flex")          # flex | sdpa | eager
    ap.add_argument("--compile", default="default")    # none | default
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--chunks", default="results/chunks.json")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--passes", type=int, default=30)
    ap.add_argument("--fidelity", action="store_true")  # compute cosine vs sdpa reference
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rec = {"model": a.model, "method": a.method, "attn": a.attn, "compile": a.compile,
           "batch": a.batch, "seq": a.seq, "ok": False}
    try:
        dev = torch.cuda.get_device_name(0)
        maj, mn = torch.cuda.get_device_capability(0)
        rec["device"], rec["compute_cap"] = dev, f"{maj}.{mn}"
        print(f"[worker] {dev} cc{maj}.{mn} | {a.model} {a.method} attn={a.attn} "
              f"compile={a.compile} b{a.batch} s{a.seq}", flush=True)

        enc, mask2d = make_inputs(a.model, a.chunks, a.batch, a.seq)
        t0 = time.time()
        model, cfg = build_model(a.model, a.method, a.attn)
        if a.attn == "flex":
            rec["n_local"], rec["n_global"] = install_flex(model, cfg, mask2d, a.seq)
        rec["mem_after_load_mib"] = torch.cuda.memory_allocated() // 1024 // 1024

        # fidelity fingerprint BEFORE compile-wrap (flex needs per-input block masks;
        # fingerprint uses seq-padded 8 chunks, same seq, so block masks match batch=8 layout)
        fp = None
        if a.fidelity:
            # rebuild flex block masks for the 8-chunk / batch-8 fingerprint input
            if a.attn == "flex":
                tok = AutoTokenizer.from_pretrained(a.model)
                ch = json.loads(open(a.chunks).read())[:8]
                fenc = tok(ch, return_tensors="pt", padding="max_length", truncation=True, max_length=a.seq)
                install_flex(model, cfg, fenc["attention_mask"], a.seq)
            fp = fingerprint(model, a.model, a.chunks, a.seq).cpu()
            # restore benchmark-shaped block masks
            if a.attn == "flex":
                install_flex(model, cfg, mask2d, a.seq)

        if a.compile != "none":
            model = torch.compile(model, mode=(None if a.compile == "default" else a.compile))
        rec["load_s"] = time.time() - t0

        rec.update(bench(model, enc, a.warmup, a.passes))

        if a.fidelity and fp is not None:
            # fresh sdpa reference (bf16, full/sliding attention) as the fidelity anchor
            ref, _ = build_model(a.model, "bf16", "sdpa")
            ref_fp = fingerprint(ref, a.model, a.chunks, a.seq).cpu()
            cos = torch.nn.functional.cosine_similarity(fp, ref_fp, dim=-1)
            rec["fidelity_cosine_mean"] = cos.mean().item()
            rec["fidelity_cosine_min"] = cos.min().item()
            del ref

        rec["ok"] = True
        print(f"[worker] OK {rec['tokens_per_s']:,.0f} tok/s | gpu {rec['gpu_ms_per_batch']:.3f} ms "
              f"| host {rec['host_overhead_ms']:.2f} ms | peak {rec['peak_vram_mib']} MiB"
              + (f" | cos {rec.get('fidelity_cosine_mean', float('nan')):.4f}" if a.fidelity else ""),
              flush=True)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-2000:]
        print(f"[worker] FAILED {rec['error']}", flush=True)

    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
