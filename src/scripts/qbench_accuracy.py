"""Task-accuracy guardrail: does quantization preserve RETRIEVAL quality, not just embedding
cosine? Uses bge-m3 on the essay chunks - each chunk is a document, its first sentence a query -
and compares Recall@1 / MRR and top-1 agreement vs bf16 across quant methods, in one process."""
import os, sys, json, re, argparse

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModel, AutoTokenizer, AutoConfig

MODEL = sys.argv[1] if len(sys.argv) > 1 else "BAAI/bge-m3"
POOL = sys.argv[2] if len(sys.argv) > 2 else "cls"           # cls | mean
TAG = "bge" if "bge" in MODEL else ("mmbert" if "mmBERT" in MODEL else MODEL.split("/")[-1])
METHODS = ["bf16", "ao-int8dyn", "ao-fp8dyn", "ao-int8w"]


def build(method):
    cfg = AutoConfig.from_pretrained(MODEL)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False                        # ModernBERT compile-hang guard
    m = AutoModel.from_pretrained(MODEL, config=cfg, torch_dtype=torch.bfloat16).to("cuda:0").eval()
    if method == "bf16":
        return m
    from torchao.quantization import (
        quantize_, Int8WeightOnlyConfig, Int8DynamicActivationInt8WeightConfig,
        Float8DynamicActivationFloat8WeightConfig,
    )
    ao = {"ao-int8dyn": Int8DynamicActivationInt8WeightConfig,
          "ao-fp8dyn": Float8DynamicActivationFloat8WeightConfig,
          "ao-int8w": Int8WeightOnlyConfig}[method]
    quantize_(m, ao())
    return m


@torch.no_grad()
def embed(model, tok, texts, bs=16):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=512)
        enc = {k: v.to("cuda:0") for k, v in enc.items()}
        hs = model(**enc).last_hidden_state
        if POOL == "mean":
            msk = enc["attention_mask"].unsqueeze(-1).float()
            h = (hs * msk).sum(1) / msk.sum(1).clamp(min=1)
        else:
            h = hs[:, 0]                                   # CLS
        out.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu())
    return torch.cat(out)


def main():
    chunks = json.loads(open("reports/results/chunks.json").read())
    docs = [c for c in chunks if len(c.split()) > 20][:80]   # documents
    # query = first ~sentence of each doc (a genuine sub-span, non-identical to full doc embedding)
    queries = [re.split(r"(?<=[.!?])\s", d.strip())[0][:200] for d in docs]
    gold = list(range(len(docs)))
    tok = AutoTokenizer.from_pretrained(MODEL)

    ref_top1 = None
    rows = []
    for method in METHODS:
        model = build(method)
        D = embed(model, tok, docs)
        Q = embed(model, tok, queries)
        sim = Q @ D.T                                        # [nq, nd]
        ranks = sim.argsort(dim=1, descending=True)
        top1 = ranks[:, 0].tolist()
        r1 = sum(int(top1[i] == gold[i]) for i in range(len(gold))) / len(gold)
        # MRR
        mrr = 0.0
        for i in range(len(gold)):
            pos = (ranks[i] == gold[i]).nonzero().item() + 1
            mrr += 1.0 / pos
        mrr /= len(gold)
        agree = 1.0 if ref_top1 is None else sum(int(top1[i] == ref_top1[i]) for i in range(len(top1))) / len(top1)
        if ref_top1 is None:
            ref_top1 = top1
        rows.append({"method": method, "recall@1": r1, "mrr": mrr, "top1_agree_vs_bf16": agree, "n": len(docs)})
        print(f"[acc] {method:>11}: R@1={r1:.3f} MRR={mrr:.3f} agree_vs_bf16={agree:.3f}", flush=True)
        del model, D, Q, sim, ranks
        torch.cuda.empty_cache()

    outp = f"reports/results/qacc-{TAG}.json"
    json.dump({"model": MODEL, "pool": POOL, "device": torch.cuda.get_device_name(0), "rows": rows},
              open(outp, "w"), indent=2)
    print(f"[acc] wrote {outp}", flush=True)


if __name__ == "__main__":
    main()
