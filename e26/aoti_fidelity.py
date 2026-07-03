"""E26-H94 correctness: AOTI-packaged int8-dyn output vs a fresh bf16 reference.
Cosine of mean-pooled L2-normed embeddings on the first 8 essay chunks (tiled into b32).
"""
import os, json, argparse
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer


def pooled(hs, mask):
    m = mask.unsqueeze(-1).float()
    p = (hs.float() * m).sum(1) / m.sum(1).clamp(min=1)
    return torch.nn.functional.normalize(p, dim=-1)


ap = argparse.ArgumentParser()
ap.add_argument("--pkg", required=True)
ap.add_argument("--model", default="jhu-clsp/mmBERT-base")
ap.add_argument("--out", required=True)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
chunks = json.loads(open("results/chunks.json").read())[:8]
enc = tok(chunks, return_tensors="pt", padding="max_length", truncation=True, max_length=256)
ids8, mask8 = enc["input_ids"].to("cuda:0"), enc["attention_mask"].to("cuda:0")
# tile to b32 for the fixed-shape packaged model
ids32 = ids8.repeat(4, 1)[:32].contiguous()
mask32 = mask8.repeat(4, 1)[:32].contiguous()

cfg = AutoConfig.from_pretrained(a.model)
if hasattr(cfg, "reference_compile"):
    cfg.reference_compile = False
ref = AutoModel.from_pretrained(a.model, torch_dtype=torch.bfloat16, config=cfg,
                                attn_implementation="sdpa").to("cuda:0").eval()
with torch.no_grad():
    ref_hs = ref(input_ids=ids8, attention_mask=mask8).last_hidden_state
ref_p = pooled(ref_hs, mask8)

model = torch._inductor.aoti_load_package(a.pkg)
aoti_hs = model(ids32, mask32)[:8]
aoti_p = pooled(aoti_hs, mask8)

cos = torch.nn.functional.cosine_similarity(ref_p, aoti_p, dim=-1)
rec = {"cosine_vs_bf16_per_chunk": [round(x, 4) for x in cos.cpu().tolist()],
       "cosine_vs_bf16_mean": round(cos.mean().item(), 4),
       "cosine_vs_bf16_min": round(cos.min().item(), 4)}
json.dump(rec, open(a.out, "w"), indent=2)
print(f"[fid] AOTI int8-dyn vs bf16 cosine mean={rec['cosine_vs_bf16_mean']} "
      f"min={rec['cosine_vs_bf16_min']}", flush=True)
