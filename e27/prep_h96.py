"""E27-H96 prep (base python3, torch 2.12+cu130).
Produces, all with the SAME mmBERT-base tokenizer so TRT-engine fidelity is comparable:
  1. bf16 reference fingerprint (first 8 chunks, mean-pooled over mask, L2-normed) -> e27/ref_bf16.json
  2. the 8-chunk fidelity inputs (input_ids/attention_mask, seq 256, int64)      -> e27/fidelity_inputs.npz
  3. a 256-row calibration set (essay chunks tiled, seq 256, int64)              -> e27/calib.npz
Run pinned on card 1 (P6): CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
"""
import os, json
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel, AutoConfig

MODEL = "jhu-clsp/mmBERT-base"
SEQ = 256
CALIB_N = 256

tok = AutoTokenizer.from_pretrained(MODEL)
chunks = json.loads(open("results/chunks.json").read())

# --- 8-chunk fidelity inputs (identical tokenization to qbench_worker.fidelity) ---
fid_chunks = chunks[:8]
fenc = tok(fid_chunks, return_tensors="np", padding="max_length", truncation=True, max_length=SEQ)
fid_ids = fenc["input_ids"].astype(np.int64)
fid_mask = fenc["attention_mask"].astype(np.int64)
np.savez("e27/fidelity_inputs.npz", input_ids=fid_ids, attention_mask=fid_mask)

# --- calibration set: tile chunks to CALIB_N rows ---
pool = (chunks * (CALIB_N // len(chunks) + 1))[:CALIB_N]
cenc = tok(pool, return_tensors="np", padding="max_length", truncation=True, max_length=SEQ)
np.savez("e27/calib.npz",
         input_ids=cenc["input_ids"].astype(np.int64),
         attention_mask=cenc["attention_mask"].astype(np.int64))

# --- bf16 reference fingerprint on card 1 ---
cfg = AutoConfig.from_pretrained(MODEL)
cfg.reference_compile = False
model = AutoModel.from_pretrained(MODEL, config=cfg, torch_dtype=torch.bfloat16).to("cuda:0").eval()
ids = torch.from_numpy(fid_ids).to("cuda:0")
mask = torch.from_numpy(fid_mask).to("cuda:0")
with torch.no_grad():
    out = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()   # [8,256,H]
m = mask.unsqueeze(-1).float()
pooled = (out * m).sum(1) / m.sum(1).clamp(min=1)
pooled = torch.nn.functional.normalize(pooled, dim=-1)
ref = pooled.cpu().numpy()
json.dump({"model": MODEL, "seq": SEQ, "ref_bf16": ref.tolist(),
           "device": torch.cuda.get_device_name(0)}, open("e27/ref_bf16.json", "w"))
print(f"[prep] fidelity_inputs {fid_ids.shape}, calib {cenc['input_ids'].shape}, "
      f"ref_bf16 {ref.shape} on {torch.cuda.get_device_name(0)}")
