"""Emit the benchmark config matrix, partitioned per GPU (parallel background runs)."""
import json
from pathlib import Path

GPUS = {
    "P4": ("GPU-58ae1f45-295c-681b-60ad-843265f52997", "RTX PRO 4000 Blackwell"),
    "P6": ("GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5", "RTX PRO 6000 Blackwell"),
    "A5": ("GPU-c15a4c9a-8c2c-7fb9-a46b-fe4dff5dacf4", "RTX 5000 Ada"),
}
MM, BGE = "jhu-clsp/mmBERT-base", "BAAI/bge-m3"


def cfg(g, model, method, comp="none", attn="eager", b=32, s=256):
    uuid, label = GPUS[g]
    mtag = "mm" if model == MM else "bge"
    cid = f"{g}-{mtag}-{method}-{comp}-{attn}-b{b}-s{s}"
    return {"id": cid, "gpu_uuid": uuid, "gpu_label": label, "model": model,
            "method": method, "compile": comp, "attn": attn, "batch": b, "seq": s}


per_gpu = {g: [] for g in GPUS}

# --- ALL 3 GPUS: E01 precision/method matrix (eager) + E05 arch/recipe (compiled) ---
E01_METHODS = ["fp32", "bf16", "fp16", "fp8-ft", "ao-int8w", "ao-int8dyn", "ao-fp8w", "ao-fp8dyn"]
for g in GPUS:
    for m in E01_METHODS:
        per_gpu[g].append(cfg(g, MM, m))                      # E01 eager b32 s256
    per_gpu[g].append(cfg(g, MM, "bf16", comp="default"))     # H18/H19 compiled bf16 reference
    per_gpu[g].append(cfg(g, MM, "ao-int8dyn", comp="default"))  # H18/H19 compiled quant recipe

# --- P6 ONLY: mechanism probes ---
# E02 remaining compiled methods (bf16 + int8dyn already above)
for m in ["fp8-ft", "ao-fp8dyn", "ao-int8w", "ao-fp8w"]:
    per_gpu["P6"].append(cfg("P6", MM, m, comp="default"))
# E03 regime shift: batch & sequence (compiled bf16 vs int8dyn)
for (b, s) in [(128, 256), (32, 1024)]:
    per_gpu["P6"].append(cfg("P6", MM, "bf16", comp="default", b=b, s=s))
    per_gpu["P6"].append(cfg("P6", MM, "ao-int8dyn", comp="default", b=b, s=s))
# E04 model size: bge-m3 (560M)
per_gpu["P6"].append(cfg("P6", BGE, "bf16"))                       # eager ref
per_gpu["P6"].append(cfg("P6", BGE, "bf16", comp="default"))
per_gpu["P6"].append(cfg("P6", BGE, "ao-int8dyn", comp="default"))
per_gpu["P6"].append(cfg("P6", BGE, "ao-fp8dyn", comp="default"))
per_gpu["P6"].append(cfg("P6", BGE, "ao-int8w"))                   # VRAM lever
# E05-H16 attention backend
per_gpu["P6"].append(cfg("P6", MM, "bf16", attn="sdpa"))
per_gpu["P6"].append(cfg("P6", MM, "bf16", comp="default", attn="sdpa"))
# E05-H17 small-batch latency (bs=1): reduce-overhead / CUDA graphs
per_gpu["P6"].append(cfg("P6", MM, "bf16", comp="default", b=1))
per_gpu["P6"].append(cfg("P6", MM, "bf16", comp="reduce-overhead", b=1))
per_gpu["P6"].append(cfg("P6", MM, "ao-int8dyn", comp="reduce-overhead", b=1))

# --- P4 ONLY: H20 memory headroom on 24GB (bge-m3 large batch) ---
per_gpu["P4"].append(cfg("P4", BGE, "bf16", b=64, s=512))            # may OOM
per_gpu["P4"].append(cfg("P4", BGE, "ao-int8w", b=64, s=512))        # weight-only footprint
per_gpu["P4"].append(cfg("P4", BGE, "ao-int8dyn", comp="default", b=64, s=512))

Path("configs").mkdir(exist_ok=True)
for g, cs in per_gpu.items():
    Path(f"configs/{g}.json").write_text(json.dumps(cs, indent=1))
    print(f"{g}: {len(cs)} configs")
print("total:", sum(len(c) for c in per_gpu.values()))
