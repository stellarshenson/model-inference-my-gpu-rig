# R1 - Encoder throughput: compile + dynamic-activation quant (771k tok/s)

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence rounds E01-E06, E19, E25, E27 in the [experiments log](../experiments/quantized-inference-experiments.md).

The core encoder recipe: quantization is never faster eager - `torch.compile` is the precondition. int8-dynamic is the fidelity-safe default (cosine 0.998); MXFP8 is the sm_120 record (+19%, cosine 0.970).

```python
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import torch
from transformers import AutoModel, AutoConfig

cfg = AutoConfig.from_pretrained(name)
if hasattr(cfg, "reference_compile"):
    cfg.reference_compile = False            # ModernBERT: without this the first forward hangs
model = AutoModel.from_pretrained(name, config=cfg, torch_dtype=torch.bfloat16,
                                  attn_implementation="sdpa").cuda().eval()

from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig
quantize_(model, Int8DynamicActivationInt8WeightConfig())        # safe default, cosine 0.998
# record on sm_120 instead:  from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
#                            quantize_(model, MXDynamicActivationMXWeightConfig())
model = torch.compile(model)                 # default mode; NOT max-autotune on quant paths
```

- **Fixed shapes mandatory** - pad every batch to one (batch, seq); dynamic shapes recompile and erase the win
- **Operating point** - batch window b8-b64, peak b32 (1.21x compiled bf16); below b8 quant loses even compiled
- **Model size picks the format** - int8-dynamic below ~280M, fp8-dynamic (`Float8DynamicActivationFloat8WeightConfig`) from ~280M up
- **bf16-only variant** - no quant, `torch.compile(model, mode="max-autotune")`: +8.2% over default compile; autotune only pays on bf16
- **bs=1 latency variant** - `torch.compile(model, mode="reduce-overhead")` on the int8-dynamic model: 1.0 ms vs 3.98 ms bf16
- **Portability** - the quant-over-compiled-bf16 edge is Blackwell-only; on Ada stop after `torch.compile` + sdpa (still ~2.5x eager)
