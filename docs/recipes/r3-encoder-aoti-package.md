# R3 - Encoder without warmup: AOTI .pt2 package (747k tok/s, zero JIT)

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence E26-H94 in the [experiments log](../experiments/quantized-inference-experiments.md); packaging scripts `e26/aoti_package.py` / `e26/aoti_load_bench.py` in the research repo.

Export the compiled quantized encoder once, ship the artifact; serving processes load it in ~10 s with no compile warmup. Displaces the TensorRT fp16 engine (672k tok/s) - and TRT int8 QDQ is a fidelity kill (cosine 0.764, E27-H96).

```python
# package once (wrap the model so export sees a tensor, not a ModelOutput dataclass)
ep = torch.export.export(wrapped_model, (input_ids, attention_mask))   # fixed b32 s256
path = torch._inductor.aoti_compile_and_package(ep, package_path="encoder_int8dyn_b32s256.pt2")

# serve anywhere (same torch major, same GPU arch)
model = torch._inductor.aoti_load_package("encoder_int8dyn_b32s256.pt2")
```

- **Numbers** - 746,872 tok/s (= JIT-compiled throughput), cold load 9.8 s, artifact ~483 MB
- **Build the model first per [r1](r1-encoder-compile-quant.md)** - the package captures the int8-dynamic + sdpa graph
- **Portability** - the .pt2 is arch-specific (sm_120 here); re-package per GPU architecture and per fixed shape
