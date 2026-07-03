# E26 - AOTI and flex_attention scratch

Round E26 working files: warmup-free deployment via `torch.export` + AOTInductor (H94) and the flex_attention encoder path (H95).

- `aoti_package.py` - exports the compiled int8-dynamic mmBERT encoder to a `.pt2` AOTI package
- `aoti_load_bench.py` - cold-load + first-batch latency bench for the packaged artifact vs JIT compile
- `aoti_fidelity.py` - cosine-fidelity check of the packaged model against bf16 reference
- `flex_worker.py` - flex_attention benchmark worker (bf16 and quant arms, s256-s1024)
- `mmbert_int8dyn_b32s256.pt2` - the packaged artifact measured in H94 (746,872 tok/s warmup-free); 483 MB, gitignored - regenerate with `aoti_package.py`
