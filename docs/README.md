# Docs

Canonical documentation of the quantized-inference research campaign - the distilled design lives here, the evidence lives in `experiments/`.

- `quantized-inference-sota.md` - **canonical SOTA document**: the shipped recipe per regime (encoders, decoders bs=1, batched serving, NLI), each component backed by a recorded verdict
- `experiments/` - canonical append-only experiments log (every hypothesis with pre-registered prediction and verdict) plus round proposals
- `quantized-inference-insights.md` - literature insights gathered during the campaign
- `llamacpp-build-recipe.md` - reproducible llama.cpp CUDA build for this host: pip-wheel CUDA 13 toolkit + conda gcc 13, no system toolchain
