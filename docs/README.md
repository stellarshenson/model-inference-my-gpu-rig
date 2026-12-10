# Docs

Canonical documentation of the quantized-inference research campaign - the distilled design lives here, the evidence lives in `experiments/`.

- `quantized-inference-sota.md` - **canonical SOTA document**: the shipped recipe per regime (encoders, decoders bs=1, batched serving, NLI), each component backed by a recorded verdict
- `experiments/` - canonical append-only experiments log (every hypothesis with pre-registered prediction and verdict) plus round proposals
- `recipes/` - standalone copy-paste recipes for the winning configurations (one md per recipe, extracted from the SOTA appendix) plus the llama.cpp build recipe
- `usage/` - operation guides for the models the rig serves; [`decision-models.md`](usage/decision-models.md) covers the chooser, serving, query, thresholds and recalibration for the primary decision model, the basal accuracy-first alternative and the fine-tuned hallucination specialists
