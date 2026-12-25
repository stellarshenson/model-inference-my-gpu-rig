# Docs

Canonical documentation of the quantized-inference research campaign - the distilled design lives here, the evidence lives in `experiments/`.

- `quantized-inference-sota.md` - **canonical SOTA document**: the shipped recipe per regime (encoders, decoders bs=1, batched serving, NLI), each component backed by a recorded verdict
- `experiments/` - one append-only hypothesis document per model family (every hypothesis with pre-registered prediction and verdict), the legacy cross-model log and round proposals
- `recipes/` - one recipe per model in `models/`, and the parts that serve several models in `shared/`
- `usage/` - operation guides for the models the rig serves; [`decision-models.md`](usage/decision-models.md) is the current decision-model chooser and routes serving, querying, thresholds, recalibration, quantized and CPU serving to the decision recipes
