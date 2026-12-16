---
name: mdeberta-v3-base-mnli-xnli
description: "Use when choosing an NLI cross-encoder for batched pairs or three-label entailment with mDeBERTa-v3-base-mnli-xnli (mDeBERTa, MoritzLaurer mDeBERTa-v3-base-mnli-xnli, NLI): torch bf16 + torch.compile on the PRO 6000, without quantization, since int8-dynamic is parity and fp8-dynamic collapses."
---

# mDeBERTa-v3-base-mnli-xnli on this rig

`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` is a 280M-parameter three-label NLI cross-encoder. On the PRO 6000 at b32 s256 the winner is bf16 + `torch.compile` at 549,606 tok/s; int8-dynamic is parity at 548,620 and fp8-dynamic collapses to 0.31x, so this architecture ships without quantization. Last changed: 2026-12-06.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Throughput, batched pairs | torch 2.12.0 bf16 + compile, PRO 6000 | 549,606 tok/s | beat int8-dynamic and fp8-dynamic | [Setup 1](#setup-1---torch-2120-bf16-compile-pro-6000) |

## Model

- Checkpoint - `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, 280M parameters, three-label NLI cross-encoder
- Revision, local path and NAS path - not recorded in the sources for this file
- License - not recorded in the sources for this file
- Published quality - not recorded in the sources for this file

## Setup 1 - torch 2.12.0 bf16, compile, PRO 6000

Status: winner for throughput

### Serve

No verbatim command is recorded. `configs/E09.json` registers four arms on the RTX PRO 6000 at batch 32, seq 256, `attn: eager`: bf16 with default compile, bf16 with no compile, `ao-int8dyn`, and `ao-fp8dyn`; the result records the compiled bf16, int8-dynamic and fp8-dynamic throughputs (E09-H29).

### Measured

| Method | Tokens/s | Ratio to compiled bf16 | Source |
|---|---:|---:|---|
| bf16 + compile | 549,606 | 1.000x | E09-H29 |
| int8-dynamic + compile | 548,620 | 1.00x | E09-H29 |
| fp8-dynamic + compile | 169,646 | 0.31x | E09-H29 |

- mDeBERTa's disentangled attention is attention-heavy, so linear-layer quantization has little to accelerate - the Amdahl floor the E09 round named
- The result reversed the E09 prior: at 280M the quant win was expected to sit between the 150M and 560M cases, and both dynamic methods failed to beat compiled bf16

### Traps

- Three-label handling - read `model.config.id2label` for the entailment index and apply softmax over the 3 logits (my-gpu Model-loading quirks)
- Pass only `input_ids` + `attention_mask` if the model chokes on `token_type_ids` (my-gpu Model-loading quirks)
- Size batch pairs to the card and keep fixed shapes for compile - NLI is a throughput workload (my-gpu Recipe - entailers)

## Setup 2 - torchao 0.17.0 int8-dynamic + compile, PRO 6000

Status: recorded - parity, no gain over compiled bf16

### Serve

Same harness as Setup 1 with `Int8DynamicActivationInt8WeightConfig`; no verbatim command is recorded (E09-H29, `configs/E09.json`).

### Measured

| Measure | Result | Source |
|---|---|---|
| Throughput | 548,620 tok/s = 1.00x compiled bf16 | E09-H29 |

### Traps

- Quantize only for memory - weight-only int8 cuts weights to about 0.73x at throughput parity (the 0.73x figure is the encoder campaign's weight-only arm, E01-H4)
- Never reach for quant on DeBERTa-family entailers for speed (my-gpu Recipe - entailers)

## Setup 3 - torchao 0.17.0 fp8-dynamic + compile, PRO 6000

Status: recorded - not recommended (0.31x compiled bf16)

### Serve

Same harness as Setup 1 with `Float8DynamicActivationFloat8WeightConfig`; no verbatim command is recorded (E09-H29, `configs/E09.json`).

### Measured

| Measure | Result | Source |
|---|---|---|
| Throughput | 169,646 tok/s = 0.31x compiled bf16 | E09-H29 |

### Traps

- The fp8 size rule (wins from about 280M up) holds for XLM-R and ModernBERT encoders, not for this architecture; DeBERTa's attention share defeats it (E09-H29, E27-H98)

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| Mid-size model localizes the quant crossover | int8-dynamic 548,620 = 1.00x compiled bf16; fp8-dynamic 169,646 = 0.31x; neither wins | E09-H29 | Refuted (architecture-confounded) |

## Under test

None - every ledger hypothesis registered for this model has a verdict.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| fp16 on Ada instead of bf16 | the +18% fp16 edge is measured on mmBERT-base (E01-H2), not on this model; no Ada run exists in the sources | none |
| Weight-only int8 footprint | the about 0.73x footprint is measured on bge-m3 (E01-H4), not on this model | none |

## Sources

- my-gpu SKILL snapshot, Recipe - entailers (NLI cross-encoders) and Model-loading quirks
- [docs/quantized-inference-sota.md](../../quantized-inference-sota.md), Limitations - Size threshold for fp8, which carries the E09-H29 null
- `configs/E09.json`
- Ledger [docs/experiments/quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md) - E09-H29
