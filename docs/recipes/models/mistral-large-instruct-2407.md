---
name: mistral-large-instruct-2407
description: "Use when a dense model larger than one card, beyond 96 GB, must serve one user split across two cards: Mistral-Large-Instruct-2407 (Mistral, 123B dense, Q6_K GGUF) on llama.cpp with an uneven layer split over the PRO 6000 and PRO 4000 pair, pooled capacity without GPU P2P."
---

# Mistral-Large-Instruct-2407 on this rig

Mistral-Large-Instruct-2407 is a 123B-parameter dense decoder; the community Q6_K GGUF is 100.6 GB across three shards, larger than any single card here. On the PRO 6000 plus PRO 4000 pair, an uneven llama.cpp layer split serves it at 11.2 tok/s bs=1, extending the workstation capacity ceiling to a pooled capacity of about 120 GB without GPU P2P. Last changed: 2026-12-06.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Single user, beyond 96 GB | llama.cpp 4fc4ec5 layer split `-ts 82/18`, PRO 6000 and PRO 4000 | 11.2 tok/s bs=1 | >= 8 tok/s; kill < 5 tok/s | [Setup 1](#setup-1---llamacpp-4fc4ec5-gguf-q6_k-pro-6000-and-pro-4000) |

## Model

- Checkpoint - community GGUF Q6_K, 100.6 GB in three shards, 93.68 GiB weight payload, 123B dense parameters (E23-H77 experiment)
- Revision, local path and NAS path - not recorded in the sources for this file
- License - not recorded in the sources for this file
- Published quality - not recorded in the sources for this file

## Setup 1 - llama.cpp 4fc4ec5, GGUF Q6_K, PRO 6000 and PRO 4000

Status: winner for a model larger than one card

### Serve

The r7 layer-split command, verbatim:

```bash
# GGUF bigger than your biggest card: uneven layer split (100.6 GB Q6_K → 11.2 tok/s bs=1)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 $B/llama-bench \
  -m mistral-large-q6_k-00001-of-00003.gguf -ngl 999 --split-mode layer -ts 82/18 -fa 1 -p 512 -n 128
# llama-bench wants -ts 82/18 (slash); commas mean separate sweep configs. Size the ratio to VRAM.
```

### Measured

| Measure | Result | Source |
|---|---|---|
| bs=1 tg128 decode | 11.24 / 11.17 tok/s over two runs, stddev 0.06 | E23-H77 |
| pp512 | about 493 tok/s | E23-H77 |
| Layers offloaded | 89 of 89 | E23-H77 |
| Placement | 73 layers on the PRO 6000, peak 80,248 MiB; 15 layers on the PRO 4000, peak 17,196 MiB | E23-H77 |
| Pooled capacity | about 97.4 GiB across the pair | E23-H77 |
| Headroom | the PRO 4000 kept about 7 GiB, so the q8_0 KV fallback was never needed | E23-H77 |

- The result sits inside the predicted 7-12 band and matches the roughly 10 tok/s bandwidth model of 84 GB at 1,170 GB/s plus 17 GB at 585 GB/s (E23-H77)
- Only a per-token activation crosses the SHM link, so the no-P2P comm wall never bites; the capacity ceiling extends past the PRO 6000's 96 GB to a pooled about 120 GB (E23-H77)

### Traps

- `llama-bench` parses commas as separate sweep configs; the split must be `-ts 82/18` with a slash, not `82,18` (r7)
- Verify free disk before the about 101 GB download; a disk-full event is not a load failure (E23-H77 pre-cleared risk)
- Try q8_0 KV before declaring a 24 GB overflow the kill; the P4 arm here never needed it (E23-H77)

## Tested, no gain

None - the layer split is the only measured configuration, and it confirmed its bar.

## Under test

None - every ledger hypothesis registered for this model has a verdict.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| Single-card serving | 100.6 GB exceeds the 96 GB PRO 6000 and every other card | none |
| Other quant levels and the 235B MoE fallback | the fallback was pre-registered but never needed; other quants are unmeasured | E23-H77 |
| Speed parallelism across the pair | measured on the same two cards for other models: TP-2 and EP-2 lose without P2P; not re-run for this model | E23-H74, E23-H75 |

## Sources

- Snapshot old recipe r7, the layer-split part under `tmp/workflows/recipes-per-model/before/docs-recipes/`
- [docs/quantized-inference-sota.md](../../quantized-inference-sota.md), Pipeline - Beyond 96 GB; Performance - the dual-card paragraph; Setup - the capacity ceiling
- my-gpu SKILL snapshot, Recipe - beyond one card
- Ledger [docs/experiments/quantized-inference-experiments.md](../../experiments/quantized-inference-experiments.md) - E23-H77
- The PP-2, TP-2, EP-2 and replication numbers of r7 are carried in [qwen25-72b-instruct.md](qwen25-72b-instruct.md) and the cross-model rules in the SOTA doc, per the reorganisation plan
