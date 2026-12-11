# Jev-Style 2B hallucination detector (fine-tune) on this rig

This recipe fine-tunes a 2B-class decision model for binary claim support over retrieved evidence, the hallucination-detection task. The training data is the groundrails hallucination pool: 120,000 rows from six corpora, 16 languages, MIT and CC-BY-4.0 only, split by leakage component into 72,003 train, 17,938 dev, 12,090 cal and 17,969 test rows. Five arms were trained; jevstyle-sharp is the best transfer model (test accuracy 0.8561, ECE 0.0443, +15.30 points over its base, no unseen-source drop) and decider-sharp the best calibrated (accuracy 0.8540, ECE 0.0036, -12.3-point unseen-source drop). Both trade general decision accuracy for the specialist task. Last changed: 2026-12-11.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Binary claim support, best transfer to unseen sources | Setup 1 - jevstyle-sharp, Jev-Style 2B v4 recipe, sharp labels | test accuracy 0.8561, ECE 0.0443, Brier 0.2115, NLL 0.3520, fitted ECE 0.0060; JevBench 0.5281; no unseen-source drop | E01-H4: held-out accuracy at least +2.0 points over the family base and ECE <= 0.10 | [Setup 1](#setup-1---jev-style-family-macjevtraincli-sharp-and-smooth) |
| Binary claim support, best calibration | Setup 2 - decider-sharp, decider-2b recipe, sharp labels | test accuracy 0.8540, ECE 0.0036, Brier 0.2068, NLL 0.3307, fitted ECE 0.0052; JevBench 0.6277; unseen-source drop 0.1227 | same bar | [Setup 2](#setup-2---decider-family-decidertrain-sharp-and-smooth) |
| Smoothed variants (0.05) | Setup 1 and 2, smoothed label arms | jevstyle-smooth ECE 0.0365 at -0.25 accuracy points; decider-smooth ECE 0.0191 at -1.07 points | E01-H5: lower ECE with at most 1.0 point accuracy loss | [Tested, no gain](#tested-no-gain) |
| Binary claim support, fastest 8-bit serving | Setup 3 - decider-sharp FP8 W8A8, native engine (`DECIDER_FP8=1`) | test accuracy 0.852802, raw ECE 0.004274, fitted ECE 0.006087, p50 18.90 ms; drop 0.1169 points and +0.000721 raw ECE against bf16 | E02-H9: accuracy within 1.0 point and raw ECE within +0.01 of bf16 | [Setup 3](#setup-3---quantized-serving-e02-decider-and-jev-style-runtimes-pro-6000-and-pro-5000) |
| Binary claim support, smallest footprint (4-bit weights) within the E02-H10 bounds | Setup 3 - jevstyle-sharp NF4 (bitsandbytes 0.50.2, `JEV_QUANT=nf4`) | test accuracy 0.853526, raw ECE 0.044706, fitted ECE 0.005651, p50 22.27 ms; drop 0.2560 points and +0.000378 raw ECE, the smallest 4-bit drop and the fastest in-bounds 4-bit p50; VRAM at load not recorded | E02-H10: accuracy within 2.0 points and raw ECE within +0.02 of bf16 | [Setup 3](#setup-3---quantized-serving-e02-decider-and-jev-style-runtimes-pro-6000-and-pro-5000) |

## Model

- Dataset - built 2026-12-09 from the read-only groundrails repository (`/home/lab/workspace/private/ai-assistants/groundrails`) into `data/external/decision-finetune-hallu/prepared`; 120,000 rows, six corpora, 16 languages, MIT and CC-BY-4.0 only. Task: one binary claim-support decision per row, `not supported` (0) or `supported` (1). The six source archive paths and their sha256 are in the manifest's `inputs` block.
- Prompt template - `Claim: {claim}. Is this claim supported by the evidence above?`; options `["not supported", "supported"]`; every claim is a byte-verbatim sentence span of the corpus answer; the evidence is the context the corpus provides (RAGTruth context, translated prompt after its instruction line, LettuceDetect context, RAGBench documents joined by a blank line, HaluEval knowledge/document, MiniCheck doc).
- Corpora, licences and split rows (from `prepared/manifest.json`):

| Corpus | Licence | Rows kept | Train | Dev | Cal | Test |
|---|---:|---:|---:|---:|---:|---:|
| ragtruth | MIT | 24,000 | 14,340 | 3,514 | 2,534 | 3,612 |
| ragtruth-translated | MIT | 30,000 | 17,990 | 4,427 | 3,089 | 4,494 |
| lettucedetect-prose | CC-BY-4.0 | 26,000 | 15,571 | 4,067 | 2,525 | 3,837 |
| ragbench | CC-BY-4.0 | 24,000 | 14,433 | 3,551 | 2,414 | 3,602 |
| halueval | MIT | 10,000 | 6,005 | 1,494 | 992 | 1,509 |
| minicheck | MIT | 6,000 | 3,664 | 885 | 536 | 915 |
| all | MIT / CC-BY-4.0 | 120,000 | 72,003 | 17,938 | 12,090 | 17,969 |

- Build rules - caps by priority hash with the minority label at 25% where supply allows (majority:minority at most 3:1); exact-duplicate and conflicting-annotation dedupe by claim and evidence hash in corpus authority order; RAGBench is its safe core (MS MARCO and CUAD excluded at fetch); LettuceDetect's 17,790 ragtruth-derived rows are excluded as byte-identical re-annotations of RAGTruth; HaluEval dialogue and general subsets are excluded because they carry no retrievable evidence.
- Splits - source-grouped, not row-level: one leakage component per connected component of "same English RAGTruth parent id or identical exact evidence text"; component id is blake2b-128 over the smallest node. 41,619 components; test 6,248 groups (15.0124%), cal 4,168 (10.0147%); five folds over the rest, fold 0 dev and folds 1-4 train; seed 20261209. Zero parent ids, exact evidence texts or components in more than one split; 2,955 components span more than one language and every one sits in a single split.
- Prepared file hashes (`prepared/manifest.json`):

| File | Rows | Bytes | sha256 |
|---|---:|---:|---|
| train.jsonl | 72,003 | 215,719,804 | `6e896d13bc87527d476ebd56c8434139e66dc6e68e92aeb7925c76e3d72a46af` |
| dev.jsonl | 17,938 | 54,901,088 | `8a3053d11cc582bc1d552ce7098cb6ed352226c2a4d79b9ff09633e1ad07fc2f` |
| cal.jsonl | 12,090 | 37,385,715 | `c0d31e128ba2326d7215e909d1de9981b59fbc794be1015117ac46cd8fa21384` |
| test.jsonl | 17,969 | 53,352,044 | `432c138c9201a351b8629b0592939cd74704b3c6cb763a6fd5d8659fca3d91e8` |
| folds.json | 89,941 | 6,374,152 | `7ff5631c18721733b508d9c8ed74df63c61f3db3faca36b4a04766f69f7da29a` |

- Derived training pools - both built from the fixed prepared files (2026-12-09, fix2): `derived/macjev-hallu/train.jsonl` 72,003 rows, 305,791,610 B, sha256 `1122066e9c3ee2a622c9451d89f5b42a31c5bdcaa2bd60dff65c77ec7b7d96f5`; `derived/macjev-hallu/dev.jsonl` 17,938 rows, 77,709,780 B, sha256 `06ce9b1f8375eb938939b2cf55b01cc8c5e81f3526ba77e605e678034466095c`; `derived/decider-hallu/tasks.pkl` 120,000 examples, 319,242,015 B, sha256 `ef5a3d1ef89ff015caf5c880e717031417dfa672b4d284646c74e7772551b506`.
- Base checkpoints - `/home/lab/models/Qwen3.5-2B` for the Jev-Style family and `/home/lab/models/Qwen3.5-2B-Base` for the decider family, both downloaded and manifest-verified 2026-12-09; their own baselines on this split are 0.7031 and 0.7237 accuracy. Outputs are full HF model dirs under `data/external/decision-finetune-hallu/runs/<arm>/`; the Jev-Style arms are assembled for serving under `tmp/workflows/decision-models/hallu-eval/releases/<arm>`.
- Licences - exact terms: ragtruth MIT, ragtruth-translated MIT, lettucedetect-prose CC-BY-4.0, ragbench CC-BY-4.0, halueval MIT, minicheck MIT. All six permit commercial use, and the `macjev.train` licence gate accepts them. The research-only note in `finetune-setup/setup.md` section 6 refers to the abandoned OpenJevData-140k pool (its LogiQA 2.0 rows are CC-BY-NC-SA-4.0 with no per-row provenance), and the note carried into `launch-decider.json` inherits the same claim; neither applies to this dataset, whose per-row `license` field is MIT or CC-BY-4.0 throughout and whose manifest `licence_rules` admit only corpora permitting commercial use.
- Hyperparameters:

| Hyperparameter | Jev-Style arms (`macjev.train.cli`) | decider arms (`decider.train`) |
|---|---|---|
| Recipe | `configs/v4/main_v4.json` of the v4 code archive | `decider` repo at `91b6fa9b94ab6c4dc2c63d3b14d413243b4fffcc` |
| Epochs | 1.0 (396 steps) | 1 (1,406 steps) |
| Learning rate | 1.5e-5 | 1e-5 |
| Warmup | `warmup_frac` 0.03, `min_lr_frac` 0.1 | 10 steps |
| Weight decay | 0.01 | 0.0 |
| Optimizer | adamw8bit, betas 0.9/0.95, eps 1e-8, clip 1.0 | not recorded beyond lr, wd and warmup in the run log |
| Label smoothing | 0.0 sharp / 0.05 smooth | 0.0 sharp / 0.05 smooth |
| Brier weight | 0.1 in the v4 recipe (1.0 in the Brier-primary test arm) | 0.1 (`--brier_w 0.1`) |
| Batch shape | `step_tokens` 131,072, `megabatch` 32, max length 32,768 | `--max_tokens 16384 --accum 2 --max_ctx 1536 --max_options 255` |
| EMA | 0.999, warmup on | none recorded |
| Eval during training | every 30 min and at start/end, 6,000 dev rows | every 1,000 steps, 300 rows |
| Seed | 0 (both arms explicit) | 0 |

## Setup 1 - Jev-Style family, `macjev.train.cli`, sharp and smooth

Status: winner for transfer; jevstyle-sharp is the recommended specialist, jevstyle-smooth is recorded.

### Train

Build the pool (v2_long renderer, Qwen3.5-2B tokenizer):

```
cd /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/jevstyle-code/extracted && \
PYTHONPATH=/home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/jevstyle-code/extracted/src \
/home/lab/workspace/learning/projects/gpu-benchmark/tmp/decision/venv/bin/python \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/finetune-setup/make_macjev_pool.py \
  --prepared /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/prepared \
  --out /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/derived/macjev-hallu \
  --base /home/lab/models/Qwen3.5-2B
```

Train jevstyle-sharp:

```
cd /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/jevstyle-code/extracted && \
PYTHONPATH=src CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
/home/lab/workspace/learning/projects/gpu-benchmark/tmp/decision/venv/bin/python \
  -m macjev.train.cli \
  --config /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/hallu-train/configs/jevstyle-sharp.json \
  --run /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/runs/jevstyle-sharp
```

jevstyle-smooth is the same command with `configs/jevstyle-smooth.json` and `runs/jevstyle-smooth`. Both configs extend `configs/v4/main_v4.json` and set `name`, `model.base` to `/home/lab/models/Qwen3.5-2B`, an explicit `seed: 0`, `require_fast_path: false` (the archive's fast-path detector cannot read the transformers 5.27 kernel wrapper), `data.pool_dir`, `data.quota_mode: passes`, `data.passes: 1.0`, `selection.mode: final` and `loss.label_smoothing` (0.0 sharp or 0.05 smooth). Both runs finished `EXIT:0`; jevstyle-sharp trained 396 steps and 51,877,128 tokens.
- Train on one 96 GB card: the arms ran on nvidia-smi index 1 with 93.87 GiB free at the gate; a 40 GiB floor is enough.
- The Brier-primary test arm (E01-H8) uses the same setup with `loss.brier_weight` 1.0 and `loss.label_smoothing` 0.0; its command is the sharp command with `configs/jevstyle-brier.json` and `--run .../runs/jevstyle-brier-primary`.

### Serve the result

Assemble a release dir by copying every non-weight file from `/home/lab/models/Jev-Style-2B-Decision-v4` (including `jev_style_decision.py`, `macjev_readout.json`, `src/macjev/` and the tokenizer files) and linking the run's final weight as `model.safetensors`; exclude the base shards and `model.safetensors.index.json`, otherwise `from_pretrained` looks for the absent base shards. jevstyle-sharp uses `weights-0.safetensors` and jevstyle-smooth `weights-1.safetensors` (read `checkpoints.json`; smooth's slot 0 is an intermediate step 342, slot 1 is the final step 396).

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/decision/venv/bin/jev-style serve \
  --release 2b-v4 --backend torch \
  --model-dir /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/hallu-eval/releases/jevstyle-sharp \
  --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8867
```

Health `http://127.0.0.1:8867/healthz` answered ok after 21 s. Port 8765 was held by the AWS SAML bridge during that run, hence 8867.

### Measured

2026-12-10, held-out test split 17,969 rows and cal split 12,090 rows, plus the 231 JevBench public items, from `hallu-eval/results.md` and `results.json`:

| Model | Size | Test acc | ECE raw | Brier raw | NLL raw | T | ECE fitted | Brier fitted | NLL fitted | JevBench acc | JevBench ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| jevstyle-sharp | 2B | 0.8561 | 0.0443 | 0.2115 | 0.3520 | 1.5169 | 0.0060 | 0.2054 | 0.3289 | 0.5281 | 0.1350 |
| jevstyle-smooth | 2B | 0.8536 | 0.0365 | 0.2119 | 0.3437 | 1.2659 | 0.0131 | 0.2082 | 0.3354 | 0.5498 | 0.1832 |
| decider-sharp | 2B | 0.8540 | 0.0036 | 0.2068 | 0.3307 | 1.0506 | 0.0052 | 0.2069 | 0.3307 | 0.6277 | 0.0964 |
| decider-smooth | 2B | 0.8433 | 0.0191 | 0.2168 | 0.3501 | 0.8920 | 0.0088 | 0.2162 | 0.3474 | 0.3550 | 0.5439 |
| jevstyle-brier-primary | 2B | 0.8560 | 0.0449 | 0.2113 | 0.3535 | 1.5540 | 0.0064 | 0.2054 | 0.3293 | 0.5455 | 0.1335 |
| base-qwen35-2b (Jev base) | 2B | 0.7031 | 0.0792 | 0.4077 | 0.5967 | 0.5707 | 0.0169 | 0.3923 | 0.5788 | not run | not run |
| base-qwen35-2b-base (decider base) | 2B | 0.7237 | 0.0183 | 0.3767 | 0.5629 | 1.1737 | 0.0167 | 0.3764 | 0.5602 | not run | not run |

Every arm and both bases are 2B: Qwen3.5-2B for the Jev-Style family and Qwen3.5-2B-Base for the decider family, about 4.3 GB bf16 on disk each.

Lift against the family base on the identical 17,969-row test split:

| Arm | Base | Delta accuracy | Delta ECE | Arm accuracy | Arm ECE | E01-H4 |
|---|---|---:|---:|---:|---:|---|
| jevstyle-sharp | base-qwen35-2b | +0.1530 | -0.0349 | 0.8561 | 0.0443 | Confirmed |
| jevstyle-smooth | base-qwen35-2b | +0.1505 | -0.0427 | 0.8536 | 0.0365 | Confirmed |
| decider-sharp | base-qwen35-2b-base | +0.1302 | -0.0147 | 0.8540 | 0.0036 | Confirmed |
| decider-smooth | base-qwen35-2b-base | +0.1196 | +0.0009 | 0.8433 | 0.0191 | Confirmed |
| jevstyle-brier-primary | base-qwen35-2b | +0.1529 | -0.0343 | 0.8560 | 0.0449 | Confirmed |

All five arms lift accuracy by 11.96 to 15.30 points, against the 2.0-point bar, with ECE at most 0.0449 against the 0.10 bar.

Unseen sources (in-source dev versus unseen-source test, E01-H7): jevstyle-sharp 0.8482 on the 6,000-row dev vs 0.8561 test, no drop; jevstyle-smooth 0.8432 vs 0.8536, no drop; decider-sharp 0.9767 on the 300-row in-task dev vs 0.8540 test, drop 0.1227; decider-smooth 0.9644 vs 0.8433, drop 0.1211. jevstyle-sharp is the better-transfer model.

Risk-coverage at the cal-picked threshold, applied unchanged to test:

| Model | cov@1% | err@1% | cov@5% | err@5% | cov@10% | err@10% |
|---|---:|---:|---:|---:|---:|---:|
| jevstyle-sharp | 0.1687 | 0.0059 | 0.6054 | 0.0416 | 0.8521 | 0.0978 |
| jevstyle-smooth | 0.1180 | 0.0080 | 0.5912 | 0.0428 | 0.8492 | 0.0995 |
| decider-sharp | 0.1429 | 0.0058 | 0.5829 | 0.0403 | 0.8506 | 0.0975 |
| decider-smooth | none | none | 0.4053 | 0.0283 | 0.8236 | 0.0951 |
| jevstyle-brier-primary | 0.1250 | 0.0040 | 0.5956 | 0.0413 | 0.8369 | 0.0941 |

The two bases reach no 1% or 5% threshold; base-qwen35-2b-base reaches only 0.0078 coverage at 10%.

Thresholds on the cal split (lowest cal confidence whose kept set meets the exact one-sided 95% Clopper-Pearson bound):

| Model | Target | Threshold | Cal n | Cal errors | Cal upper | Test coverage | Test errors | Test error rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| jevstyle-sharp | 1% | 0.9972 | 2,224 | 14 | 0.0098 | 0.1687 | 18 | 0.0059 |
| jevstyle-sharp | 5% | 0.9449 | 7,636 | 350 | 0.0500 | 0.6054 | 452 | 0.0416 |
| jevstyle-sharp | 10% | 0.7273 | 10,409 | 990 | 0.1000 | 0.8521 | 1498 | 0.0978 |
| decider-sharp | 1% | 0.9883 | 1,830 | 11 | 0.0099 | 0.1429 | 15 | 0.0058 |
| decider-sharp | 5% | 0.8808 | 7,306 | 330 | 0.0494 | 0.5829 | 422 | 0.0403 |
| decider-sharp | 10% | 0.6654 | 10,329 | 980 | 0.0998 | 0.8506 | 1491 | 0.0975 |

JevBench retention (E01-H6 and the choice trade): the specialist task costs general decision accuracy. Base Jev-Style 0.7489 with ECE 0.0799; jevstyle-sharp 0.5281 / 0.1350 (-0.2208); jevstyle-smooth 0.5498 / 0.1832 (-0.1991); jevstyle-brier-primary 0.5455 / 0.1335 (-0.2035); base decider-2b 0.7792 / 0.0841; decider-sharp 0.6277 / 0.0964 (-0.1515); decider-smooth 0.3550 / 0.5439 (-0.4242). Do not replace the primary with a specialist for general `choice` or `score` routing.

Family contrast (E01-H6): the point test ECE difference decider-sharp minus jevstyle-sharp is -0.0408 (0.003553 vs 0.044329); the bootstrap mean of the difference is -0.0394 with 95% percentile interval [-0.0443, -0.0337] over 1,000 resamples; accuracy does not separate them at the 2-point bar (0.8540 vs 0.8561, difference -0.0021).

### Hardware fit (24 GB)

All five arms are 2B and fit the 24 GB RTX PRO 4000 display card. The fit was proven on the Jev-Style 2B v4 build, not by serving each fine-tune arm on that card; the arms share the same architecture and weight footprint, so the same fit applies to the fine-tune arms.

- Jev-Style 2B v4 build on the 24 GB card: 231/231 items scored, p50 16.5 ms, nvidia-smi peak delta 2,197 MiB (lower bound), 8,069 MiB allocation upper bound, 13.74 GiB headroom (`twentyfour-gb/summary-jev-style-2b-v4-24gb.json`, `twentyfour-gb/fit.md`).
- decider-2b served at 13,399 MiB VRAM (`measure/results.md`).

### Traps

- The Jev-Style release dir must not carry `model.safetensors.index.json` when the fine-tuned weight is a single `model.safetensors`; with the index present, `from_pretrained` looks for the absent base shards.
- Check `checkpoints.json` for the final slot; smooth's `"latest": 1` is step 396, while slot 0 is the intermediate step 342.
- `require_fast_path: false` is required under transformers 5.27.0 because the archive's detector reads `None` from the kernel wrapper; the fla kernel is still in use, and only the optional `causal_conv1d` falls back.
- The prepared pool records `lang` as `"mixed"` because the adapter hardcodes it; per-row language is recoverable from the prepared rows by `id`.
- The fine-tune is a full fine-tune of a 2B model on one 96 GB card; the arms ran sequentially, and each appended `EXIT:0` to its log.

## Setup 2 - decider family, `decider.train`, sharp and smooth

Status: recorded - best calibration, weaker transfer; use when calibration dominates and traffic resembles the training sources.

### Train

Build the cache:

```
cd /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/decider && \
PYTHONPATH=/home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/decider \
/home/lab/workspace/learning/projects/gpu-benchmark/tmp/decision/venv/bin/python \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/finetune-setup/make_decider_cache.py \
  --prepared /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/prepared \
  --out /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/derived/decider-hallu/tasks.pkl
```

Train decider-sharp:

```
cd /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/decider && \
PYTHONPATH=/home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/decider \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
/home/lab/workspace/learning/projects/gpu-benchmark/tmp/decision/venv/bin/python \
  -m decider.train --model /home/lab/models/Qwen3.5-2B-Base \
  --data /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/derived/decider-hallu/tasks.pkl \
  --out /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/runs/decider-sharp \
  --epochs 1 --lr 1e-5 --warmup 10 --max_tokens 16384 --accum 2 --max_ctx 1536 \
  --max_options 255 --brier_w 0.1 --label_smooth 0.0 --eval_every 1000 --eval_limit 300 --seed 0
```

decider-smooth is the same command with `--label_smooth 0.05` and `--out .../runs/decider-smooth`. Both finished `EXIT:0` with 1,406 steps. The first launch omitted `--brier_w`, so `decider.train` used its default 0.0; the partially trained sharp arm was trashed, the smooth arm had not started, and both were relaunched with `--brier_w 0.1`, matching the v4 recipe's `brier_weight` 0.1.

### Serve the result

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  DECIDER_MODEL=/home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/runs/decider-sharp/model \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/decision/venv/bin/uvicorn \
  decider.serve:app --host 127.0.0.1 --port 8000
```

Health `http://127.0.0.1:8000/health` answered after 96 s (smooth 109 s). The run dirs are complete HF model dirs and serve in place; with no `decider_config.json` the server uses temperature 1.0, layout `plain`.

### Measured

- Test split: accuracy 0.8540, ECE 0.0036 raw and 0.0052 fitted at T 1.0506, Brier 0.2068, NLL 0.3307; the decider base is 0.7237 and 0.0183 ECE, so the arm lifts accuracy by 13.02 points.
- Calibration lead over jevstyle-sharp: point difference -0.0408 (0.003553 compared with 0.044329), and -0.0394 is the bootstrap mean of the difference with its 95 percentile interval [-0.0443, -0.0337] (E01-H6 Confirmed).
- Transfer: 0.9767 on the 300-row in-task dev against 0.8540 on the unseen-source test, a 12.27-point drop (E01-H7); jevstyle-sharp shows no drop. Choose decider-sharp only when the traffic resembles the training sources.
- JevBench retention: 0.6277 accuracy and 0.0964 ECE against base decider-2b's 0.7792 and 0.0841, a 15.15-point accuracy cost.

### Cross-validation (5 folds)

2026-12-10, the decider-sharp recipe on the fixed folds (`folds.json`, seed 20261209, k 5) over the 89,941 train+dev rows. Fold k's model was trained on the other four folds and scored on fold k.

| Fold | Rows | Accuracy | ECE | Brier | NLL |
|---|---:|---:|---:|---:|---:|
| 0 | 17,938 | 0.842959 | 0.010809 | 0.218190 | 0.346374 |
| 1 | 18,045 | 0.855860 | 0.003980 | 0.203487 | 0.325429 |
| 2 | 18,138 | 0.849212 | 0.014429 | 0.211231 | 0.337293 |
| 3 | 17,973 | 0.853280 | 0.011733 | 0.206542 | 0.329133 |
| 4 | 17,847 | 0.850619 | 0.007272 | 0.210157 | 0.336865 |
| Mean | - | 0.850386 | 0.009644 | 0.209922 | 0.335019 |
| SD (n-1) | - | 0.004872 | 0.004072 | 0.005545 | 0.008126 |
| Pooled | 89,941 | 0.850391 | 0.009363 | 0.209915 | 0.335008 |

The SD row is the sample standard deviation (n-1) across the five folds; the pooled row scores all five folds' items and predictions in one `decision_bench.evaluate` call. Numbers and per-fold artifacts: `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/cv-eval/cv-results.md`, `metrics-cv-fold-<k>.json` and `predictions-cv-fold-<k>.jsonl`.

### Traps

- `decider.train` defaults `brier_w` to 0.0; pass `--brier_w 0.1` explicitly or the loss differs from the v4 recipe.
- decider serves probabilities rounded to 4 decimals; vectors can sum to 0.9999 or 1.0002, so renormalise before scoring.
- decider-smooth's training log shows `ce inf` in all 70 logged train lines; the served model is finite and reaches 0.8433 on the hallucination test, but its general decisions are unusable: JevBench accuracy 0.3550, choice-type accuracy 37/139, and 84 of 231 gold options round to 0.0000. Do not use it for general decisions.
- The fine-tuned decider dirs carry no `decider_config.json` and no `vision/`; text-only serving needs neither. Do not add a temperature map unless it is fitted for this model: decider's shipped noul default of 0.05 is wrong for decider-2b, whose fitted noul temperature is 3.185.
- One server at a time per card; the decider holds 12,729 MiB at rest on the 72 GB card.

## Setup 3 - Quantized serving (E02), decider and Jev-Style runtimes, PRO 6000 and PRO 5000

Status: recorded - decider-sharp FP8 native is the fastest 8-bit arm (p50 18.90 ms, 0.1169-point drop); jevstyle-sharp NF4 is the 4-bit arm with the smallest drop (0.2560 points, p50 22.27 ms); decider-sharp NF4 and AWQ are not recommended (outside the E02-H10 bounds, see [Tested, no gain](#tested-no-gain)).

### Serve

`<quant>` is `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/quant`. Every arm except GPTQ and AWQ quantizes the bf16 checkpoint at load; the GPTQ and AWQ checkpoints (1.73 GB each) are built by `<quant>/build_gptq.py` and `<quant>/build_awq.py` from the bf16 decider-sharp dir with 256 cal-split rows. Commands from `<quant>/smoke-decider-fp8-native.json` and `<quant>/smoke-jevstyle-nf4.json`:

```
cd /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/decider && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  DECIDER_MODEL=/home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/runs/decider-sharp/model \
  DECIDER_FP8=1 \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/decision/venv/bin/uvicorn \
  decider.serve:app --host 127.0.0.1 --port 8031
```

```
cd /home/lab/workspace/learning/projects/gpu-benchmark && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 JEV_QUANT=nf4 \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/decision/venv/bin/python \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/quant/jev_quant_serve.py \
  serve --release 2b-v4 --backend torch \
  --model-dir /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/hallu-eval/releases/jevstyle-sharp \
  --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8041
```

The other arms change only the entry point, the model dir and the arm environment (from `<quant>/admitted.json` and each `<quant>/smoke-<arm>.json` `serve_command`):

| Arm | Entry point | Model dir | Arm environment and flags |
|---|---|---|---|
| decider-fp8-native | `uvicorn decider.serve:app` | `runs/decider-sharp/model` | `DECIDER_FP8=1` |
| decider-fp8-vllm | `uvicorn decider.serve_vllm:app` | `runs/decider-sharp/model` | `DECIDER_VLLM_QUANTIZATION=fp8` |
| decider-torchao-int8w8a16 | `uvicorn decider.serve:app` | `runs/decider-sharp/model` | `DECIDER_QUANT=torchao-int8w8a16` |
| decider-torchao-mxfp8 | `uvicorn decider.serve:app` | `runs/decider-sharp/model` | `DECIDER_QUANT=torchao-mxfp8` |
| decider-torchao-nvfp4 | `uvicorn decider.serve:app` | `runs/decider-sharp/model` | `DECIDER_QUANT=torchao-nvfp4` |
| decider-gptq | `uvicorn decider.serve:app` | `<quant>/gptq/decider-sharp` | `DECIDER_QUANT=gptq GPTQ_BYPASS_SAFETY_CHECKS=1 DECIDER_WARMUP=0` |
| decider-nf4 | `uvicorn decider.serve:app` | `runs/decider-sharp/model` | `DECIDER_QUANT=nf4` |
| decider-awq | `uvicorn decider.serve:app` | `<quant>/awq/decider-sharp` | `DECIDER_QUANT=awq GPTQ_BYPASS_SAFETY_CHECKS=1 CUDA_HOME=/usr/local/cuda CUDA_PATH=<quant>/cuda-shim CUDA_INC_PATH=<quant>/cuda-shim/include` |
| jevstyle-torchao-int8w8a8 | `<quant>/jev_quant_serve.py serve` | `hallu-eval/releases/jevstyle-sharp` | `JEV_QUANT=torchao-int8w8a8`, `--cuda-graphs off` |
| jevstyle-nf4 | `<quant>/jev_quant_serve.py serve` | `hallu-eval/releases/jevstyle-sharp` | `JEV_QUANT=nf4` |
| jevstyle-torchao-nvfp4 | `<quant>/jev_quant_serve.py serve` | `hallu-eval/releases/jevstyle-sharp` | `JEV_QUANT=torchao-nvfp4` |

`runs/` is `data/external/decision-finetune-hallu/runs/` and `hallu-eval/` is `tmp/workflows/decision-models/hallu-eval/`, both under the repository root. Health is `/health` on the decider and `/healthz` on the Jev-Style wrapper.

### Measured

2026-12-10, held-out test split 17,969 rows and cal split 12,090 rows (every arm scored every row, 0 failures), temperature fitted on cal, from `<quant>/results.md` and `results.json` (E02-H9, E02-H10, E02-H12). Drops are against the bf16 controls read at full precision from `hallu-eval/results.json`: decider-sharp accuracy 0.8539707273637932 and raw ECE 0.003553130391220182, jevstyle-sharp 0.8560854805498358 and 0.04432897487485978. The drop column is accuracy points / raw ECE change; positive means the arm is worse. p50 is single-request latency on the test split.

decider runtime, RTX PRO 6000 96 GB (nvidia-smi index 1):

| Arm | Technique and library version | Bits | Test acc | Raw ECE | Fitted ECE (T) | Brier | NLL | p50 ms | Drop vs bf16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| decider-fp8-native | FP8 W8A8, EngineV2 `convert_to_fp8`, torch 2.14.0+cu130 | 8 | 0.852802 | 0.004274 | 0.006087 (1.037357) | 0.208180 | 0.332626 | 18.90 | 0.1169 / +0.000721 |
| decider-fp8-vllm | FP8 W8A8, vLLM online quantization, vllm 0.35.0rc1.dev648+gd27e3d87f | 8 | 0.853971 | 0.003683 | 0.006267 (1.049771) | 0.207371 | 0.331619 | 32.28 | 0.0000 / +0.000130 |
| decider-torchao-int8w8a16 | int8 weight-only (W8A16), torchao 0.18.0 `Int8WeightOnlyConfig` | 8 | 0.853804 | 0.004108 | 0.005943 (1.055104) | 0.206984 | 0.331058 | 23.58 | 0.0167 / +0.000555 |
| decider-torchao-mxfp8 | MXFP8 weights and activations, block 32, torchao 0.18.0 `MXDynamicActivationMXWeightConfig` | 8 | 0.853526 | 0.004417 | 0.005686 (1.042136) | 0.207845 | 0.332296 | 27.99 | 0.0445 / +0.000864 |
| decider-torchao-nvfp4 | NVFP4 weight-only, block 16, torchao 0.18.0 `NVFP4WeightOnlyConfig` | 4 | 0.848851 | 0.015502 | 0.014727 (1.041847) | 0.220931 | 0.352554 | 76.82 | 0.5120 / +0.011949 |
| decider-gptq | GPTQ, group 128, gptqmodel 7.14.0, 256 cal rows; eager, 0 CUDA graphs | 4 | 0.849018 | 0.017210 | 0.007701 (1.176593) | 0.218762 | 0.350839 | 153.69 | 0.4953 / +0.013657 |
| decider-nf4 | NF4 with double quantization, bitsandbytes 0.50.2 | 4 | 0.832434 | 0.032313 | 0.021959 (1.319663) | 0.243505 | 0.391268 | 19.41 | 2.1537 / +0.028760 |
| decider-awq | AWQ, group 128, gemm, gptqmodel 7.14.0, 256 cal rows | 4 | 0.823919 | 0.040656 | 0.021271 (1.430667) | 0.256868 | 0.414440 | 36.67 | 3.0052 / +0.037103 |

Jev-Style runtime, RTX PRO 5000 72 GB (nvidia-smi index 2):

| Arm | Technique and library version | Bits | Test acc | Raw ECE | Fitted ECE (T) | Brier | NLL | p50 ms | Drop vs bf16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| jevstyle-torchao-int8w8a8 | int8 dynamic activations and int8 weights (W8A8), torchao 0.18.0 `Int8DynamicActivationInt8WeightConfig`; `--cuda-graphs off` | 8 | 0.855139 | 0.043733 | 0.005194 (1.506309) | 0.211349 | 0.351228 | 787.87 | 0.0946 / -0.000596 |
| jevstyle-nf4 | NF4 with double quantization, bitsandbytes 0.50.2 | 4 | 0.853526 | 0.044706 | 0.005651 (1.498296) | 0.212317 | 0.351903 | 22.27 | 0.2560 / +0.000378 |
| jevstyle-torchao-nvfp4 | NVFP4 weight-only, block 16, torchao 0.18.0 `NVFP4WeightOnlyConfig` | 4 | 0.852635 | 0.045576 | 0.002345 (1.509115) | 0.214264 | 0.356466 | 96.60 | 0.3450 / +0.001247 |

decider-gptq and jevstyle-torchao-int8w8a8 ran with CUDA graphs off (GPTQ eager with `DECIDER_WARMUP=0` and 0 graphs, the int8 arm with `--cuda-graphs off`), so their p50 (153.69 ms and 787.87 ms) is not comparable with the graph-enabled arms; their accuracy and calibration numbers stand.

- 8-bit: every arm stays within 1.0 accuracy point and +0.01 raw ECE; the worst drop is 0.1169 points and the worst raw ECE rise +0.000864 (E02-H9 Confirmed)
- 4-bit: decider NVFP4 and GPTQ and jevstyle NF4 and NVFP4 stay within 2.0 points and +0.02 raw ECE (E02-H10 Confirmed); decider NF4 (2.1537 points, +0.028760) and AWQ (3.0052, +0.037103) leave the bounds, so the first arms out of bounds are weight-only (E02-H12 Refuted)
- VRAM at load was not recorded in this sweep

### Traps

- `DECIDER_QUANT` exists only in the campaign patch of `decider/model.py` in the checkout `data/external/decision-finetune/decider` (Patch 1 in `<quant>/install.md`); start uvicorn from that checkout, because the decider-ai 1.10.0 copy in site-packages is unpatched and ignores `DECIDER_QUANT` without an error. `JEV_QUANT` exists only in the wrapper `<quant>/jev_quant_serve.py` (Patch 2); the plain `jev-style serve` command ignores it.
- torchao 0.18.0 int8 dynamic activation synchronizes the stream during CUDA graph capture (`cudaErrorStreamCaptureUnsupported`, 900): the Jev-Style arm serves only with `--cuda-graphs off`, and the decider arm cannot serve because EngineV2 always captures graphs.
- Every available gptqmodel kernel fails inside EngineV2 graph capture (`Cannot copy between CPU and CUDA tensors during CUDA graph capture`); `DECIDER_WARMUP=0` seals the engine with 0 graphs and the GPTQ arm runs eager.
- gptqmodel 7.14.0 refuses torch 2.14.0+cu130 over advisory GHSA-v32g-mr63-3j83; GPTQ and AWQ need `GPTQ_BYPASS_SAFETY_CHECKS=1`, and torch stays at 2.14.0+cu130. The GPTQ load also needs optimum 2.3.1 installed with `--no-deps`.
- The AWQ CUDA op JIT build needs the `<quant>/cuda-shim` CUDA home, because system nvcc 13.5 ships no `cusparse.h` or `cusolverDn.h` for the CUDA 13.0 headers torch injects. The AWQ checkpoint config must list `linear_attn.in_proj_a` and `linear_attn.in_proj_b` in `modules_to_not_convert`; without it every row returned HTTP 500 with NaN.

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| Label smoothing 0.05 | jevstyle-smooth ECE 0.0365 vs 0.0443 at -0.25 accuracy points (0.8536 vs 0.8561); decider-smooth ECE 0.0191 vs 0.0036 at -1.07 points (0.8433 vs 0.8540) and JevBench 0.3550 | E01-H5 | Refuted - smoothing lowered ECE only in the Jev-Style family and cost 1.07 accuracy points in the decider family |
| Brier-primary RLCD approximation (`brier_weight` 1.0) | accuracy 0.8560 vs 0.8561, ECE 0.0449 vs 0.0443, fitted ECE 0.0064 vs 0.0060, JevBench 0.5455 vs 0.5281; risk coverage at 1/5/10% 0.125/0.596/0.837 vs 0.169/0.605/0.852 | E01-H8 | Refuted - ECE was 0.0006 above the sharp arm at equal accuracy; it is an approximation of RLCD, not a reproduction |
| decider-sharp NF4 4-bit (bitsandbytes 0.50.2, `DECIDER_QUANT=nf4`) | accuracy 0.832434, drop 2.1537 points, raw ECE 0.032313 (+0.028760), fitted ECE 0.021959, p50 19.41 ms | E02-H10, E02-H12 | Not recommended - outside the 2.0-point and +0.02 raw ECE bounds; the same technique on jevstyle-sharp holds at 0.2560 points |
| decider-sharp AWQ 4-bit (gptqmodel 7.14.0, group 128, gemm) | accuracy 0.823919, drop 3.0052 points, raw ECE 0.040656 (+0.037103), fitted ECE 0.021271, p50 36.67 ms | E02-H10, E02-H12 | Not recommended - outside both bounds |

## Under test

| Hypothesis | Lever | Control setup | Bar |
|---|---|---|---|
| E02-H11 quant-smoothquant, run wf_4293a515-66f | SmoothQuant-style per-channel smoothing folded in bf16 into the weights, alpha over a small grid, then the same arm quantizer | the unsmoothed arm at the same bit width (Setup 3) | the smoothed arm's accuracy drop or ECE drop at most half the unsmoothed arm's on both models |

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| decider-smooth for general decisions | non-finite training CE; JevBench 0.3550 and 84 of 231 option probabilities round to 0.0000 | none (serving defect, recorded in results.md) |
| Full-size in-source dev split for the Jev-Style arms | the in-task dev estimate used 6,000 rows for Jev-Style and 300 rows for decider, so the decider's in-source figure is the weaker estimate | E01-H7 |
| Full fine-tune of the 27B or 35B classes | does not fit the campaign's one-card fine-tuning scope | none |
| decider-torchao-int8w8a8, int8 W8A8 (failed) | torchao 0.18.0 Int8DynamicActivationInt8WeightConfig calls input.__repr__() in safe_int_mm, which synchronizes the stream during EngineV2 CUDA graph capture: cudaErrorStreamCaptureUnsupported (900); the decider engine always captures graphs and exposes no toggle. | E02-H9 |
| decider-torchao-mxfp4, MXFP4 weights and activations (failed) | NotImplementedError 'MXFP4 scaling only supported in CUDA for B200/B300' raised at the first scaled matmul during warmup on sm_120. | E02-H12 |
| decider-gguf-q8_0 (skipped) | No HTTP serving entry point loads GGUFEngine; the three decider FastAPI apps serve EngineV2, engine.Engine and vLLM, and GGUFEngine is reachable only from the infer.py CLI. | E02-H9 |
| decider-gguf-q4_k_m (skipped) | Same missing GGUF HTTP entry point; additionally convert_hf_to_gguf.py cannot emit Q4_K_M and the llama-quantize binary is not built. | E02-H10 |
| jevstyle-gguf-q8_0 (skipped) | The jevstyle release ships no jev_style_decision_gguf.py runtime and no scorer build; the gguf backend fails with FileNotFoundError before model load. | E02-H9 |
| jevstyle-gguf-q4_k_m (skipped) | Same missing GGUF runtime and scorer build; additionally the llama-quantize binary is not built. | E02-H10 |

## Sources

- `tmp/workflows/decision-models/hallu-eval/results.md` and `results.json` - all test, fitted, lift, risk-coverage and JevBench numbers
- `data/external/decision-finetune-hallu/prepared/manifest.json` - dataset rules, licences, splits and file hashes
- `tmp/workflows/decision-models/hallu-data/data.md`, `fix2.md` and `checkpoint-fix2.json` - build report, leakage fix and cache records
- `tmp/workflows/decision-models/hallu-train/configs/`, `launch-jevstyle.json`, `launch-decider.json`, `checkpoint-fix-decider.json`, `launch-brier.json` - configs and exact commands
- `tmp/workflows/decision-models/hallu-eval/prepare.md`, `run.md` and `run_model.sh` - release assembly, serving commands and health waits
- `data/external/decision-finetune-hallu/runs/*/train.log` and `config.resolved.json` - hyperparameters and run completion
- `tmp/workflows/decision-models/quant/results.md` and `results.json` - every quantized-arm number and the excluded arms with their reasons (regenerated by `quant/aggregate_gen.py`, record `quant/records-fix.json`); `quant/admitted.json`, `quant/smoke-<arm>.json` and `quant/install.md` - serve commands, environments and patches
- [docs/experiments/decision-models-experiments.md](../../experiments/decision-models-experiments.md) - E01-H4 to E01-H8, E02-H9 to E02-H12
- [docs/recipes/models/jev-style-2b-decision-v4.md](jev-style-2b-decision-v4.md) - the base model recipe and the general-decision serving setup
