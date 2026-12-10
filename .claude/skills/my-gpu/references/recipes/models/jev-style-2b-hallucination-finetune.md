# Jev-Style 2B hallucination detector (fine-tune) on this rig

This recipe fine-tunes a 2B-class decision model for binary claim support over retrieved evidence, the hallucination-detection task. The training data is the groundrails hallucination pool: 120,000 rows from six corpora, 16 languages, MIT and CC-BY-4.0 only, split by leakage component into 72,003 train, 17,938 dev, 12,090 cal and 17,969 test rows. Five arms were trained; jevstyle-sharp is the best transfer model (test accuracy 0.8561, ECE 0.0443, +15.30 points over its base, no unseen-source drop) and decider-sharp the best calibrated (accuracy 0.8540, ECE 0.0036, -12.3-point unseen-source drop). Both trade general decision accuracy for the specialist task. Last changed: 2026-12-10.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Binary claim support, best transfer to unseen sources | Setup 1 - jevstyle-sharp, Jev-Style 2B v4 recipe, sharp labels | test accuracy 0.8561, ECE 0.0443, Brier 0.2115, NLL 0.3520, fitted ECE 0.0060; JevBench 0.5281; no unseen-source drop | E01-H4: held-out accuracy at least +2.0 points over the family base and ECE <= 0.10 | [Setup 1](#setup-1---jev-style-family-macjevtraincli-sharp-and-smooth) |
| Binary claim support, best calibration | Setup 2 - decider-sharp, decider-2b recipe, sharp labels | test accuracy 0.8540, ECE 0.0036, Brier 0.2068, NLL 0.3307, fitted ECE 0.0052; JevBench 0.6277; unseen-source drop 0.1227 | same bar | [Setup 2](#setup-2---decider-family-decidertrain-sharp-and-smooth) |
| Smoothed variants (0.05) | Setup 1 and 2, smoothed label arms | jevstyle-smooth ECE 0.0365 at -0.25 accuracy points; decider-smooth ECE 0.0191 at -1.07 points | E01-H5: lower ECE with at most 1.0 point accuracy loss | [Tested, no gain](#tested-no-gain) |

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

### Traps

- `decider.train` defaults `brier_w` to 0.0; pass `--brier_w 0.1` explicitly or the loss differs from the v4 recipe.
- decider serves probabilities rounded to 4 decimals; vectors can sum to 0.9999 or 1.0002, so renormalise before scoring.
- decider-smooth's training log shows `ce inf` in all 70 logged train lines; the served model is finite and reaches 0.8433 on the hallucination test, but its general decisions are unusable: JevBench accuracy 0.3550, choice-type accuracy 37/139, and 84 of 231 gold options round to 0.0000. Do not use it for general decisions.
- The fine-tuned decider dirs carry no `decider_config.json` and no `vision/`; text-only serving needs neither. Do not add a temperature map unless it is fitted for this model: decider's shipped noul default of 0.05 is wrong for decider-2b, whose fitted noul temperature is 3.185.
- One server at a time per card; the decider holds 12,729 MiB at rest on the 72 GB card.

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| Label smoothing 0.05 | jevstyle-smooth ECE 0.0365 vs 0.0443 at -0.25 accuracy points (0.8536 vs 0.8561); decider-smooth ECE 0.0191 vs 0.0036 at -1.07 points (0.8433 vs 0.8540) and JevBench 0.3550 | E01-H5 | Refuted - smoothing lowered ECE only in the Jev-Style family and cost 1.07 accuracy points in the decider family |
| Brier-primary RLCD approximation (`brier_weight` 1.0) | accuracy 0.8560 vs 0.8561, ECE 0.0449 vs 0.0443, fitted ECE 0.0064 vs 0.0060, JevBench 0.5455 vs 0.5281; risk coverage at 1/5/10% 0.125/0.596/0.837 vs 0.169/0.605/0.852 | E01-H8 | Refuted - ECE was 0.0006 above the sharp arm at equal accuracy; it is an approximation of RLCD, not a reproduction |

## Under test

None - every arm registered for this dataset has a verdict.

## Not measured or blocked

| Setup | Reason | Hypothesis |
|---|---|---|
| decider-smooth for general decisions | non-finite training CE; JevBench 0.3550 and 84 of 231 option probabilities round to 0.0000 | none (serving defect, recorded in results.md) |
| Full-size in-source dev split for the Jev-Style arms | the in-task dev estimate used 6,000 rows for Jev-Style and 300 rows for decider, so the decider's in-source figure is the weaker estimate | E01-H7 |
| Full fine-tune of the 27B or 35B classes | does not fit the campaign's one-card fine-tuning scope | none |

## Sources

- `tmp/workflows/decision-models/hallu-eval/results.md` and `results.json` - all test, fitted, lift, risk-coverage and JevBench numbers
- `data/external/decision-finetune-hallu/prepared/manifest.json` - dataset rules, licences, splits and file hashes
- `tmp/workflows/decision-models/hallu-data/data.md`, `fix2.md` and `checkpoint-fix2.json` - build report, leakage fix and cache records
- `tmp/workflows/decision-models/hallu-train/configs/`, `launch-jevstyle.json`, `launch-decider.json`, `checkpoint-fix-decider.json`, `launch-brier.json` - configs and exact commands
- `tmp/workflows/decision-models/hallu-eval/prepare.md`, `run.md` and `run_model.sh` - release assembly, serving commands and health waits
- `data/external/decision-finetune-hallu/runs/*/train.log` and `config.resolved.json` - hyperparameters and run completion
- [docs/experiments/decision-models-experiments.md](../../experiments/decision-models-experiments.md) - E01-H4 to E01-H8
- [docs/recipes/models/jev-style-2b-decision-v4.md](jev-style-2b-decision-v4.md) - the base model recipe and the general-decision serving setup
