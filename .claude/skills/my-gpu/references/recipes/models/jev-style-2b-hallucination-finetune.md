---
name: jev-style-2b-hallucination-finetune
description: "Use when a hallucination detection specialist, binary claim support against retrieved evidence, fine-tuning a 2B decision model, or hallucination checks on the CPU only with the smallest working build are needed: jevstyle-sharp and decider-sharp fine-tunes of Jev-Style 2B on the groundrails pool, FP8, NF4 and NVFP4 serving, and the 0.95 GB GGUF on ik_llama.cpp."
---

# Jev-Style 2B hallucination detector (fine-tune) on this rig

This recipe fine-tunes a 2B-class decision model for binary claim support over retrieved evidence, the hallucination-detection task. The training data is the groundrails hallucination pool: 120,000 rows from six corpora, 16 languages, MIT and CC-BY-4.0 only, split by leakage component into 72,003 train, 17,938 dev, 12,090 cal and 17,969 test rows. Five arms were trained; jevstyle-sharp is the best transfer model (test accuracy 0.8561, ECE 0.0443, +15.30 points over its base, no unseen-source drop) and decider-sharp the best calibrated (accuracy 0.8540, ECE 0.0036, -12.3-point unseen-source drop). Both trade general decision accuracy for the specialist task. Without a GPU both serve on the native torch CPU runtime at float32: jevstyle-sharp p50 1,277.36 ms and p90 2,542.47 ms, decider-sharp p50 1,407.08 ms and p90 3,910.20 ms over the 17,969 test rows, with accuracy and raw ECE inside the GPU controls' bounds, 32 threads, 8.52 s cold start and 8.24 to 9.49 GiB resident. The smallest jevstyle-sharp build that still works keeps its 186 decoder linears at post-training int4 and its token embedding at Q2_K in a 0.95 GB text-only GGUF: on the CPU through ik_llama.cpp it scores accuracy 0.851188 and raw ECE 0.046452 on the 17,969 test rows, at p50 453.56 ms and p90 902.63 ms over a 2,000-row latency sample at 32 threads, below half the float32 torch p50; no 2-bit or 1.25-bit build reached the accuracy floor. Last changed: 2026-12-15.

## Pick

| Workload | Setup | Measured here | Target or bar | Section |
|---|---|---|---|---|
| Binary claim support, best transfer to unseen sources | Setup 1 - jevstyle-sharp, Jev-Style 2B v4 recipe, sharp labels | test accuracy 0.8561, ECE 0.0443, Brier 0.2115, NLL 0.3520, fitted ECE 0.0060; JevBench 0.5281; no unseen-source drop | E01-H4: held-out accuracy at least +2.0 points over the family base and ECE <= 0.10 | [Setup 1](#setup-1---jev-style-family-macjevtraincli-sharp-and-smooth) |
| Binary claim support, best calibration | Setup 2 - decider-sharp, decider-2b recipe, sharp labels | test accuracy 0.8540, ECE 0.0036, Brier 0.2068, NLL 0.3307, fitted ECE 0.0052; JevBench 0.6277; unseen-source drop 0.1227 | same bar | [Setup 2](#setup-2---decider-family-decidertrain-sharp-and-smooth) |
| Smoothed variants (0.05) | Setup 1 and 2, smoothed label arms | jevstyle-smooth ECE 0.0365 at -0.25 accuracy points; decider-smooth ECE 0.0191 at -1.07 points | E01-H5: lower ECE with at most 1.0 point accuracy loss | [Tested, no gain](#tested-no-gain) |
| Binary claim support, fastest 8-bit serving | Setup 3 - decider-sharp FP8 W8A8, native engine (`DECIDER_FP8=1`) | test accuracy 0.852802, raw ECE 0.004274, fitted ECE 0.006087, p50 18.90 ms; drop 0.1169 points and +0.000721 raw ECE against bf16 | E02-H9: accuracy within 1.0 point and raw ECE within +0.01 of bf16 | [Setup 3](#setup-3---quantized-serving-e02-decider-and-jev-style-runtimes-pro-6000-and-pro-5000) |
| Binary claim support, smallest accuracy drop within the E02-H10 bounds (4-bit weights) | Setup 3 - jevstyle-sharp NF4 (bitsandbytes 0.50.2, `JEV_QUANT=nf4`) | test accuracy 0.853526, raw ECE 0.044706, fitted ECE 0.005651, p50 22.27 ms; drop 0.2560 points and +0.000378 raw ECE, the smallest 4-bit drop and the fastest in-bounds 4-bit p50; VRAM at load 4186 MiB on card 2 (RTX PRO 5000 72 GB) | E02-H10: accuracy within 2.0 points and raw ECE within +0.02 of bf16 | [Setup 3](#setup-3---quantized-serving-e02-decider-and-jev-style-runtimes-pro-6000-and-pro-5000) |
| Binary claim support, most aggressive in-bounds footprint (4-bit weights) | Setup 3 - decider-sharp NVFP4 (`decider-torchao-nvfp4`, NVFP4 weight-only block 16, torchao 0.18.0 `NVFP4WeightOnlyConfig`, `DECIDER_QUANT=torchao-nvfp4 uvicorn decider.serve:app`, model dir `models/decider-sharp`) | test accuracy 0.848851, raw ECE 0.015502, fitted ECE 0.014727 (T 1.041847), Brier 0.220931, NLL 0.352554, p50 76.82 ms; drop 0.5120 points and +0.011949 raw ECE against bf16 (accuracy 0.8540, raw ECE 0.0036) | E02-H10: accuracy within 2.0 points and raw ECE within +0.02 of bf16 | [Setup 3](#setup-3---quantized-serving-e02-decider-and-jev-style-runtimes-pro-6000-and-pro-5000) |
| Binary claim support without a GPU, smallest working build | Setup 7 - jevstyle-sharp with PTQ int4 decoder linears as Q4_0 and a Q2_K token embedding, 0.95 GB text-only GGUF, ik_llama.cpp 84f7631a block scorer, 32 threads, `--rtr` | accuracy 0.851188, raw ECE 0.046452, 17,969 of 17,969 rows scored; p50 453.56 ms, p90 902.63 ms over the 2,000-row latency sample | floors: accuracy at least 0.836085 and raw ECE at most 0.064329 (bf16 moved by 0.02); E06-H37: accuracy within 0.005 and raw ECE within +0.01 of the GPU simulation of the same build, p50 at most 638.68 ms (half the Setup 5 p50) | [Setup 7](#setup-7---cpu-only-serving-e06-ik_llamacpp-84f7631a-095-gb-gguf-block-scorer) |
| Binary claim support without a GPU, float32 torch (decider-sharp, or jevstyle-sharp unquantized) | Setup 5 - native torch CPU float32, jev-style 0.6.3 for jevstyle-sharp and decider-ai 1.10.0 for decider-sharp, 32 threads | jevstyle-sharp p50 1,277.36 ms, p90 2,542.47 ms, accuracy 0.8564, raw ECE 0.0446; decider-sharp p50 1,407.08 ms, p90 3,910.20 ms, accuracy 0.8543, raw ECE 0.0035; 17,969 of 17,969 rows scored each | E04-H20: p50 at most 5,000 ms, p90 at most 20,000 ms, accuracy within 0.5 points and raw ECE within +0.01 of the bf16 control | [Setup 5](#setup-5---cpu-only-serving-e04-native-torch-float32) |
| Binary claim support, basal-3.0-mini arm (highest basal accuracy) | Setup 4 - basal-3.0-mini full-data combine build (`models/basal-3.0-mini-hallu-full-combine`), merged bf16, `basal-serve --no-calibration` | test accuracy 0.851244, raw Brier 0.229727, fitted Brier 0.212413 at T 1.682456, fitted ECE 0.028703; JevBench 0.757576; +1.46 points over the sharp arm, paired 95% CI +0.009962 to +0.019534; below jevstyle-sharp 0.8561 and decider-sharp 0.8540 | E03-H30: Refuted on the pre-registered JevBench floor (accuracy 0.757576 against 0.7692); accepted by the Star Colonel 2026-12-14; not for general decision routing | [Setup 4](#setup-4---basal-30-two-way-lora-fine-tune-train_basalpy-and-basal-serve-mini-on-one-rtx-pro-6000) |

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
- Base checkpoints - `models/Qwen3.5-2B` for the Jev-Style family and `models/Qwen3.5-2B-Base` for the decider family, both downloaded and manifest-verified 2026-12-09; their own baselines on this split are 0.7031 and 0.7237 accuracy. Outputs are full HF model dirs under `data/external/decision-finetune-hallu/runs/<arm>/`; the Jev-Style arms are assembled for serving under `tmp/workflows/decision-models/hallu-eval/releases/<arm>`.
- Quantized and CPU builds of jevstyle-sharp (E06) - QAT releases `models/jevstyle-sharp-qat-int4`, `models/jevstyle-sharp-qat-int2` and `models/jevstyle-sharp-qat-int1p25` (the non-weight files of `models/jevstyle-sharp` plus the step-396 bf16 latent weights; the deployed grid is derived from them at load); `models/jevstyle-sharp-gguf/jevstyle-sharp-ptq-int4-emb-Q2_K.gguf`, 952,180,992 bytes, the Setup 7 build, with its writer proof `.proof.json`; `models/jevstyle-sharp-gguf/jevstyle-sharp-ptq-int4-Q4_0-embd-bf16.gguf`, 1,802,428,672 bytes, the same linears with the bf16 embedding. The GGUFs are text only: the 331,416,576-parameter vision tower and the MTP head are left out, and 0 of 17,969 test and 0 of 12,090 cal rows carry images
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
/home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/python \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/finetune-setup/make_macjev_pool.py \
  --prepared /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/prepared \
  --out /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/derived/macjev-hallu \
  --base models/Qwen3.5-2B
```

Train jevstyle-sharp:

```
cd /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/jevstyle-code/extracted && \
PYTHONPATH=src CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
/home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/python \
  -m macjev.train.cli \
  --config /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/hallu-train/configs/jevstyle-sharp.json \
  --run /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/runs/jevstyle-sharp
```

jevstyle-smooth is the same command with `configs/jevstyle-smooth.json` and `runs/jevstyle-smooth`. Both configs extend `configs/v4/main_v4.json` and set `name`, `model.base` to `models/Qwen3.5-2B`, an explicit `seed: 0`, `require_fast_path: false` (the archive's fast-path detector cannot read the transformers 5.27 kernel wrapper), `data.pool_dir`, `data.quota_mode: passes`, `data.passes: 1.0`, `selection.mode: final` and `loss.label_smoothing` (0.0 sharp or 0.05 smooth). Both runs finished `EXIT:0`; jevstyle-sharp trained 396 steps and 51,877,128 tokens.
- Train on one 96 GB card: the arms ran on nvidia-smi index 1 with 93.87 GiB free at the gate; a 40 GiB floor is enough.
- The Brier-primary test arm (E01-H8) uses the same setup with `loss.brier_weight` 1.0 and `loss.label_smoothing` 0.0; its command is the sharp command with `configs/jevstyle-brier.json` and `--run .../runs/jevstyle-brier-primary`.

### Serve the result

Assemble a release dir by copying every non-weight file from `models/Jev-Style-2B-Decision-v4` (including `jev_style_decision.py`, `macjev_readout.json`, `src/macjev/` and the tokenizer files) and linking the run's final weight as `model.safetensors`; exclude the base shards and `model.safetensors.index.json`, otherwise `from_pretrained` looks for the absent base shards. jevstyle-sharp uses `weights-0.safetensors` and jevstyle-smooth `weights-1.safetensors` (read `checkpoints.json`; smooth's slot 0 is an intermediate step 342, slot 1 is the final step 396).

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/jev-style serve \
  --release 2b-v4 --backend torch \
  --model-dir /home/lab/workspace/learning/projects/gpu-benchmark/models/jevstyle-sharp \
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

### Cross-validation (5 folds)

2026-12-11, the jevstyle-sharp recipe on the fixed folds (`folds.json`, seed 20261209, k 5) over the 89,941 train+dev rows. Fold k's model was trained on the other four folds and scored on fold k.

| Fold | Rows | Accuracy | ECE | Brier | NLL |
|---|---:|---:|---:|---:|---:|
| 0 | 17,938 | 0.847029 | 0.053806 | 0.223117 | 0.374963 |
| 1 | 18,045 | 0.863231 | 0.042429 | 0.199525 | 0.338549 |
| 2 | 18,138 | 0.853402 | 0.040338 | 0.210695 | 0.346873 |
| 3 | 17,973 | 0.853391 | 0.036515 | 0.210239 | 0.339964 |
| 4 | 17,847 | 0.853309 | 0.035803 | 0.208066 | 0.340105 |
| Mean | - | 0.854072 | 0.041778 | 0.210329 | 0.348091 |
| SD (n-1) | - | 0.005809 | 0.007255 | 0.008449 | 0.015366 |
| Pooled | 89,941 | 0.854082 | 0.041780 | 0.210319 | 0.348082 |

The SD row is the sample standard deviation (n-1) across the five folds; the pooled row scores all five folds' items and predictions in one `decision_bench.evaluate` call. The paired comparison with decider-sharp on the same held-out rows puts jevstyle-sharp's accuracy 0.003686 higher on average (SD 0.002634 across the five differences, all positive, from 0.000111 to 0.007370) and its ECE 0.032134 higher on average. Numbers and per-fold artifacts: `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/cv-jevstyle/cv-results.md`, `metrics-cv-fold-<k>.json` and `predictions-cv-fold-<k>.jsonl`.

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
/home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/python \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/finetune-setup/make_decider_cache.py \
  --prepared /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/prepared \
  --out /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/derived/decider-hallu/tasks.pkl
```

Train decider-sharp:

```
cd /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/decider && \
PYTHONPATH=/home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/decider \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
/home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/python \
  -m decider.train --model models/Qwen3.5-2B-Base \
  --data /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/derived/decider-hallu/tasks.pkl \
  --out /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/runs/decider-sharp \
  --epochs 1 --lr 1e-5 --warmup 10 --max_tokens 16384 --accum 2 --max_ctx 1536 \
  --max_options 255 --brier_w 0.1 --label_smooth 0.0 --eval_every 1000 --eval_limit 300 --seed 0
```

decider-smooth is the same command with `--label_smooth 0.05` and `--out .../runs/decider-smooth`. Both finished `EXIT:0` with 1,406 steps. The first launch omitted `--brier_w`, so `decider.train` used its default 0.0; the partially trained sharp arm was trashed, the smooth arm had not started, and both were relaunched with `--brier_w 0.1`, matching the v4 recipe's `brier_weight` 0.1.

### Serve the result

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  DECIDER_MODEL=/home/lab/workspace/learning/projects/gpu-benchmark/models/decider-sharp \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/uvicorn \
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
  DECIDER_MODEL=/home/lab/workspace/learning/projects/gpu-benchmark/models/decider-sharp \
  DECIDER_FP8=1 \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/uvicorn \
  decider.serve:app --host 127.0.0.1 --port 8031
```

```
cd /home/lab/workspace/learning/projects/gpu-benchmark && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 JEV_QUANT=nf4 \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/python \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/quant/jev_quant_serve.py \
  serve --release 2b-v4 --backend torch \
  --model-dir /home/lab/workspace/learning/projects/gpu-benchmark/models/jevstyle-sharp \
  --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8041
```

The other arms change only the entry point, the model dir and the arm environment (from `<quant>/admitted.json` and each `<quant>/smoke-<arm>.json` `serve_command`):

| Arm | Entry point | Model dir | Arm environment and flags |
|---|---|---|---|
| decider-fp8-native | `uvicorn decider.serve:app` | `models/decider-sharp` | `DECIDER_FP8=1` |
| decider-fp8-vllm | `uvicorn decider.serve_vllm:app` | `models/decider-sharp` | `DECIDER_VLLM_QUANTIZATION=fp8` |
| decider-torchao-int8w8a16 | `uvicorn decider.serve:app` | `models/decider-sharp` | `DECIDER_QUANT=torchao-int8w8a16` |
| decider-torchao-mxfp8 | `uvicorn decider.serve:app` | `models/decider-sharp` | `DECIDER_QUANT=torchao-mxfp8` |
| decider-torchao-nvfp4 | `uvicorn decider.serve:app` | `models/decider-sharp` | `DECIDER_QUANT=torchao-nvfp4` |
| decider-gptq | `uvicorn decider.serve:app` | `<quant>/gptq/decider-sharp` | `DECIDER_QUANT=gptq GPTQ_BYPASS_SAFETY_CHECKS=1 DECIDER_WARMUP=0` |
| decider-nf4 | `uvicorn decider.serve:app` | `models/decider-sharp` | `DECIDER_QUANT=nf4` |
| decider-awq | `uvicorn decider.serve:app` | `<quant>/awq/decider-sharp` | `DECIDER_QUANT=awq GPTQ_BYPASS_SAFETY_CHECKS=1 CUDA_HOME=/usr/local/cuda CUDA_PATH=<quant>/cuda-shim CUDA_INC_PATH=<quant>/cuda-shim/include` |
| jevstyle-torchao-int8w8a8 | `<quant>/jev_quant_serve.py serve` | `models/jevstyle-sharp` | `JEV_QUANT=torchao-int8w8a8`, `--cuda-graphs off` |
| jevstyle-nf4 | `<quant>/jev_quant_serve.py serve` | `models/jevstyle-sharp` | `JEV_QUANT=nf4` |
| jevstyle-torchao-nvfp4 | `<quant>/jev_quant_serve.py serve` | `models/jevstyle-sharp` | `JEV_QUANT=torchao-nvfp4` |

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
- VRAM at load was measured for the two chosen arms on card 2 (RTX PRO 5000 72 GB): decider-sharp FP8 native 11776 MiB, jevstyle-sharp NF4 4186 MiB; the other arms were not measured

### Traps

- `DECIDER_QUANT` exists only in the campaign patch of `decider/model.py` in the checkout `data/external/decision-finetune/decider` (Patch 1 in `<quant>/install.md`); start uvicorn from that checkout, because the decider-ai 1.10.0 copy in site-packages is unpatched and ignores `DECIDER_QUANT` without an error. `JEV_QUANT` exists only in the wrapper `<quant>/jev_quant_serve.py` (Patch 2); the plain `jev-style serve` command ignores it.
- torchao 0.18.0 int8 dynamic activation synchronizes the stream during CUDA graph capture (`cudaErrorStreamCaptureUnsupported`, 900): the Jev-Style arm serves only with `--cuda-graphs off`, and the decider arm cannot serve because EngineV2 always captures graphs.
- Every available gptqmodel kernel fails inside EngineV2 graph capture (`Cannot copy between CPU and CUDA tensors during CUDA graph capture`); `DECIDER_WARMUP=0` seals the engine with 0 graphs and the GPTQ arm runs eager.
- gptqmodel 7.14.0 refuses torch 2.14.0+cu130 over advisory GHSA-v32g-mr63-3j83; GPTQ and AWQ need `GPTQ_BYPASS_SAFETY_CHECKS=1`, and torch stays at 2.14.0+cu130. The GPTQ load also needs optimum 2.3.1 installed with `--no-deps`.
- The AWQ CUDA op JIT build needs the `<quant>/cuda-shim` CUDA home, because system nvcc 13.5 ships no `cusparse.h` or `cusolverDn.h` for the CUDA 13.0 headers torch injects. The AWQ checkpoint config must list `linear_attn.in_proj_a` and `linear_attn.in_proj_b` in `modules_to_not_convert`; without it every row returned HTTP 500 with NaN.

## Setup 4 - basal-3.0 two-way LoRA fine-tune, `train_basal.py` and `basal-serve`, mini on one RTX PRO 6000

Status: winner for basal-3.0-mini binary claim support (hallucination detection) - the full-data combine build (E03-H30) reaches test accuracy 0.851244, the highest claim-support accuracy of every basal arm, and the Star Colonel accepted it on 2026-12-14; its E03-H30 verdict is Refuted on the pre-registered JevBench floor (accuracy 0.757576 against 0.7692), so the build is not for general decision routing, and jevstyle-sharp (0.8561) and decider-sharp (0.8540) keep the claim-support rows. Winner for training speed - the combine regime (torch.compile plus within-step length sort) projects the full 72,003-row epoch at 28,472 s (7.91 h) and holds end-to-end accuracy 0.839167 and fitted Brier 0.230549. Recorded - the mini sharp arm lifts +9.02 points over its base at raw ECE 0.0743, meeting amended E03-H16; max is gated and base-scored but not trained.

### Train

The judged run is the seeded 16,000-row subsample (seed 0) of the 72,003 train rows, 14,450 kept and 1,550 skipped over 2,048 tokens, batched at micro-batches of 2 with effective batch 16, 1,807 steps. Recipe: LoRA rank 16, alpha 32, dropout 0.05 on q,k,v,o,gate,up,down (49,889,280 trainable parameters), bf16 base, each row in both option orders, cross-entropy plus 0.1 Brier, lr 1e-4 with 3 percent warmup and cosine decay, gradient clipping 1.0, max length 2,048 tokens, seed 0, torch 2.11.0+cu128. The registered full epoch was not trained: unbatched it projected 22.39 h against a 14 h limit, and batched at micro-batches of 2 it projected 13.01 h against a 9 h limit. The full epoch was trained later under the combine regime as E03-H30, in [Full-data combine run (E03-H30)](#full-data-combine-run-e03-h30).

Run from the project root:

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
/home/lab/workspace/learning/projects/gpu-benchmark/.venv-train/bin/python tmp/workflows/decision-models/basal-ft/train_basal.py train \
  --model models/basal-3.0-mini \
  --rows /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/prepared/train.jsonl \
  --dev /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/prepared/dev.jsonl \
  --adapters /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/adapters-mini-sub \
  --out /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/train-mini-sub.json \
  --sample-ids /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/train-mini-sub-ids.txt \
  --micro 2 --limit-h 9 --save-every 250
```

The recorded `--out` (`train-mini-sub.json`) and `--adapters` (`adapters-mini-sub`) hold a completed run, so this command prints `{"event": "already", "status": "done"}` and returns. To retrain from step 0, point both at fresh paths; changing only `--out` leaves the completed adapters in place and resumes from the last step checkpoint.

### Serve the sharp arm

This block serves the mini sharp arm; the E05 combine winner's serve is in the E05 winner block below, and the full-data winner's in the E03-H30 block. The adapter is merged into bf16 and served without calibration:

```
/home/lab/workspace/learning/projects/gpu-benchmark/.venv-train/bin/basal-serve \
  --model /home/lab/workspace/learning/projects/gpu-benchmark/models/basal-3.0-mini-hallu-sharp --mode fast --llama-graph on \
  --no-calibration --orders 1 --host 127.0.0.1 --port 8811 --template-prefix off
```

### Measured

2026-12-11, held-out test split 17,969 rows, cal split 12,090 rows, JevBench 231 items; every scored model read 17,969 of 17,969 test rows with zero failures. Temperature is fitted on the cal split; Brier and NLL are raw.

| Model | Test acc | ECE raw | T | ECE fitted | Brier | NLL | JevBench acc | JevBench ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| basal-3.0-mini base | 0.7465 | 0.1601 | 2.5166 | 0.0187 | 0.4046 | 0.7152 | 0.8052 | 0.0848 |
| basal-3.0-mini sharp | 0.8366 | 0.0743 | 1.4769 | 0.0375 | 0.2475 | 0.4047 | 0.7792 | 0.0875 |
| basal-3.0-max base | 0.7638 | 0.1584 | 2.4274 | 0.0255 | 0.3838 | 0.6807 | 0.8312 | 0.0533 |

- Lift: +9.02 points over the mini base, against the amended E03-H16 bar of at least 2.0 points, at raw ECE 0.0743 and fitted ECE 0.0375 against the 0.10 bar (E03-H16 Confirmed on mini). The arm is 1.95 points below jevstyle-sharp (0.8561) and 1.74 below decider-sharp (0.8540).
- Gate (E03-H17): mini two-way max absolute probability difference 0.0241 and max 0.0094 against the 0.06 bar, argmax agreement 100 of 100 on both; the causal control differs by 0.5268 and 0.5883.
- max: gated and base-scored on the 17,969-row test (accuracy 0.7638, raw ECE 0.1584) but not trained, per the owner amendment of 2026-12-11; only mini is trained.
- JevBench retention: mini falls from 0.8052 to 0.7792 accuracy (-2.60 points), ECE 0.0848 to 0.0875.

### Training speed regimes (E05)

2026-12-13 to 2026-12-14, fixed 200-step sample - the first 200 optimizer steps of the recorded full-data order, 3,200 examples (1,600 rows in both option orders), seed 0, 16 examples per optimizer step, card 1 (RTX PRO 6000, nvidia-smi index 1). A fresh control measured 5.2862 s/step, 3.0268 examples/s, 2,669.21 tokens/s and probe loss 0.50394; a previous identical control measured 5.3531 s/step and probe 0.495579, a 1.688 percent spread, so the shared 0.5 percent probe bound sits below the run-to-run noise and the later rounds use a 2.0 percent bound. Sources: `tmp/workflows/decision-models/basal-speed/bench.json`, `basal-speed-round2/combine.json` and `basal-speed-endtoend/verify.json`.

| Arm | s/step | examples/s | Ratio | Probe delta | Gate | Status |
|---|---:|---:|---:|---:|---|---|
| Control | 5.2862 | 3.0268 (2,669.21 tokens/s) | 1.0x | reference 0.50394 | - | control; the previous identical run measured 5.3531 s/step and probe 0.495579 |
| Checkpoint, micro 16 (E05-H22) | 11.9261 | 1.3416 | 0.4432x | -1.8749% | - | not recommended - 0.4432x against the 1.4x bar and probe -1.8749 percent against the 0.5 percent bound; peak 26.78 GiB |
| Length bucket, micro 2 (E05-H23) | 4.5986 | 3.4793 | 1.149498x | +0.5999% | - | recorded - missed the 1.15x bar by 0.000502 and probe +0.5999 percent against the 0.5 percent bound; padding 0.0562; the sort is part of the winner |
| Block pack (E05-H24) | 5.7865 | 2.7651 (2,438.42 tokens/s) | 0.9135x tokens/s | +3.9312% | 0.037697 max abs, 100/100 | not recommended - 0.9135x against the 1.4x bar and probe +3.9312 percent against the 0.5 percent bound; gate passed |
| torch.compile, default dynamic (E05-H25) | 4.2434 | 3.7706 | 1.245738x | -1.9232% | - | recorded - clears 1.2x but projects 34,413 s (9.56 h) alone, above the 9 h limit; peak 53.16 GiB; the probe is outside the 0.5 percent bound and within the 2.0 percent bound adopted after the 1.688 percent control spread |
| FP8 decoder linears (E05-H26) | 12.9659 | 1.2340 (1,088.23 tokens/s) | 0.407697x tokens/s | -2.9529% | 0.240178 max abs, 99/100 | not recommended - 0.407697x against the 1.3x bar; the profile shows SM89 xmma kernels with cast and copy ops dominating, so the Blackwell FP8 path is not engaged in torchao 0.18.0 |
| Combine (E05-H27, 200 steps) | 3.5257 | 4.5381 | 1.499306x | -6.6121% | 0.028099 max abs, 100/100 | winner - the 1.323x speed bar and the gate cleared; the 200-step probe missed the 2.0 percent bound, and E05-H29 confirmed the quality end to end |

Winner command - the recorded sharp training command plus `--sort-within-step --compile`, with no smoke bound and serving unchanged. Run from the project root:

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
/home/lab/workspace/learning/projects/gpu-benchmark/.venv-train/bin/python tmp/workflows/decision-models/basal-ft/train_basal.py train \
  --model models/basal-3.0-mini \
  --rows /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/prepared/train.jsonl \
  --dev /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/prepared/dev.jsonl \
  --adapters /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/adapters-mini-sub-combine \
  --out /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/train-mini-sub-combine.json \
  --sample-ids /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/train-mini-sub-ids.txt \
  --micro 2 --limit-h 9 --save-every 250 --sort-within-step --compile
```

The recorded `--out` (`train-mini-sub-combine.json`) and `--adapters` (`adapters-mini-sub-combine`) hold the completed E05-H29 run, so this command prints `{"event": "already", "status": "done"}` and returns. To retrain from step 0, point both at fresh paths, not only `--out`.

E05 winner - merge, serve and score. The recorded pipeline is `tmp/workflows/decision-models/basal-speed-endtoend/run_ft_combine.sh`, run from the project root:

```
nohup tmp/workflows/decision-models/basal-speed-endtoend/run_ft_combine.sh > logs/basal-mini-combine-score.log 2>&1; echo EXIT:$? >> logs/basal-mini-combine-score.log
```

The script merges `adapters-mini-sub-combine/final` into `models/basal-3.0-mini-hallu-combine`, serves the merged model with `--no-calibration --orders 1 --template-prefix off` on card 1 (port 8811), scores the test and cal splits with `score_basal_hallu.py`, and appends `test_fitted`, the fitted Brier 0.230549 the bar reads.

End to end (E05-H29): 1,807 steps and 28,912 examples in 6,344.0 s loop wall time (setup 86.6 s and compile 164.49 s excluded), 4.5574 examples/s; projection 129,758 / 4.5574 = 28,472 s (7.91 h) against the 32,400 s limit, 29,599 s including the compile and setup. Served merged bf16 with `--no-calibration` on card 1, the 17,969 test rows score with 0 failures: accuracy 0.839167 against the 0.8316 bar, fitted Brier 0.230549 against 0.2384 at T 1.522501 fitted on 12,090 cal rows, fitted ECE 0.030088, raw Brier 0.244133.

### Full-data combine run (E03-H30)

2026-12-14, the full 72,003-row train pool at the recorded sharp recipe under the combine regime (`--sort-within-step --compile`): 64,879 rows kept at max length 2,048 (7,124 skipped), 129,758 examples in both option orders, 8,110 steps at micro-batches of 2 and effective batch 16, seed 0, card 1 (RTX PRO 6000, nvidia-smi index 1). Run from the project root:

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
/home/lab/workspace/learning/projects/gpu-benchmark/.venv-train/bin/python tmp/workflows/decision-models/basal-ft/train_basal.py train \
  --model models/basal-3.0-mini \
  --rows /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/prepared/train.jsonl \
  --dev /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/prepared/dev.jsonl \
  --adapters /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/adapters-mini-full-combine \
  --out /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/train-mini-full-combine.json \
  --micro 2 --limit-h 9 --save-every 250 --sort-within-step --compile
```

The recorded `--out` (`train-mini-full-combine.json`) and `--adapters` (`adapters-mini-full-combine`) hold the completed run, so this command prints `{"event": "already", "status": "done"}` and returns. To retrain from step 0, point both at fresh paths. Merge, serve and score with `tmp/workflows/decision-models/basal-full-data/run_ft_full.sh`, run from the project root:

```
nohup tmp/workflows/decision-models/basal-full-data/run_ft_full.sh > logs/basal-mini-full-combine-score.log 2>&1; echo EXIT:$? >> logs/basal-mini-full-combine-score.log
```

The script merges `adapters-mini-full-combine/final` into `models/basal-3.0-mini-hallu-full-combine`, serves the merged bf16 model with `--mode fast --llama-graph on --no-calibration --orders 1 --template-prefix off` on card 1 (port 8811), scores the 17,969 test rows, the 12,090 cal rows and the 231 JevBench public items, and appends `test_fitted` to `basal-ft/metrics-ft-mini-hallu-full.json`.

Training: 8,110 steps and 129,758 examples in 29,593.5 s loop wall time (setup 519.8 s and compile 220.29 s excluded), 4.3847 examples/s. Every test row scored, 0 failures; temperature fitted on the 12,090 cal rows. The sharp arm is the E03-H16 subsample control, read from the same paired comparison:

| Model | Test acc | ECE raw | Brier raw | T | ECE fitted | Brier fitted | NLL raw | JevBench acc | JevBench ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| basal-3.0-mini sharp (16,000-row subsample) | 0.836607 | 0.074342 | 0.247452 | 1.476881 | 0.037453 | 0.233363 | 0.404728 | 0.779221 | 0.087476 |
| basal-3.0-mini full-data combine | 0.851244 | 0.077301 | 0.229727 | 1.682456 | 0.028703 | 0.212413 | 0.389162 | 0.757576 | 0.095167 |

- Paired against the sharp arm (10,000 paired bootstrap resamples, seed 0, temperatures refitted per resample): accuracy +0.014636 (+1.46 points), 95% CI +0.009962 to +0.019534, exact McNemar p 1.33e-09 (805 rows right only for sharp, 1,068 only for the full-data build); fitted Brier -0.020950, CI -0.025616 to -0.016444; JevBench accuracy -0.021645, CI -0.056277 to +0.008658
- E03-H30 verdict: Refuted on the pre-registered JevBench floor - JevBench accuracy 0.757576 (175 of 231) against 0.7692; the other three conjuncts passed: accuracy 0.851244 against 0.841607, paired CI lower bound +0.009962 above 0, fitted Brier 0.212413 against 0.2525
- Status: winner for basal-3.0-mini binary claim support (hallucination detection), accepted by the Star Colonel on 2026-12-14 because the build reached the highest claim-support accuracy of every basal arm; the sharp arm moves to recorded. The build is not for general decision routing: JevBench accuracy 0.757576 sits below the 0.7692 floor
- Claim-support rows: 0.004856 below jevstyle-sharp 0.8561 and 0.002756 below decider-sharp 0.8540, so the 2B specialists keep the claim-support rows

Sources: `tmp/workflows/decision-models/basal-full-data/score.json`, `verify.json`, `compare-full.json` and `compare-full.md`; `basal-ft/train-mini-full-combine.json`; `basal-ft/metrics-ft-mini-hallu-full.json`; `basal-full-data/jevbench/eval-basal-3.0-mini-hallu-full-combine.json`.

### Traps

- The base mini JevBench row was served with its shipped CALIBRATION.llamagraph.json on card 2 and the fine-tuned row with --no-calibration on card 1, so the 0.0027 JevBench ECE difference mixes the fine-tune with the calibration change.
- The full 72,003-row epoch does not fit within 9 h at the plain micro 2 recipe on this card: 22.39 h unbatched and 13.01 h at micro-batches of 2, both projected at step 200; the combine regime projects 28,472 s (7.91 h) end to end and does fit, at 29,599 s including the one-off compile and setup.

## Setup 5 - CPU-only serving (E04), native torch float32

Status: recorded - the float32 torch CPU path, and the only CPU path measured for decider-sharp; for jevstyle-sharp, Setup 7 replaces it as the CPU winner (p50 453.56 ms over the 2,000-row latency sample against 1,277.36 ms here over the 17,969 test rows). The bf16 GPU setups stay the winners where a GPU is free: the CPU p50 is 57.3 times (jevstyle-sharp) and 64.0 times (decider-sharp) the GPU p50, while accuracy and raw ECE stay inside the E04-H19 and E04-H20 bounds.

### Serve

jevstyle-sharp:

```
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/jev-style serve \
  --release 2b-v4 --backend torch \
  --model-dir /home/lab/workspace/learning/projects/gpu-benchmark/models/jevstyle-sharp \
  --device cpu --dtype float32 --host 127.0.0.1 --port 8799
```

decider-sharp:

```
cd /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/decider && \
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 DECIDER_DEVICE=cpu \
  PYTHONPATH=/home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/decider \
  DECIDER_MODEL=/home/lab/workspace/learning/projects/gpu-benchmark/models/decider-sharp \
  OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/uvicorn decider.serve:app --host 127.0.0.1 --port 8799
```

- GPUs hidden: `CUDA_VISIBLE_DEVICES=` empty in the server process; `torch.cuda.is_available()` False in the same venv and environment. 32 threads, one per physical core of the AMD Ryzen Threadripper PRO 7975WX (64 logical CPUs).
- CPU is float32 only. `DECIDER_FP8` and `DECIDER_COMPILE` refuse a non-CUDA device at start-up; the decider engine logs `graphs: False`, device `cpu`, layout `plain`.
- Health is `/healthz` on jev-style and `/health` on decider.
- The `fla` CPU warning and the reference `causal_conv1d` and `chunk_gated_delta_rule` fallbacks appear on both and are included in the latency.

### Measured

2026-12-12, held-out test 17,969 rows, concurrency 1, GPUs hidden, 32 threads; the controls are the bf16 rows in the setup tables above. From `tmp/workflows/decision-models/cpu-path/measure-jevstyle.json` and `measure-decider.json`:

| Model | Runtime | p50 ms | p90 ms | Accuracy | GPU acc | Raw ECE | GPU ECE | Top-1 vs GPU | E04-H20 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| jevstyle-sharp | jev-style 0.6.3 torch CPU float32 | 1,277.36 | 2,542.47 | 0.856419 | 0.856085 | 0.044603 | 0.044329 | 17,949 of 17,969 | all four bounds met |
| decider-sharp | decider-ai 1.10.0 torch CPU float32 | 1,407.08 | 3,910.20 | 0.854305 | 0.853971 | 0.003457 | 0.003553 | 17,881 of 17,969 | all four bounds met |

- Accuracy delta +0.0334 points for both; raw ECE delta +0.000274 (jevstyle-sharp) and -0.000096 (decider-sharp); p50 and p90 bounds 5,000 and 20,000 ms. Every row scored, 0 failed.
- E04-H19: both clear 17,790 of 17,969; the differing ids and probability pairs are in `agreement-jevstyle-cpu-vs-gpu.json` and `agreement-decider-cpu-vs-gpu.json`.
- Elapsed 32,544.8 s for jevstyle-sharp (0.55 rows/s) and 41,286.6 s for decider-sharp (0.44 rows/s); the slowest block on both was rows 6,001 to 10,000, where the mean row state is longest.

### Minimum runtime

Both models use the same venv. 2026-12-12, from `tmp/workflows/decision-models/cpu-path/mint-jev-style-jevstyle.json` and `mint-decider-decider.json`:

| Model | Cold start, 3 starts | RSS at load | Peak VmHWM | p50, 50 rows | Install size |
|---|---|---|---:|---:|---:|
| jevstyle-sharp | 8.52 s median (8.27 / 8.52 / 8.52) | 9,956,424 KiB (9.49 GiB) | 13,999,796 KiB (13.35 GiB) | 1,566.77 ms | 10,686,927,633 B (9.95 GiB) |
| decider-sharp | 8.52 s median (8.02 / 8.52 / 8.52) | 8,638,996 KiB (8.24 GiB) | 12,212,228 KiB (11.65 GiB) | 1,371.36 ms | same venv |

- The venv carries 236 packages (torch 2.14.0, jev-style 0.6.3, decider-ai 1.10.0, no onnxruntime); the full freeze is `tmp/workflows/decision-models/cpu-path/mint-pip-freeze.txt`. Site-packages alone is 10,652,012,358 B.
- ONNX Runtime and vLLM CPU do not serve either model (E04-H21 Refuted): onnxruntime is absent with no typed-readout export, and the installed vLLM build refuses at engine start with `init_cpu_memory_env`. The torch runtimes are the minimum working runtimes. E06 later served the int4 jevstyle-sharp build on ik_llama.cpp (Setup 7, the CPU winner), ONNX Runtime 1.32.0 (Setup 8) and a vLLM CPU build from source (Setup 9).

### Traps

- decider serves probabilities rounded to 4 decimals; the scoring renormalised every row before computing accuracy and ECE.
- The 50-row probe p50 (1,566.77 and 1,371.36 ms) is not the full-split p50 (1,277.36 and 1,407.08 ms); use the full-split numbers for budgets.
- Cold start is process start to health with the model files in the page cache; a first-ever read from cold storage is slower.

## Setup 6 - Bit-width ladder (E06), torchao 0.18.0 fake quantization on the GPU, PRO 6000 and PRO 5000

Status: recorded - post-training int4 quantization (PTQ int4) of the 186 decoder linears is the lowest weight width that keeps both floors (accuracy at least 0.836085, raw ECE at most 0.064329, the bf16 values moved by 0.02), and the token embedding holds at Q2_K on top of it (E06-H36 Confirmed). Quantization-aware training (QAT) scored below PTQ at int4 (E06-H31 Refuted), and no 2-bit or 1.25-bit arm reached the accuracy floor (E06-H32 and E06-H35 Refuted). Every number in this setup is a GPU simulation in float32; Setup 7 is the CPU build of the winning rung.

### Grid

- Weights: torchao 0.18.0 `Int8DynamicActivationIntxWeightConfig` on the 186 `nn.Linear` modules under `model.language_model.layers`, PerGroup(32) symmetric; int4 s = max(amax(abs(W_g)) / 7.5, 1.1754944e-38) in fp32 and q = clamp(round_half_even(W / s), -8, 7); int2 divides by 1.5 and clamps to -2 to 1; 1.25-bit stores sign(W) with one bf16 scale mean(abs(W_g)) per group of 64 (`tmp/workflows/decision-models/qat-cpu/int1p25/jev_qat_bin.py`)
- Activations: int8 dynamic per-token asymmetric on the same linears
- Unquantized in every weight arm: the tied embedding and lm_head, every RMSNorm, the GDN conv1d, A_log, dt_bias and the vision tower
- Embedding ladder, on top of PTQ int4: lm_head untied and kept at the bf16 values in float32, embed_tokens replaced after load by the exact dequantized GGUF table of the rung (Q4_0 4.5 bits per weight, Q2_K 2.625); the rung order was Q4_0, then Q2_K if Q4_0 passed, else Q8_0

### Train (QAT arms)

QAT int4, recipe Setup 1 (396 steps, seed 0, base `models/Qwen3.5-2B`) with fake quantization from step 0, from `tmp/workflows/decision-models/qat-cpu/qat_driver.sh`:

```
cd /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune/jevstyle-code/extracted && \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTHONPATH=src QAT_BITS=4 \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin/python \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/qat-cpu/qat_train.py \
  --config /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/qat-cpu/configs/qat-int4.json \
  --run /home/lab/workspace/learning/projects/gpu-benchmark/data/external/decision-finetune-hallu/runs/qat-jevstyle-int4 \
  --no-r4-retry
```

QAT int2 is the same command with `QAT_BITS=2`, `configs/qat-int2.json` and `runs/qat-jevstyle-int2`. The 1.25-bit arm runs `tmp/workflows/decision-models/qat-cpu/int1p25/qat_train_bin.py --config tmp/workflows/decision-models/qat-cpu/int1p25/configs/qat-int1p25.json --run data/external/decision-finetune-hallu/runs/qat-jevstyle-int1p25 --no-r4-retry` on card 2 with `model.gradient_checkpointing` true. Each release is the non-weight files of `models/jevstyle-sharp` plus the step-396 weights as `model.safetensors`.

### Score (GPU simulation)

```
/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/qat-cpu/eval/run_arm.sh <ptq-int4|ptq-int2|qat-int4|qat-int2> <nvidia-smi index 1|2> <port> ["test cal"]
/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/smallest-cpu/run_arm_emb.sh <ptq-int4-noemb|ptq-int4-emb-q4_0|ptq-int4-emb-q2_k|ptq-int4-emb-q8_0> <nvidia-smi index 1|2> <port> ["test cal"]
```

Both serve the arm through `jev-style serve --release 2b-v4 --backend torch --device cuda --dtype float32 --cuda-graphs off` with the fake quantization applied at load (`qat-cpu/jev_qat_serve.py`, `smallest-cpu/jev_emb_serve.py`), score with `hallu-eval/score_split.py --mode prepared --concurrency 1` and stop the server. The 1.25-bit arms use `qat-cpu/int1p25/run_arm_bin.sh`. Metrics: `qat-cpu/eval/arm_metrics.py`; paired CIs: `basal-smooth/compare_pair.py`, 10,000 resamples of the test row ids, seed 0.

### Measured

2026-12-14 to 2026-12-15, all 17,969 test rows and (except the Q4_0 rung) all 12,090 cal rows, 0 failures in every arm; temperature fitted on cal. Sources: `tmp/workflows/decision-models/qat-cpu/score.json`, `qat-cpu/int1p25/score.json`, `smallest-cpu/ladder.json`.

| Arm | Linear weights | Embedding | Test acc | Raw ECE | Fitted ECE (T) | Brier | NLL | Floors | Hypothesis |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| bf16 control (Setup 1) | bf16 | bf16 | 0.856085 | 0.044329 | 0.0060 (1.5169) | 0.2115 | 0.3520 | reference | E01-H4 |
| PTQ int4 | int4 g32 | bf16 | 0.853025 | 0.045215 | 0.003858 (1.542492) | 0.213876 | 0.356406 | pass | E06-H31 control |
| PTQ int4, Q4_0 embedding | int4 g32 | Q4_0 | 0.851800 | 0.046136 | not fitted | 0.213958 | 0.356278 | pass | E06-H36 |
| PTQ int4, Q2_K embedding | int4 g32 | Q2_K | 0.851522 | 0.046087 | 0.004922 (1.529085) | 0.215236 | 0.358120 | pass, smallest | E06-H36 |
| QAT int4 | int4 g32 | bf16 | 0.848684 | 0.043504 | 0.004441 (1.480064) | 0.217514 | 0.358113 | pass, below PTQ | E06-H31 |
| QAT int2 | int2 g32 | bf16 | 0.770215 | 0.051967 | 0.007221 (1.356936) | 0.321898 | 0.497235 | accuracy fails | E06-H32 |
| PTQ int2 | int2 g32 | bf16 | 0.580834 | 0.045177 | 0.037630 (0.679552) | 0.490486 | 0.683631 | accuracy fails | E06-H32 control |
| QAT 1.25-bit | sign g64 | bf16 | 0.733764 | 0.034604 | 0.009160 (1.299425) | 0.364480 | 0.547261 | accuracy fails | E06-H35 |
| PTQ 1.25-bit | sign g64 | bf16 | 0.596583 | 0.020398 | 0.020486 (0.998800) | 0.480640 | 0.673804 | accuracy fails | E06-H35 control |

- QAT minus PTQ accuracy (paired 95% CI): int4 -0.004341 (-0.007902 to -0.000723, exact McNemar p 0.0204); int2 +0.189382 (+0.180589 to +0.198119); 1.25-bit +0.137181 (+0.128889 to +0.145640)
- Embedding rung minus the PTQ int4 control: Q4_0 -0.001224 (95% CI -0.002727 to +0.000223), Q2_K -0.001503 (-0.003450 to +0.000445); against a same-card control (the unpatched PTQ int4 path on card 1, accuracy 0.852468, raw ECE 0.045958): Q4_0 -0.000668 (-0.002003 to +0.000723), Q2_K -0.000946 (-0.002950 to +0.001113)
- Embedding bytes: bf16 1,017,118,720; Q8_0 540,344,320 (computed, not run); Q4_0 286,064,640; Q2_K 166,871,040, relative RMS error 0.3058 against bf16
- PTQ int2 (0.580834) and PTQ 1.25-bit (0.596583) are below the 0.6203 majority-class share of the test split
- Training: QAT int4 9,916 s wall time, peak 80.07 GiB; QAT int2 8,343 s, 80.16 GiB; QAT 1.25-bit 15,753 s with gradient checkpointing, 41.41 GiB; bf16 Setup 1 6,498 s

### Traps

- The GPU simulation depends on the card: the PTQ int4 path scored on card 1 differs from the card-2 prediction file by up to 0.0481 in probability (accuracy 0.852468 against 0.853025); compare ladder rungs with a control from the same card
- QAT is no gain at int4: PTQ int4 already loses only 0.31 points against bf16, and the QAT run lands 0.43 points below PTQ
- The QAT int4 and int2 runs peak at about 80 GiB and fit card 1 only; the 1.25-bit run needs gradient checkpointing to fit card 2
- The QAT int2 test rows were scored on two cards (rows 11,900 to 15,999 on card 2); 15 rows scored on both differ by at most 0.0242 with no top-1 change

## Setup 7 - CPU-only serving (E06), ik_llama.cpp 84f7631a, 0.95 GB GGUF, block scorer

Status: winner for binary claim support without a GPU (jevstyle-sharp) - the smallest build that keeps both floors, and the only CPU setup measured here that meets the 638.68 ms p50 bar: accuracy 0.851188 and raw ECE 0.046452 on 17,969 of 17,969 test rows, p50 453.56 ms and p90 902.63 ms over the 2,000-row latency sample at 32 threads (E06-H37 Confirmed).

### Build

From the project root, CPU only, idempotent:

```
/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/smallest-cpu/build_final.sh
```

The script converts `models/jevstyle-sharp` to a temporary F32 text-only GGUF (`vendor/llama.cpp/convert_hf_to_gguf.py --outtype f32 --no-mtp`, 7,538,262,272 bytes), runs `smallest-cpu/scorer/write_q4_0.py --embed-type Q2_K --embed-raw tmp/workflows/decision-models/smallest-cpu/emb/Q2_K.bin`, which writes the 186 decoder linears as Q4_0 from the PTQ int4 codes (code q + 8, d = fp16(s)) and copies the Q2_K token embedding bytes unchanged, and moves the F32 file to the trash. `emb/Q2_K.bin` comes from `smallest-cpu/emb_tables.py make Q2_K` (`llama-quantize --token-embedding-type q2_K` on `models/jevstyle-sharp-gguf/jevstyle-sharp-bf16.gguf`). The block-scorer helper is built once against the CPU-only ik_llama.cpp build, from the project root:

```
g++ -O2 -std=c++17 -Ivendor/ik_llama.cpp/include -Ivendor/ik_llama.cpp/ggml/include -Ivendor/ik_llama.cpp/vendor tmp/workflows/decision-models/smallest-cpu/scorer/jev_block_scorer.cpp -Lvendor/ik_llama.cpp/build-cpu/src -Lvendor/ik_llama.cpp/build-cpu/ggml/src -lllama -lggml -Wl,-rpath,/home/lab/workspace/learning/projects/gpu-benchmark/vendor/ik_llama.cpp/build-cpu/src:/home/lab/workspace/learning/projects/gpu-benchmark/vendor/ik_llama.cpp/build-cpu/ggml/src -o tmp/workflows/decision-models/smallest-cpu/scorer/jev_block_scorer
```

### Serve

The measured latency command (`smallest-cpu/timing/runs/gguf-t32-rtr-2000.json`):

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-cpu/bin/python \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/smallest-cpu/scorer/score_gguf.py serve \
  --gguf /home/lab/workspace/learning/projects/gpu-benchmark/models/jevstyle-sharp-gguf/jevstyle-sharp-ptq-int4-emb-Q2_K.gguf \
  --port 8831 --threads 32 --n-ctx 12288 --n-ubatch 2048 --rtr
```

The server answers `/healthz` after 4.0 s and serves `/v1/systemone` one request at a time with the jev-style request schema and probability mapping (choice temperature 0.7698498587261627). The tokenizer, readout config and readout rows come from `models/jevstyle-sharp` (`--model-dir`, default) and `smallest-cpu/scorer/wdiff-jevstyle-sharp.f32`. Client: `.venv-serve/bin/python -I tmp/workflows/decision-models/hallu-eval/score_split.py --mode prepared --url http://127.0.0.1:8831/v1/systemone --concurrency 1`.

### Measured

2026-12-15, AMD Ryzen Threadripper PRO 7975WX (32 cores, 64 threads, AVX-512 with VNNI), GPUs hidden. Sources: `tmp/workflows/decision-models/smallest-cpu/accuracy.json`, `timing.json`, `final.json`, `scorer.json`.

| Run | Rows | Failures | Accuracy | Raw ECE | Brier | NLL | Against the GPU simulation of the same build | Source |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Full test, `--rtr`, 16 threads, `--n-ctx 32768 --n-ubatch 4096` | 17,969 | 0 | 0.851188 | 0.046452 | 0.214817 | 0.355642 | accuracy -0.000334, raw ECE +0.000365, top-1 17,785 of 17,969, max abs probability diff 0.4727, median 0.0023 | `smallest-cpu/eval/metrics-cpu-gguf-final-rtr.json` |
| GPU simulation, Setup 6 Q2_K rung | 17,969 | 0 | 0.851522 | 0.046087 | 0.215236 | 0.358120 | reference | `smallest-cpu/eval/metrics-ptq-int4-emb-q2_k.json` |

| Latency run | Threads | `--rtr` | Rows of `qat-cpu/latency-sample.jsonl` | p50 ms | p90 ms | Mean ms | Max ms |
|---|---:|---|---|---:|---:|---:|---:|
| gguf-t32-rtr-2000 | 32 | on | all 2,000 | 453.56 | 902.63 | 552.59 | 11,533.26 |
| gguf-t32-rtr-200 | 32 | on | first 200 | 209.76 | 1,064.13 | 448.17 | 1,923.77 |
| gguf-t32-nortr-200 | 32 | off | first 200 | 220.36 | 1,029.72 | 447.97 | 1,906.34 |
| gguf-t16-rtr-200 | 16 | on | first 200 | 286.32 | 1,616.75 | 663.80 | 2,685.33 |
| gguf-t64-rtr-200 | 64 | on | first 200 | 4,518.12 | 6,102.88 | 4,309.10 | 7,506.65 |

- Bars (E06-H37 Confirmed): p50 453.56 ms against 638.68 ms, half the Setup 5 p50 of 1,277.36 ms; accuracy 0.851188 and raw ECE 0.046452 against the floors 0.836085 and 0.064329, and within 0.005 and +0.01 of the simulation
- Host: no idle window was found (0 of 107 polls from 10:14 to 12:00 UTC had load1 below 2.0); the 2,000-row run started at load average 47.25 with a foreign process holding about one core and 0 GPU compute apps on cards 1 and 2; an idle-host p50 was not measured
- The first 200 sample rows are shorter than the sample (198 of 200 are halueval, median 679 characters against 1,896 over all 2,000), so the 200-row p50s are below the 2,000-row p50
- Parity gates on the first 200 sample rows: the F32 GGUF against Setup 5 200 of 200 top-1, max abs probability diff 0.000172; the final GGUF against its GPU simulation 200 of 200, max 0.0747; the 2,000 timed predictions equal the full-run predictions on the same rows (max abs diff 0.0); 16, 32 and 64 threads give identical probabilities
- Size and memory: GGUF 952,180,992 bytes (Q4_0 linears 772,153,344, Q2_K token embedding 166,871,040, the rest 13,156,608); server at `--n-ctx 12288 --n-ubatch 2048`: model buffer 1,056.76 MiB, KV buffer 163.27 MiB, compute buffer 1,956.00 MiB
- Speed context: llama-bench on this host measured a re-quantized whole-model Q2_K file at 398.7 ms and Q4_0 with `-rtr` at 580.4 ms for 517 tokens (`tmp/workflows/decision-models/cpu-2b-llamabench/verify.json`), but no decoder-linear width below int4 keeps the accuracy floor (Setup 6)

### Traps

- Flash attention on and causal attention off are both required: ik_llama.cpp builds the non-causal mask from the KV-cell sequence ids only in the flash-attention branch, so without flash attention the block mask covers only the batch tokens; `--n-ubatch` must be at least the longest block (assert at `vendor/ik_llama.cpp/src/llama.cpp` line 5268)
- `--n-ctx 12288 --n-ubatch 2048` covers the latency sample only (longest row 12,187 tokens, longest block 2,048); the test split has a 23,327-token row, so serve other traffic with `--n-ctx 32768 --n-ubatch 4096`, the `score_gguf.py` defaults; the context size does not change the probabilities (max abs diff 0.0 on 200 rows)
- `--rtr` moves probabilities by up to 0.0124 against the non-repacked run on 200 rows with no top-1 change; the full-test numbers were measured with `--rtr`
- 64 threads on the 32-core host is 21.5 times slower at p50 than 32 threads (4,518.12 against 209.76 ms on the first 200 rows); set threads to the physical core count
- The GGUF ties token_embd and output with no output.weight, so any logits ik_llama.cpp computes use the Q2_K table; the scorer reads no logits and takes the margin from the bf16 rows in `wdiff-jevstyle-sharp.f32`, so serve through `score_gguf.py`, not llama-server
- ik_llama.cpp quantizes Q4_0 activations to Q8_2_X4 blocks of 32, a different grid from the per-token int8 of the GPU simulation; 184 of 17,969 rows change top-1 against the simulation, with an accuracy difference of -0.000334

### Serverless arm64, AWS Lambda container function (E06-H38)

Status: recorded - the Setup 7 GGUF and block scorer run correctly in an AWS Lambda arm64 function: 146 of 146 scored rows agree on top-1 with the x86 run and 0 rows failed; at 3,538 MB (about 2 vCPU) the p50 is 6,075.7 ms per check over rows 1-105 of the latency sample, 22.81 times the x86 32-thread time of the same row (E06-H38 Confirmed). The first AWS account blocked EC2 and Lambda through service control policies, and a second account's IAM user policy blocked the image push without MFA, so the run used an IAM Identity Center administrator session.

#### Build and deploy

The image is the AWS Lambda Python 3.12 arm64 base with the GGUF in `/opt/model`, the helper `jev_block_scorer` with `libllama.so`, `libggml.so`, `libgomp.so.1` and `wdiff-jevstyle-sharp.f32` in `/opt/scorer`, and `handler.py`, which keeps one helper process alive across warm invocations. The helper and the ik_llama.cpp 84f7631a libraries are compiled under emulation with `-mcpu=neoverse-n1` (`Dockerfile`, stage `scorer-export`); the runtime image is built by the Docker daemon's classic builder (`Dockerfile.runtime`). From the project root:

```
bash tmp/workflows/decision-models/graviton-lambda/image/build.sh graviton-bench:e06-h38
```

This benchmark is no longer run. Its Terraform file and Make targets were removed on 2026-12-25; both are in git at commit 923c48f: `git show 923c48f:configs/terraform/graviton-lambda/main.tf` and `git show 923c48f:Makefile`. The `make` commands below work only with both files restored. The image build files and `prepare_rows.py` in `tmp/workflows/decision-models/graviton-lambda/` were not in git and were lost on 2026-12-17, so this section records the run; a new run needs a new image build.

The infrastructure went through Terraform in `configs/terraform/graviton-lambda/` and its Make targets. The first apply created only the ECR repository; after the push, the second apply created the IAM role, the log group (1-day retention) and the function (arm64, package type Image, timeout 900 s, ephemeral storage 2,048 MB, tags Name=graviton-bench, purpose=benchmark, expiry). `<profile>` and `<account>` stand for the AWS profile and account:

```
make graviton_lambda_up GRAVITON_LAMBDA_PROFILE=<profile> GRAVITON_LAMBDA_REGION=eu-central-1 GRAVITON_LAMBDA_EXPIRY=<UTC deadline>
aws ecr get-login-password --profile <profile> --region eu-central-1 | docker login --username AWS --password-stdin <account>.dkr.ecr.eu-central-1.amazonaws.com
docker tag graviton-bench:e06-h38 <account>.dkr.ecr.eu-central-1.amazonaws.com/graviton-bench:e06-h38
docker push <account>.dkr.ecr.eu-central-1.amazonaws.com/graviton-bench:e06-h38
docker logout <account>.dkr.ecr.eu-central-1.amazonaws.com
make graviton_lambda_up GRAVITON_LAMBDA_PROFILE=<profile> GRAVITON_LAMBDA_REGION=eu-central-1 GRAVITON_LAMBDA_EXPIRY=<UTC deadline> \
  IMAGE_URI=<account>.dkr.ecr.eu-central-1.amazonaws.com/graviton-bench@<pushed digest> MEMORY_SIZE=3538
make graviton_lambda_down GRAVITON_LAMBDA_PROFILE=<profile> GRAVITON_LAMBDA_REGION=eu-central-1
```

The 10,240 MB probe repeated the second `make graviton_lambda_up` with `MEMORY_SIZE=10240`, an in-place change. Each check was one synchronous invocation with one row:

```
aws lambda invoke --profile <profile> --region eu-central-1 --function-name graviton-bench \
  --log-type Tail --payload fileb://row.json out.json
```

`row.json` is `{"args": ["--threads", "3", "--rtr", "--n-ctx", "12288", "--n-ubatch", "2048"], "line": "<helper stdin line>"}`. The line is the exact stdin line `score_gguf.py` writes to the helper for that row, made on the workstation by `tmp/workflows/decision-models/graviton-lambda/prepare_rows.py` (`graviton-lambda/rows-prepared.jsonl`, 600 rows). The first request with `args` starts the helper; the response carries the helper output line with the two margins in `out` and the helper time in `helper_ms`, and `prepare_rows.answer` maps the margins to probabilities with the `score_gguf.py` code (choice temperature 0.7698498587261627). The measured client called the same Invoke API through botocore with LogType Tail, one row at a time, and read Billed Duration and Max Memory Used from the REPORT line of the log tail.

#### Measured

2026-12-15, AWS Lambda arm64 in eu-central-1, rows of `qat-cpu/latency-sample.jsonl` in file order, one row per call, sequential. Client round trip is the Invoke API call timed on this workstation; helper is the handler's pipe write and read around the helper. The x86 reference is the Setup 7 run gguf-t32-rtr-200 (first 200 rows, 32 threads, `--rtr`). The main run stopped after row 105 at the time limit of the sign-in session. Sources: the E06-H38 Result in the ledger, which names the run checkpoints (`metrics.json`, `run.json`, `teardown.json`).

| | Main run | 10,240 MB probe |
|---|---:|---:|
| Memory, vCPU share, threads | 3,538 MB, 2, 3 | 10,240 MB, 6, 6 |
| CPU (chosen by Lambda) | Neoverse V1, Graviton3 (CPU part 0xd40) | Neoverse N1, Graviton2 (CPU part 0xd0c) |
| Rows | 1-105 | 1-20 |
| Rows scored, failures | 105, 0 | 20, 0 |
| Client round trip p50 / p90 / mean / max, ms | 6,075.7 / 26,636.6 / 11,017.8 / 39,658.4 | 6,636.3 / 16,113.6 / 7,163.7 / 18,523.2 |
| Helper p50 / p90 / mean / max, ms | 6,029.8 / 26,584.5 / 10,932.0 / 39,610.9 | 6,586.7 / 16,067.8 / 7,114.8 / 18,477.1 |
| Prompt tokens per second, p50 | 45.9 | 85.6 |
| Max Memory Used | 2,460 MB | 2,423 MB |
| Top-1 agreement with x86 | 105 of 105 | 20 of 20 |
| Max / median abs probability diff against x86 | 0.0154 / 0.000044 | 0.00198 / 0.000047 |
| Accuracy against gold, Lambda / x86 on the same rows (function check, not an accuracy measurement) | 0.9905 / 0.9905 | 1.0 / 1.0 |
| Helper time over x86 time of the same row, median / p90 | 22.81 / 26.00 | 13.53 / 13.89 |
| Core time per check over x86, median (derived: Lambda ms x vCPU share over x86 ms x 32 cores) | 1.43 | 2.54 |
| Billed GB-seconds per check, mean (derived) | 37.79 | 71.18 |
| USD per check / per 1,000 checks (derived) | 0.000504 / 0.504 | 0.000949 / 0.949 |
| Checks per 20 USD (derived) | 39,676 | 21,069 |

- Cost rows use the pricing API list rate for eu-central-1: 1.33334e-05 USD per arm GB-second (first tier) and 2e-07 USD per request, no free tier; the whole run cost 0.1107 USD over 153 invocations and 8,292.3 GB-seconds
- The two columns cover different rows. On the same rows 1-20 the main run had helper p50 12,111.9 ms and cost 45.68 GB-seconds and 0.000609 USD per check (32,823 checks per 20 USD), so 10,240 MB was 1.84 times faster for 2.89 times the memory and 1.56 times the cost per check
- Thread probe, rows 1-10 at 3,538 MB: 3 threads (nproc) client p50 9,951.5 ms, 2 threads 10,188.4 ms, identical probabilities; 3 threads kept
- Memory: row 174 (2,273 tokens, longest block 2,048) scored at 3,538 MB with Max Memory Used 2,460 MB and helper VmHWM 1,549,320 kB
- Cold start: Init Duration 173.19 ms at 3,538 MB and 155.19 ms at 10,240 MB; the first helper load in a new execution environment took 75,451 ms and 149,646 ms; a helper restart in a warm environment took 938 to 986 ms
- Image: 2,708,384,759 bytes in the local daemon, 1,139,012,103 bytes in ECR; first apply to destroy 37 min 37 s, all 5 resources destroyed

#### Traps

- Lambda chooses the Graviton generation: the 3,538 MB function ran on Neoverse V1 and the 10,240 MB function on Neoverse N1; the helper is compiled for `neoverse-n1`, so it uses no SVE or I8MM on V1; record `/proc/cpuinfo` in the function before comparing runs
- `nproc` reports 3 at 3,538 MB although the CPU share is about 2 vCPU; 3 and 2 threads differ by 0.39 percent over rows 1-10
- The first helper load in a new execution environment takes 75 to 150 s (the GGUF read from the image layers and the `--rtr` repack); send one warm-up request before timing, and expect the delay again after every memory change or new environment
- The Docker daemon of this lab refuses `docker load`, so `docker buildx --load` cannot hand it an image; build the runtime image with `DOCKER_BUILDKIT=0 docker build`
- `/sys/fs/cgroup/memory.max` does not exist in Lambda; read Max Memory Used from the REPORT line of an Invoke call with LogType Tail

## Setup 8 - CPU-only serving (E06), ONNX Runtime 1.32.0, QAT int4 MatMulNBits graph

Status: not recommended - both variants miss the 638.68 ms p50 bar over the 2,000-row latency sample (accuracy_level 4 p50 1,375.79 ms, accuracy_level 0 p50 1,658.59 ms), both slower than Setup 7 (453.56 ms) on the same host and protocol; full-test parity was not run (E06-H33 Refuted).

### Build and serve

Export of the QAT int4 release (route A, opset 20, GDN chunk loop as ONNX Scan, block mask and readout in the graph), then MatMulNBits quantization:

```
cd /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/qat-cpu/onnx && \
CUDA_VISIBLE_DEVICES= /home/lab/workspace/learning/projects/gpu-benchmark/.venv-cpu/bin/python -u export_onnx.py \
  --model-dir /home/lab/workspace/learning/projects/gpu-benchmark/models/jevstyle-sharp-qat-int4 \
  --out /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/smallest-cpu/ort/fp32/qat-int4-fp32.onnx
CUDA_VISIBLE_DEVICES= /home/lab/workspace/learning/projects/gpu-benchmark/.venv-cpu/bin/python quantize_onnx.py \
  --model-dir /home/lab/workspace/learning/projects/gpu-benchmark/models/jevstyle-sharp-qat-int4 \
  --fp32 /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/smallest-cpu/ort/fp32/qat-int4-fp32.onnx \
  --bits 4 --act none --accuracy-level 4 \
  --out /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/smallest-cpu/ort/qat-int4-l4-none.onnx
```

The accuracy_level 0 variant uses `--act exact --accuracy-level 0 --out .../qat-int4-l0-exact.onnx`. Serve (`smallest-cpu/timing/runs/ort-l4-t32-2000.json`):

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 \
  /home/lab/workspace/learning/projects/gpu-benchmark/.venv-cpu/bin/python \
  /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/qat-cpu/onnx/score_onnx.py serve \
  --onnx /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/smallest-cpu/ort/qat-int4-l4-none.onnx \
  --model-dir /home/lab/workspace/learning/projects/gpu-benchmark/models/jevstyle-sharp-qat-int4 --port 8832 --threads 32
```

### Measured

2026-12-15, the Setup 7 host, protocol and client, ORT intra_op 32 and inter_op 1. Sources: `tmp/workflows/decision-models/smallest-cpu/ort.json`, `timing.json`.

| Variant | Activations | Graph data bytes | Check, first 20 rows | p50 ms | p90 ms | Mean ms | Accuracy, 2,000 timed rows | Top-1 vs QAT int4 GPU simulation |
|---|---|---:|---|---:|---:|---:|---:|---:|
| accuracy_level 4 | int8 per block inside MatMulNBits | 2,894,376,960 | 20 of 20 top-1, max diff 0.0310 | 1,375.79 | 2,726.10 | 1,660.91 | 0.847 | 1,978 of 2,000 |
| accuracy_level 0 | exact torchao per-token chain in the graph | 2,894,376,960 | 20 of 20 top-1, max diff 0.0624 | 1,658.59 | 3,250.94 | 1,973.07 | 0.8485 | 1,975 of 2,000 |

- The fp32 graph matches torch at 77, 212 and 2,273 tokens with max abs diff 4.41e-6; the dequantized int4 weights equal torchao exactly at level 0 (max abs 0.0) and to 7.45e-8 at level 4
- The QAT int4 GPU simulation scores 0.847 on the same 2,000 rows; this setup serves the QAT int4 release as registered, not the PTQ int4 build of Setup 7
- 2-bit: a one-layer MatMulNBits bits 2 probe runs on the CPU (`qat-cpu/onnx.json`), but no 2-bit build keeps the accuracy floor (Setup 6), so none was timed

### Traps

- The onnxscript optimizer renames the weight initializers, so `export_onnx.py` skips it by default and `quantize_onnx.py` reads the unoptimized graph
- ORT DivMulFusion rewrites Mul(x, Div(1, s)) to Div(x, s) and breaks the exact activation chain; the chain uses Reciprocal

## Setup 9 - CPU-only serving (E06), vLLM CPU build from source, W4A8 int4

Status: not recommended - the int4 W4A8 checkpoint selects Dynamic4bitLinearKernel, whose x86 kernel `aten._dyn_quant_matmul_4bit` runs on one thread for M > 1: 1.64 s at M=64 against 0.127 s for bf16 F.linear (K 2048, N 6144, 32 threads); engine warmup took 596 s at 256 tokens, so latency and full-test parity were not run (E06-H34 Refuted). The CPU attention backend is causal only and does not reproduce the block mask.

### Build and serve

```
cd /home/lab/workspace/learning/projects/gpu-benchmark && setsid nohup bash -c 'MAX_JOBS=24 make vllm_cpu_environment 2>&1 | tee logs/qat-vllm-cpu-build.log' >/dev/null 2>&1 &
```

The build took 6 min 56 s and gives `.venv-vllm-cpu` (3.3 GB; vLLM source d27e3d87f, torch 2.14.0+cpu). Batched scoring:

```
env CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 OMP_NUM_THREADS=32 VLLM_CPU_OMP_THREADS_BIND=0-31 VLLM_CPU_KVCACHE_SPACE=8 VLLM_ENABLE_V1_MULTIPROCESSING=0 \
  .venv-vllm-cpu/bin/python -I tmp/workflows/decision-models/qat-cpu/vllm/jev_vllm.py score \
  --input data/external/decision-finetune-hallu/prepared/test.jsonl --out <predictions.jsonl>
```

### Measured

2026-12-14 to 2026-12-15, from `tmp/workflows/decision-models/qat-cpu/vllm.json` and `qat-cpu/vllm/format-probe.json`:

- bf16 jevstyle-sharp on the vLLM CPU engine (causal mask): 199 of 200 top-1 against Setup 5, max abs probability diff 0.1715, median 0.00034
- The PTQ int4 checkpoint (compressed-tensors W4A8 int) loads on 114 of 114 merged linears; one row agrees with bf16 vLLM CPU (diff 0.00065) and with the PTQ int4 GPU simulation (0.0011)
- No 2-bit CPU kernel: CompressedTensorsW4A8Int raises `Unsupported num_bits = 2`

### Traps

- `VLLM_ENABLE_V1_MULTIPROCESSING=0` is required in this container: the multiprocessing executor fails with `RuntimeError: Insufficient space in /dev/shm for shared-memory allocation: 160 MiB required, 64 MiB free`; with the variable set, the engine keeps the single-process executor and the forward runs in the calling thread

## Tested, no gain

| Lever | Result | Hypothesis | Verdict |
|---|---|---|---|
| Label smoothing 0.05 | jevstyle-smooth ECE 0.0365 vs 0.0443 at -0.25 accuracy points (0.8536 vs 0.8561); decider-smooth ECE 0.0191 vs 0.0036 at -1.07 points (0.8433 vs 0.8540) and JevBench 0.3550 | E01-H5 | Refuted - smoothing lowered ECE only in the Jev-Style family and cost 1.07 accuracy points in the decider family |
| Brier-primary RLCD approximation (`brier_weight` 1.0) | accuracy 0.8560 vs 0.8561, ECE 0.0449 vs 0.0443, fitted ECE 0.0064 vs 0.0060, JevBench 0.5455 vs 0.5281; risk coverage at 1/5/10% 0.125/0.596/0.837 vs 0.169/0.605/0.852 | E01-H8 | Refuted - ECE was 0.0006 above the sharp arm at equal accuracy; it is an approximation of RLCD, not a reproduction |
| decider-sharp NF4 4-bit (bitsandbytes 0.50.2, `DECIDER_QUANT=nf4`) | accuracy 0.832434, drop 2.1537 points, raw ECE 0.032313 (+0.028760), fitted ECE 0.021959, p50 19.41 ms | E02-H10, E02-H12 | Not recommended - outside the 2.0-point and +0.02 raw ECE bounds; the same technique on jevstyle-sharp holds at 0.2560 points |
| decider-sharp AWQ 4-bit (gptqmodel 7.14.0, group 128, gemm) | accuracy 0.823919, drop 3.0052 points, raw ECE 0.040656 (+0.037103), fitted ECE 0.021271, p50 36.67 ms | E02-H10, E02-H12 | Not recommended - outside both bounds |
| QAT int4 (fake quantization from step 0, Setup 6) | accuracy 0.848684, raw ECE 0.043504; QAT minus PTQ int4 -0.004341, paired 95% CI -0.007902 to -0.000723 | E06-H31 | Refuted - QAT scored below PTQ int4 (0.853025), though both floors held |
| 2-bit decoder linears, QAT and PTQ (Setup 6) | QAT int2 0.770215 (raw ECE 0.051967), PTQ int2 0.580834 (raw ECE 0.045177) | E06-H32 | Refuted - below the 0.836085 accuracy floor |
| 1.25-bit sign decoder linears, QAT and PTQ (Setup 6) | QAT 0.733764 (raw ECE 0.034604), PTQ 0.596583 (raw ECE 0.020398) | E06-H35 | Refuted - below the 0.836085 accuracy floor |
| ONNX Runtime 1.32.0 CPU, QAT int4 MatMulNBits (Setup 8) | p50 1,375.79 ms (accuracy_level 4) and 1,658.59 ms (accuracy_level 0) over the 2,000-row latency sample, against 453.56 ms for Setup 7 | E06-H33 | Refuted - above the 638.68 ms p50 bar |
| vLLM CPU, W4A8 int4 (Setup 9) | x86 int4 kernel single-threaded for M > 1: 1.64 s at M=64 against 0.127 s for bf16; warmup 596 s at 256 tokens | E06-H34 | Refuted - the kernel bound puts p50 far above 638.68 ms; not timed |
| SmoothQuant-style per-channel smoothing at equal bit width (alpha 0.5 and 0.75) | no bit width meets the bar on both models: decider mxfp8 ECE side met (raw ECE drop +0.000864 to -0.001269) but accuracy 0.0445 to 0.1614 points; jevstyle int8w8a8 neither side (accuracy 0.0946 to 0.0835 points, raw ECE -0.000596 to -0.000511); jevstyle nvfp4 weight-only ECE side met (+0.001247 to -0.003147) but accuracy 0.3450 to 0.1781 points; decider 4-bit has no smoothed arm (every decider 4-bit format is weight-only; nf4, gptq and awq refuse smoothing at start-up) | E02-H11 | Null - no bit width met the smoothing bar on both models; smoothing measured at 8 and 4 bits; source `tmp/workflows/decision-models/quant/results-smooth.md` and `results-smooth.json` |

## Under test

No hypothesis is under test. E06-H38 graviton-cpu reported on 2026-12-15, Confirmed: the [serverless arm64 run](#serverless-arm64-aws-lambda-container-function-e06-h38) of Setup 7.

## Model sizes

Parameters and on-disk size for each decision model and quantized arm. "measured" marks a size read from a weight file on disk; "computed" marks a size derived from the parameter count. Memory at load is measured on card 2 (RTX PRO 5000 72 GB) for every real build; the two simulated basal int4 arms carry no memory claim; the CPU GGUF row gives the ik_llama.cpp CPU buffers instead. Basal figures are nvidia-smi after load above a 1,470 MiB idle baseline; the decider and Jev-Style arms were measured from an idle 0 MiB card.

| Model | Arm | Parameters | On-disk size | Memory at load |
|---|---|---:|---:|---|
| decider-sharp | bf16 | 1.882B | 3.76 GB (measured) | 11260 MiB (measured on card 2, RTX PRO 5000 72 GB, bf16) |
| decider-sharp | 8-bit | 1.882B | 2.41 GB (computed) | 11776 MiB (measured on card 2, RTX PRO 5000 72 GB, FP8 native) |
| decider-sharp | int4-g128 | 1.882B | 1.73 GB (measured); GPTQ dir 1.7 GiB (measured) | 2078 MiB (measured on card 2, RTX PRO 5000 72 GB, GPTQ, eager no CUDA graphs) |
| decider-sharp | NVFP4 | 1.882B | 1.79 GB (computed) | 11258 MiB (measured on card 2, RTX PRO 5000 72 GB, torchao NVFP4 weight-only) |
| jevstyle-sharp | bf16 | 2.213B (0.331B vision) | 4.43 GB (measured) | 6600 MiB (measured on card 2, RTX PRO 5000 72 GB, bf16) |
| jevstyle-sharp | 8-bit | 2.213B (0.331B vision) | 3.08 GB (computed) | 3188 MiB (measured on card 2, RTX PRO 5000 72 GB, int8w8a8, no CUDA graphs) |
| jevstyle-sharp | int4 | 2.213B (0.331B vision) | 2.39 GB (computed) | 4186 MiB (measured on card 2, RTX PRO 5000 72 GB, NF4) |
| jevstyle-sharp | NVFP4 | 2.213B (0.331B vision) | 2.45 GB (computed) | 5388 MiB (measured on card 2, RTX PRO 5000 72 GB, torchao NVFP4 weight-only) |
| jevstyle-sharp | PTQ int4 linears as Q4_0, Q2_K token embedding, text-only GGUF (Setup 7) | 1.882B (text only, vision tower left out) | 0.95 GB (measured, 952,180,992 B) | CPU, not a card: model buffer 1,056.76 MiB, KV buffer 163.27 MiB, compute buffer 1,956.00 MiB at `--n-ctx 12288 --n-ubatch 2048` (measured, ik_llama.cpp server log) |
| basal-3.0-mini | bf16 | 4.757B | 9.51 GB (computed) | 14009 MiB (measured on card 2, RTX PRO 5000 72 GB, engine after load) |
| basal-3.0-mini | FP8 | 4.757B | 4.9 GiB (measured) | 11923 MiB (measured on card 2, RTX PRO 5000 72 GB, engine after load) |
| basal-3.0-mini | int4 | 4.757B | 2.65 GB (computed) | not applicable, simulated weights, no memory claim |
| basal-3.0-mini | NVFP4 | 4.757B | 2.87 GB (computed) | 10791 MiB (measured on card 2, RTX PRO 5000 72 GB, engine after load) |
| basal-3.0-max | bf16 | 11.168B | 22.34 GB (computed) | 26427 MiB (measured on card 2, RTX PRO 5000 72 GB, engine after load) |
| basal-3.0-max | FP8 | 11.168B | 12 GiB (measured) | 23039 MiB (measured on card 2, RTX PRO 5000 72 GB, engine after load) |
| basal-3.0-max | int4 | 11.168B | 6.15 GB (computed) | not applicable, simulated weights, no memory claim |
| basal-3.0-max | NVFP4 | 11.168B | 6.66 GB (computed) | 15237 MiB (measured on card 2, RTX PRO 5000 72 GB, engine after load) |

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

- `tmp/workflows/decision-models/criteria-finish/sizes.md` - VRAM at load for the six decider and Jev-Style arms measured 2026-12-12 on card 2
- `tmp/workflows/decision-models/basal-quant/results.md` - basal-3.0 VRAM after load and JevBench results
- `tmp/workflows/decision-models/hallu-eval/results.md` and `results.json` - all test, fitted, lift, risk-coverage and JevBench numbers
- `tmp/workflows/decision-models/basal-full-data/score.json`, `verify.json`, `compare-full.json`, `basal-ft/train-mini-full-combine.json`, `basal-ft/metrics-ft-mini-hallu-full.json` and `basal-full-data/jevbench/eval-basal-3.0-mini-hallu-full-combine.json` - the E03-H30 full-data combine numbers
- `data/external/decision-finetune-hallu/prepared/manifest.json` - dataset rules, licences, splits and file hashes
- `tmp/workflows/decision-models/hallu-data/data.md`, `fix2.md` and `checkpoint-fix2.json` - build report, leakage fix and cache records
- `tmp/workflows/decision-models/hallu-train/configs/`, `launch-jevstyle.json`, `launch-decider.json`, `checkpoint-fix-decider.json`, `launch-brier.json` - configs and exact commands
- `tmp/workflows/decision-models/hallu-eval/prepare.md`, `run.md` and `run_model.sh` - release assembly, serving commands and health waits
- `data/external/decision-finetune-hallu/runs/*/train.log` and `config.resolved.json` - hyperparameters and run completion
- `tmp/workflows/decision-models/quant/results.md` and `results.json` - every quantized-arm number and the excluded arms with their reasons (regenerated by `quant/aggregate_gen.py`, record `quant/records-fix.json`); `quant/admitted.json`, `quant/smoke-<arm>.json` and `quant/install.md` - serve commands, environments and patches
- `tmp/workflows/decision-models/qat-cpu/score.json`, `verify-train.json` and `qat-cpu/int1p25/score.json` - the QAT and PTQ arms at int4, int2 and 1.25-bit (E06-H31, E06-H32, E06-H35)
- `tmp/workflows/decision-models/smallest-cpu/ladder.json`, `scorer.json`, `final.json`, `timing.json`, `accuracy.json` and `ort.json` - the embedding ladder, the GGUF build, the CPU timing and the full-test CPU accuracy (E06-H36, E06-H37, E06-H33)
- `tmp/workflows/decision-models/qat-cpu/onnx.json`, `vllm.json` and `vllm/format-probe.json` - the ONNX Runtime export and the vLLM CPU build (E06-H33, E06-H34)
- `tmp/workflows/decision-models/graviton-lambda/image/` (`build.sh`, `Dockerfile`, `Dockerfile.runtime`, `handler.py`), `graviton-lambda/prepare_rows.py` and `configs/terraform/graviton-lambda/main.tf` - the AWS Lambda arm64 image, row preparation and infrastructure; the benchmark is no longer run, and its Terraform file and Make targets were removed on 2026-12-25 (`git show 923c48f:configs/terraform/graviton-lambda/main.tf`, `git show 923c48f:Makefile`); the E06-H38 Result in the ledger names the run checkpoints (E06-H38)
- [docs/experiments/decision-models-experiments.md](../../experiments/decision-models-experiments.md) - E01-H4 to E01-H8, E02-H9 to E02-H12, E06-H31 to E06-H38
- [docs/recipes/models/jev-style-2b-decision-v4.md](jev-style-2b-decision-v4.md) - the base model recipe and the general-decision serving setup
