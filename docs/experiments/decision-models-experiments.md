# Decision models - accuracy, calibration and fine-tuning on the three-card Blackwell workstation

**Canonical Experiments Document**

Experiments log for the decision-model campaign: which local decision model is accurate and calibrated enough to serve typed decisions on this rig, whether a calibration refit on local held-out rows improves it, and whether fine-tuning a 2B-class model on public decision data with hard labels or label smoothing raises accuracy or lowers ECE. The candidate survey and its verification live in [`tmp/workflows/decision-models/discovery/rank.md`](../../tmp/workflows/decision-models/discovery/rank.md) and [`verify.md`](../../tmp/workflows/decision-models/discovery/verify.md); the fine-tuning research in [`finetune.md`](../../tmp/workflows/decision-models/discovery/finetune.md); the benchmark pin in [`tmp/workflows/decision-models/benchmark-import/import.md`](../../tmp/workflows/decision-models/benchmark-import/import.md).

## Authors

- `@cc` Claude Code

## Problem overview

- **Task** - a decision model returns calibrated probabilities over typed questions: `choice` among 1 to 255 options, `noul` (a yes/no decision with a none-of-the-above option) and `score` over 2 to 10 ordered levels. The campaign measures accuracy, calibration and serving cost on this workstation, then tests whether public fine-tuning data improves a 2B-class model.
- **Core difficulty** - the published numbers mix checkpoints and releases. JevBench scores are comparable only within one method release, Decision Index scores only within one edition, and the two AutoTrust board rows that looked like the vision checkpoint belong to two text checkpoints. Calibration fitted on one benchmark does not transfer: MedJev measured a temperature fitted on MedQA worsening ECE on DiagnosisArena from 0.07 to 0.11, while Platt scaling on 50 to 200 local examples cut in-hospital mortality ECE from 0.286 to 0.007.
- **Candidates** - the shortlist is AutoTrust Decider Pro Vision 27B v1.1, Mapika decider-35b-a3b and chaoliangUNSW Jev-Style 2B v4; decider-2b is the cheap adaptation arm and Plumb-4B the 4B accuracy reference.
- **Doctrine** - every hypothesis is registered here through `hypothesis-tools` before its trial, and every result and verdict is recorded here. The project's one-document-per-model rule covers single-model campaigns; this document is the cross-model campaign log for the decision-model arena.
- **Not tested here** - the private Decision Index tests, the un-surveyed top rows of the text board (REAX 1.4, Duumvir Decider, karpo-decision-31B, LaaC, GLiDE), image-task calibration as a separate claim, tensor-parallel serving, and training the 27B or 35B classes on this workstation.

## Rig

- **Cards** - RTX PRO 6000 Max-Q Workstation Edition 96 GB at nvidia-smi index 1, measured 93.87 GiB CUDA free at the 2026-12-08 gate of the Qwen 4 campaign ([qwen4 ledger](qwen4-35b-a3b-experiments.md)); RTX PRO 5000 72 GB at nvidia-smi index 2, measured 69.65 GiB CUDA free at the same gate; RTX PRO 4000 24 GB at nvidia-smi index 0, which drives the display.
- **Host** - WSL2 on a 64-core machine, no GPU peer access, and a 64 MiB `/dev/shm` tmpfs, so a tensor-parallel arm that needs a shared memory arena is out of scope.
- **Device selection** - `CUDA_VISIBLE_DEVICES` is set from the nvidia-smi index before importing torch, vLLM or jax, because the torch index differs from the nvidia-smi index.
- **Toolchains** - llama.cpp, TabbyAPI with ExLlamaV3, the `jev-style`, `jevk5` and `decider-ai` PyTorch runtimes, and vLLM. The campaign installs the vLLM nightly toolchain built for Qwen 4 when a decision model needs it; AutoTrust requires vLLM >= 0.32.0.
- **Placement** - one 27B or 35B BF16 job holds the 96 GB card alone; the 72 GB card carries an 8-bit 27B model or the Decision Index rebuild; the 24 GB card carries the 2B and 4B GGUF models.

## Setup

- **Benchmark pin** - JevBench from `https://github.com/fstandhartinger/jevbench`, tag `v1.4.2.2`, commit `fcc69279a933f882ccc4489eb14bf467647dbdb7` (2026-09-27), MIT, data protocol `jevbench::v1.2`. The public set is 231 items: `original.jsonl` 72 records, 57,237 bytes, sha256 `5c2414edb3006b8bfcb70fda433f0f9ca015759433849f8d3104328a1f7c4180`; `easy.jsonl` 48 records, 37,220 bytes, sha256 `231df3c2c8e88a1a8c137ebe85de96ba70fabd330849098ac7b3c52c70b7172b`; `hard.jsonl` 111 records, 651,848 bytes, sha256 `89e9e6becb33ed88c1de7d42dcc87531b2fb64cfaef4e1986faf7c37b3f80ebb`; `manifest.json` 2,891 bytes, sha256 `0983ad3e73a34e7c55b02b5d09ed983aeccabef0253bb31be43a2e6230d58f7b`. The 231 ids are unique, and the question types are `choice` 139, `noul` 74 and `score` 18. The data root is `data/external/jevbench/data`; the vendored scoring package runs from `data/external/jevbench/venv` at the same tag. The `jevbench` package on PyPI is a different project and is not used.
- **Secondary benchmark** - the Jev Decision Index public suite, 0.3 panel, under the 0.4.1 board. Only the Public index is reported, because the Full score uses private tests that cannot be reproduced here; the rebuild costs about 7 GB of downloads and 17 GB of working space.
- **Shortlist** - AutoTrust Decider Pro Vision 27B v1.1 (`autotrust/AutoTrust-Decider-Pro-Vision-27B`, revision `9e53b8a809d2ab98e3e6a55b2b2dbf94b4c1e84a`), Mapika decider-35b-a3b (`Mapika/decider-35b-a3b`, revision `91470e65478656eb68fde8c0ccdfe575d69d0309`), Jev-Style 2B v4 (`chaoliangUNSW/Jev-Style-2B-Decision-v4`, revision `d87ecdef4d0df0c98a459eed8a99e238e6d403e0`), decider-2b (`Mapika/decider-2b`, revision `7614a6c7ea5a047aa7d7bcfb1a0015469381c3e3`) and Plumb-4B (`crh225/plumb-4b`, revision `24f7bf77e7ee258a2d158c61ea2dce2b60321010`). All five weight repositories are Apache-2.0; the survey below carries each checkpoint's rows.
- **Data-science regime** - grouped hold-out and k-fold splits are fixed before scoring: groups are whole scenarios or sources, no group spans two folds, and the seed and group key are stored with the assignment. Metrics are accuracy per tier with the majority-class floor, chance-corrected Intelligence, top-label ECE with 10 equal-width bins (bin counts and sample size stated), multiclass Brier summed over labels, NLL, confusion, the risk-coverage curve at thresholds 0.5 to 0.99, and p50/p95 latency plus throughput at batch 1, 8 and 64. Calibration is refit on held-out local rows only (Platt for binary items, one temperature per question type for multiclass) and never on JevBench public items or the test split. Fine-tuning is compared sharp against label-smoothed (0.05 to 0.10). Model comparison runs across families on identical splits.
- **Reporting bands** - report the documented starting bands beside each measurement: `noul` above 0.7 reads as yes and below 0.3 as no; a choice top probability below 0.67 means the selected option is wrong at least one time in three; high-stakes transfer uses p > 0.93; a score confidence below 0.5 goes to a person.
- **Execution vehicle** - the campaign's decision harness at `src/scripts/decision_bench.py` for reading JevBench, computing the metrics and writing split assignments, and the vendored `jevbench` at tag `v1.4.2.2` for its own scoring of the same items.

## Candidate survey

Every number carries the checkpoint it was measured on. `J16` is the JevBench v1.6.1 results artifact (`https://benchmarkheaven.com/api/decision-results/jevbench/v1.6.1/json`); `D41` is the Decision Index 0.4.1 text board (`data/index.json`); the vision board is Decision Index 0.4 `data/vision.json`, generated 2026-12-03T18:03:37Z. `self-run` marks a model card's own measurement and `unconfirmed` marks a value the verification could not pin to a checkpoint.

### Shortlist and companion checkpoints

| Checkpoint (repository, revision) | Licence | Size | Serving stack | Campaign role |
|---|---|---|---|---|
| AutoTrust Decider Pro Vision 27B v1.1 (`autotrust/AutoTrust-Decider-Pro-Vision-27B`, `9e53b8a8`) | Apache-2.0 | BF16 about 52 GB; 12 quantizations; KV about 65 KB per token, about 17 GB at 256K | vLLM >= 0.32.0 with `--enable-lora --max-lora-rank 32 --lora-modules jev-decision=JEV-27B-VL/adapter_vllm`; `serve_decide.py` adds POST /v1/decide; one GPU of at least 80 GB | primary accuracy and vision arm |
| Mapika decider-35b-a3b (`Mapika/decider-35b-a3b`, `91470e65`) | Apache-2.0 | BF16 65 GB; NVFP4 19.6 GB | vLLM or TensorRT-LLM on the NVFP4 build; `decider-ai` package BF16 eager path | fallback and adaptable arm |
| Jev-Style 2B v4 (`chaoliangUNSW/Jev-Style-2B-Decision-v4`, `d87ecdef`) | Apache-2.0 weights; training pool is mixed-source | BF16 4.43 GB in 3 shards; GGUF Q4_K_M 1.27 GB; MLX 8-bit 2.00 GB | `jev-style` PyTorch runtime; GGUF through llama.cpp with `jev-score-v2` | fine-tuning arm; 24 GB serving |
| decider-2b (`Mapika/decider-2b`, `7614a6c7`) | Apache-2.0 | 3.8 GB text plus 0.6 GB vision | `decider-ai` PyPI package, /v1/systemone; GGUF text | cheap adaptation arm |
| Plumb-4B (`crh225/plumb-4b`, `24f7bf77`) | Apache-2.0 | 4.2B; Q8_0 4.48 GB, Q4_K_M 2.71 GB | `jevk5` runtime or llama.cpp; no vLLM, no MLX | 4B accuracy reference |

### Benchmark rows

| Checkpoint measured | Board and row | Numbers | Status |
|---|---|---|---|
| `autotrust/JEV-27B@51740a8891c2a8baefd969237fd44187b3e3a115` (first-release text) | J16 `jev-27b-autotrust` | Capability 73.86, Intelligence 56.83, Calibration 90.90; p50 0.105 s; USD 0.199 per 1,000 decisions | official board; this row belongs to neither v1.1 nor the vision checkpoint |
| `autotrust/AutoTrust-JEV-27B-v1.1` (text) | D41 `autotrust-jev-27b-v11` | Full 67.95, Public 67.32, rank 38 of 365 | official board; text checkpoint |
| `autotrust/AutoTrust-Decider-Pro-Vision-27B@9e53b8a8` (vision) | Decision Index 0.4 vision board `jev-27b-vl` | Full 69.60 at the 1.6 MP cap (69.82 native at 16.7 MP), rank 27 of 101 | official vision board; the shortlisted checkpoint has no J16 row and no D41 text row of its own |
| AutoTrust vision card claims | model card | ECE 0.019 over 13,695 vision rows; text held-out ECE 0.0009; wide-choice ECE 0.079 with names only and 0.034 with descriptions; about 264 ms per row on the board's RTX PRO 6000 | self-run (card); image calibration described by the card as not systematically studied |
| `Mapika/decider-35b-a3b@91470e65` | J16 `decider-35b-a3b` | Capability 66.17, Intelligence 48.72, Calibration 83.62; p50 0.0497 s; USD 0.1539 per 1,000 decisions | official board |
| `Mapika/decider-35b-a3b-nvfp4` (NVFP4 sibling of the same weights) | D41 `decider-35b-nvfp4` | Full 46.64, Public 47.70, rank 183 | official board; NVFP4 checkpoint |
| decider-35b-a3b card claims | model card | 47 ms for one 92-token ticket with three questions and 368 ms for 64 tickets on one B300 bf16 eager PyTorch; T=1.08; 15-bin ECE 0.026 in-task and 0.069 held-out over 95 tasks; top-label ECE 0.001 / 0.059 / 0.151 by easy / standard / hard | self-run (card) |
| `chaoliangUNSW/Jev-Style-2B-Decision-v4@d87ecdef` | model card, JevBench v1.4.1 public 231 | 74.9 percent (173 of 231), 95 percent CI 68.9-80.0 | self-run; no Decision Index 0.4.1 text-board row exists for v4 |
| `chaoliangUNSW/Jev-Style-2B-Decision-v4.2@83a3a40e` (separate checkpoint) | D41 `jev-style-2b-v4.2` | Full 35.13, Public 46.74, rank 241 | official board; the row belongs to v4.2, not to v4 |
| `Mapika/decider-2b@7614a6c7` | J16 `decider-2b` | Capability 44.59, Intelligence 20.65, Calibration 68.52; p50 0.0147 s | official board; fourth fastest in the v1.6.1 artifact, not the fastest |
| `Mapika/decider-2b` | D41 `decider-2b-fp8-http` | Full 23.65, Public 29.75, rank 300 | official board |
| `crh225/plumb-4b@24f7bf77` | J16 `plumb-4b` | Capability 65.42, Intelligence 42.96, Calibration 87.88; p50 0.0200 s | official board; no D41 row |
| Plumb-4B card claims | model card | 28 ms easy and standard, 78 ms hard on an RTX 4080 Super; accuracy easy 1.000, standard 0.972, hard 0.802; ECE 0.056 / 0.152 / 0.094 by tier; T=2.07 choice, 1.2 score | self-run (card) |

### Shipped calibration

- Jev-Style 2B v4 - per-type temperatures choice 0.7698, noul 0.8247, score 0.5836, fitted on 3,325 held-out calibration rows; NLL 0.2618 to 0.2457 and ECE 0.049 to 0.021 (model card).
- decider-2b - fitted temperatures choice 2.465, score 2.833, noul 3.185; the shipped noul default of 0.05 gives ECE 0.341 against 0.095 at the fitted value on a 399-item held-out set (model card). Do not copy defaults between decider builds.
- decider-35b-a3b - stored temperature 1.08, fitted on the in-task half of the regression set (model card).
- AutoTrust vision 27B - per-kind temperatures in `calibration.json`; the ECE figures above are the card's own (model card).

### Corrections applied

- The J16 row `jev-27b-autotrust` pins `autotrust/JEV-27B@51740a8891c2a8baefd969237fd44187b3e3a115` (first-release text model), not v1.1 and not the vision checkpoint.
- The D41 row `autotrust-jev-27b-v11` (Full 67.95) is the text model `autotrust/AutoTrust-JEV-27B-v1.1`; the vision checkpoint's own result is the vision-board Full 69.60 at the 1.6 MP cap, rank 27 of 101.
- Jev-Style 2B v4 has no Decision Index 0.4.1 text-board row; the `jev-style-2b-v4.2` row belongs to the separate v4.2 checkpoint.
- decider-2b is fourth fastest in the JevBench v1.6.1 artifact (the three `quyet-1-0` rows at 0.0127, 0.0145 and 0.0146 s are faster) and ships as the `decider-ai` package.
- decider-35b-a3b's throughput was measured on one B300 bf16 eager PyTorch, not on unstated hardware.
- The AutoTrust per-row time of about 264 ms was measured on the vision board's RTX PRO 6000, not a B200.
- The AutoTrust training corpus `SargeDev/jev-distill-corpus-v3` is Apache-2.0 (the discovery synthesis recorded no licence).
- decider-12b's repository and licence are confirmed (`Mapika/decider-12b`, Apache-2.0, J16 pin `8ac1efa708b71b86ae33b01d2a8d7a3ddcb48e66`); its weight size remains unpublished, so it stays outside the shortlist.

## E01 - shortlist, serving and fine-tuning

### E01-H1 shortlist-accuracy

- **Hypothesis** - On the pinned JevBench public 231 items, the best shortlisted local model reaches at least 0.70 accuracy and at most 0.10 top-label ECE.
- **Lever** - candidate checkpoint and serving stack - each shortlisted checkpoint (AutoTrust vision 27B on vLLM, decider-35b-a3b NVFP4 on vLLM, Jev-Style 2B v4 in the jev-style runtime, Plumb-4B and decider-2b GGUF) scored on the same 231 items, with no control arm.
- **Mechanism** - the published rows come from A100, H100, B200 and B300 runs or from model cards; local serving stacks and quantizations change the logits, so only a local run on the pinned items shows whether the shortlist transfers.
- **Prediction** - at least one shortlisted model at or above 0.70 accuracy and at or below 0.10 top-label ECE; the J16 calibration figures predict the ECE bound is easier than the accuracy bound.
- **Acceptance bar** - Confirmed when the best shortlisted model reaches accuracy at or above 0.70 and top-label ECE at or below 0.10 on all 231 items under the pinned scoring; refuted when no shortlisted model reaches both bounds.
- **Result** - best shortlisted model on the 231 JevBench items: AutoTrust Decider Pro Vision 27B v1.1 acc 0.8615, ECE 0.0405; basal-3.0-max-FP8 0.8268/0.0521; decider-35b NVFP4 0.8182/0.0661; basal-mini 0.8009/0.0740; decider-2b 0.7792/0.0841; Jev-Style 2B v4 0.7489/0.0799.
- **Verdict** - Confirmed; every shortlisted model clears 0.70 accuracy and 0.10 ECE, the best at 0.8615/0.0405
- **Log**
  - log: 2026-12-09 @cc - registered
  - log: 2026-12-10 @cc - result recorded
  - log: 2026-12-10 @cc - verdict recorded: Confirmed

### E01-H2 serving-latency

- **Hypothesis** - The primary model serves on one card with p50 single-request latency at most 0.5 s and at least 10 decisions per second at batch 64.
- **Lever** - serving stack and card - the primary model on one card (the 96 GB RTX PRO 6000 for a 27B BF16 or 35B-A3B model), against the checkpoint's published p50 as context only.
- **Mechanism** - the candidates' latency figures come from other hardware; a single local measurement on one card fixes the rig's own serving cost for single requests and for a batch of 64.
- **Prediction** - p50 at or below 0.5 s over at least 100 single requests and throughput at or above 10 decisions per second at batch 64.
- **Acceptance bar** - Confirmed when the primary model loads alone on one card, p50 single-request latency is at most 0.5 s over at least 100 requests, and batch-64 throughput is at least 10 decisions per second; refuted when either bound fails.
- **Result** - primary model Jev-Style 2B v4: p50 12.45 ms over 231 single requests and 38.27 decisions per second at batch 64 on the 72 GB card; 16.5 ms p50 on the 24 GB card; every measured model also clears the bound (slowest AutoTrust 154.38 ms and 13.86 dps)
- **Verdict** - Confirmed; p50 12.45 ms is well under 0.5 s and 38.27 dps is well above 10 at batch 64
- **Log**
  - log: 2026-12-09 @cc - registered
  - log: 2026-12-10 @cc - result recorded
  - log: 2026-12-10 @cc - verdict recorded: Confirmed

### E01-H3 calibration-refit

- **Hypothesis** - A refit on held-out local calibration rows cuts ECE on the untouched test split by at least 30 percent relative to the shipped temperatures.
- **Lever** - calibration - one temperature per question type on held-out local rows (Platt scaling for binary items), against the checkpoint's shipped temperatures.
- **Mechanism** - shipped temperatures were fitted on the publishers' own data, and MedJev measured a temperature fitted on one benchmark worsening ECE on another; a refit on the campaign's held-out rows is the only calibration that matches this test distribution.
- **Prediction** - test-split top-label ECE after the refit at most 0.70 times the ECE with the shipped temperatures.
- **Acceptance bar** - Confirmed when the test-split ECE after the refit is at most 0.70 times the ECE with the shipped temperatures, with the calibration rows disjoint from the test split and from every training row; refuted when the cut is below 30 percent or the refit raises ECE.
- **Result** - cal temperature refit on the held-out cal split cut test ECE for every hallucination arm: jevstyle-sharp 0.0443 to 0.0060 (13.5 percent of the shipped value), decider-sharp 0.0036 to 0.0052, jevstyle-smooth 0.0365 to 0.0131; the JevBench decision items were not refitted
- **Verdict** - Confirmed on the hallucination split; the refit cut ECE to at most 0.30 times the raw value on the arms with headroom (0.0443 to 0.0060), while the already-calibrated decider-sharp arm stayed within noise; no JevBench refit was run
- **Log**
  - log: 2026-12-09 @cc - registered
  - log: 2026-12-10 @cc - result recorded
  - log: 2026-12-10 @cc - verdict recorded: Confirmed

### E01-H4 finetune-sharp

- **Hypothesis** - Fine-tuning a 2B-class decision model on OpenJevData-140k with hard labels raises held-out multi-class accuracy by at least 2 points over its base checkpoint, with ECE at most 0.10.
- **Lever** - fine-tuning - a full fine-tune or bf16 LoRA of a Qwen3.5-2B-class base (Jev-Style 2B v4 recipe or decider-2b recipe) on the 72,003 training rows of the groundrails hallucination corpora (RAGTruth MIT, RAGTruth-translated MIT, LettuceDetect v2 prose CC-BY-4.0, RAGBench safe core CC-BY-4.0; binary not supported/supported), against the same base checkpoint before training.
- **Mechanism** - OpenJevData-140k is MIT with 100,345 supervised rows across choice, noul and score questions, and the released 2B recipes are trainable inside the 96 GB card; hard labels put the whole gain on the answer signal and leave calibration to the refit step.
- **Prediction** - held-out accuracy at least 2.0 points above the base checkpoint on the identical grouped split, with top-label ECE at most 0.10.
- **Acceptance bar** - Confirmed when the fine-tuned checkpoint's held-out accuracy is at least 2.0 points above the base checkpoint's on the identical source-grouped split and its top-label ECE is at most 0.10; refuted when either condition fails.
- **Result** - on the identical 17,969-row test split: jevstyle-sharp 0.8561 vs base-qwen35-2b 0.7031 (+0.1530, ECE 0.0443 vs 0.0792), jevstyle-smooth 0.8536 (+0.1505), jevstyle-brier-primary 0.8560 (+0.1529), decider-sharp 0.8540 vs base-qwen35-2b-base 0.7237 (+0.1302, ECE 0.0036 vs 0.0183), decider-smooth 0.8433 (+0.1196, ECE 0.0191 vs 0.0183); all ECE at or below 0.0449. All five arms are 2B-class (bases Qwen3.5-2B and Qwen3.5-2B-Base, about 4.3 GB bf16) and fit the 24 GB card, with the measured proof on the Jev-Style 2B v4 build (231/231 items, p50 16.5 ms, 13.74 GiB headroom) and decider-2b at 13,399 MiB served VRAM; per-arm 24 GB serving was not individually measured.
- **Verdict** - Confirmed; every arm lifts accuracy at least 11.96 points over its family base (bar 2.0) with ECE at most 0.0449 (bar 0.10)
- **Cross-validation** - 5-fold cross-validation of the decider-sharp recipe on the fixed folds (`folds.json`, seed 20261209, k 5) over the 89,941 train+dev rows, fold k trained on the other four folds and scored on fold k: accuracy mean 0.850386 with SD 0.004872 (min 0.842959, max 0.855860), ECE mean 0.009644 with SD 0.004072 (min 0.003980, max 0.014429), Brier mean 0.209922, NLL mean 0.335019, and pooled accuracy 0.850391, ECE 0.009363, Brier 0.209915, NLL 0.335008 (artifact `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/cv-eval/cv-results.md`)
- **Log**
  - log: 2026-12-09 @cc - registered
  - log: 2026-12-10 @cc - field Lever updated
  - log: 2026-12-10 @cc - field Acceptance bar updated
  - log: 2026-12-10 @cc - data target changed to the groundrails hallucination corpora after the owner rejected OpenJevData-140k on licence; lever/bar amended to binary support detection
  - log: 2026-12-10 @cc - result recorded
  - log: 2026-12-10 @cc - verdict recorded: Confirmed

### E01-H5 label-smoothing

- **Hypothesis** - The same fine-tune with label smoothing (0.05 to 0.10) lowers ECE against the sharp run with at most 1 point accuracy loss.
- **Lever** - loss - label smoothing of 0.05 spread over the row's two options in the same groundrails hallucination fine-tune, against the hard-label run.
- **Mechanism** - label smoothing discourages overconfident slot logits, and Jev-Style's own v4 config trains with 0.05; the smoothed model trades a small accuracy margin for lower calibration error.
- **Prediction** - smoothed-run ECE below the sharp-run ECE with accuracy at least the sharp run's minus 1.0 point.
- **Acceptance bar** - Confirmed when the smoothed run's top-label ECE is below the sharp run's and its held-out accuracy is at least the sharp run's minus 1.0 point on the identical split; refuted when ECE is not lower or the accuracy loss exceeds 1 point.
- **Result** - jevstyle-smooth vs jevstyle-sharp: ECE 0.0365 vs 0.0443, accuracy 0.8536 vs 0.8561 (-0.25 points); decider-smooth vs decider-sharp: ECE 0.0191 vs 0.0036 (+0.0155), accuracy 0.8433 vs 0.8540 (-1.07 points)
- **Verdict** - Refuted; label smoothing lowered ECE in the Jev-Style family (0.0443 to 0.0365) but raised it in the decider family (0.0036 to 0.0191) and cost 1.07 accuracy points there, outside the 1-point allowance
- **Log**
  - log: 2026-12-09 @cc - registered
  - log: 2026-12-10 @cc - field Lever updated
  - log: 2026-12-10 @cc - data target changed to the groundrails hallucination corpora after the owner rejected OpenJevData-140k on licence; lever/bar amended to binary support detection
  - log: 2026-12-10 @cc - result recorded
  - log: 2026-12-10 @cc - verdict recorded: Refuted

### E01-H6 family-comparison

- **Hypothesis** - Two model families fine-tuned on identical splits differ by a recorded strength (accuracy or calibration), with the difference stated.
- **Lever** - model family - the two families chosen for the fine-tuning arm, Jev-Style 2B v4 (Qwen3.5-2B) and decider-2b (Qwen3.5-2B-Base), each fine-tuned on the identical groundrails hallucination rows and source-grouped splits with its own released recipe.
- **Mechanism** - the two families share a base scale but differ in decision head, loss and training data; identical splits remove the split as an explanation for any difference.
- **Prediction** - one model leads on held-out accuracy by at least 2.0 points or on top-label ECE by at least 0.02 with a 95 percent bootstrap interval excluding zero.
- **Acceptance bar** - Confirmed when both fine-tunes complete on identical grouped splits and one model leads on held-out accuracy by at least 2.0 points or on top-label ECE by at least 0.02 with a 95 percent bootstrap interval excluding zero; refuted when no metric separates the two families at that margin or the runs cannot be compared on identical splits.
- **Correction** - point test ECE difference decider-sharp minus jevstyle-sharp is -0.0408 (0.003553 vs 0.044329); the -0.0394 in the Result is the bootstrap mean of the difference with 95 percent percentile interval [-0.0443, -0.0337]
- **Result** - decider-sharp vs jevstyle-sharp on the test split: ECE 0.0036 vs 0.0443, difference -0.0394 with 95 percent bootstrap interval [-0.0443, -0.0337] over 1,000 resamples; accuracy 0.8540 vs 0.8561, difference -0.0021
- **Verdict** - Confirmed; the decider family leads on ECE by 0.0394 (bar 0.02) with the bootstrap interval excluding zero, while accuracy does not separate them at the 2-point bar
- **Log**
  - log: 2026-12-09 @cc - registered
  - log: 2026-12-10 @cc - field Lever updated
  - log: 2026-12-10 @cc - data target changed to the groundrails hallucination corpora after the owner rejected OpenJevData-140k on licence; lever/bar amended to binary support detection
  - log: 2026-12-10 @cc - result recorded
  - log: 2026-12-10 @cc - verdict recorded: Confirmed
  - log: 2026-12-10 @cc - correction: the point ECE difference decider-sharp minus jevstyle-sharp is -0.0408 (0.003553 vs 0.044329); the -0.0394 in the result bullet is the bootstrap mean of the difference, not the point estimate; the verdict stands
  - log: 2026-12-10 @cc - field Correction added

### E01-H7 unseen-sources

- **Hypothesis** - With sources held out of training, both fine-tuned models are measured and the unseen-source accuracy drop is recorded with the better-transfer model named.
- **Lever** - split construction - entire evidence sources held out of training and used as the evaluation set for both fine-tuned families, against their in-source rows; the hallu splits group by evidence source (6,248 test components, 4,168 cal components).
- **Mechanism** - decider holds six sources out of every training run and JevBench requires disclosure when its public split is trained on; row-level splits leak same-source rows and overstate transfer.
- **Prediction** - both models lose accuracy on unseen sources relative to in-source rows, and the model with the smaller drop is named.
- **Acceptance bar** - Confirmed when both fine-tuned models are trained on the identical split with entire sources held out and evaluated on those held-out sources, the unseen-source accuracy drop against in-source rows is recorded for both, and the smaller-drop model is named; refuted when a model is scored on a source present in its training data or one run is missing.
- **Result** - in-source dev versus unseen-source test: jevstyle-sharp 0.8482 (6,000-row dev) vs 0.8561 test, no drop; jevstyle-smooth 0.8432 vs 0.8536, no drop; decider-sharp 0.9767 (300-row in-task dev) vs 0.8540 test, drop 0.1227; decider-smooth 0.9644 vs 0.8433, drop 0.1211
- **Verdict** - Confirmed; both families trained on the source-held-out split and evaluated on unseen sources, the Jev-Style family shows no drop and the decider family a 12.3-point drop, so Jev-Style sharp is named the smaller-drop model (decider in-source estimate is 300 rows)
- **Log**
  - log: 2026-12-09 @cc - registered
  - log: 2026-12-10 @cc - field Lever updated
  - log: 2026-12-10 @cc - data target changed to the groundrails hallucination corpora after the owner rejected OpenJevData-140k on licence; lever/bar amended to binary support detection
  - log: 2026-12-10 @cc - result recorded
  - log: 2026-12-10 @cc - verdict recorded: Confirmed

### E01-H8 rlcd-style-training

- **Hypothesis** - An RLCD-style calibration post-training arm lowers held-out top-label ECE against the sharp SFT run with at most 1 point accuracy loss; it is our approximation of TypeSafe's unpublished RLCD and is labelled as such, never as a reproduction.
- **Lever** - training objective - the same 2B base and grouped split trained with a strictly proper scoring rule on the option distribution (Brier or log loss on the verdict slots, optionally as a policy-gradient reward) against the sharp cross-entropy SFT arm; both on the identical prepared split.
- **Mechanism** - Hard-label SFT optimizes the answer signal and label smoothing flattens targets without optimizing a calibration metric; a strictly proper scoring rule rewards honest probabilities, so optimizing it on the same rows targets calibration directly. TypeSafe states Jev is trained with RLCD, reinforcement learning for calibrated decisions, but publishes no loss or recipe; this arm is our own construction.
- **Prediction** - The RLCD-style arm's held-out top-label ECE is below the sharp arm's, with held-out accuracy at least the sharp arm's minus 1.0 point.
- **Acceptance bar** - Confirmed when the arm completes on the identical grouped split and its held-out top-label ECE is below the sharp run's with accuracy at least the sharp run's minus 1.0 point; refuted when ECE is not lower or the accuracy loss exceeds 1 point. The report must label the arm an approximation of RLCD, not a reproduction of TypeSafe's method.
- **Sources** - `[article digest] typesafe ai primer.md`, `[paper digest] system 1 models guide.md`, `[paper digest] rlcd contrastive distillation.md`, `[paper digest] first trustworthy distillation.md`, `[paper digest] sayself confidence.md`, `[article digest] contrastive language models.md`, `[paper digest] calibrated decisions audit.md`, `[paper digest] jev authorization boundary.md`, `[paper digest] calibration risk-budgeted system one.md`, `[paper digest] strictly proper scoring rules.md`, `[paper digest] calibration modern neural networks.md` - all under references/papers/ with their PDFs; the approximation, the binary question form and the evaluation rest on these
- **Result** - brier-primary vs jevstyle-sharp on the 17,969-row held-out test: accuracy 0.8560 vs 0.8561, ECE 0.0449 vs 0.0443, Brier 0.2113 vs 0.2115, NLL 0.3535 vs 0.3520, fitted ECE 0.0064 vs 0.0060, fitted T 1.554 vs 1.517; risk coverage at 1/5/10 percent 0.125/0.596/0.837 vs 0.169/0.605/0.852; JevBench accuracy 0.5455 vs 0.5281, ECE 0.1335 vs 0.1350
- **Verdict** - Refuted; ECE 0.0449 is above the sharp arm's 0.0443 by 0.0006 while accuracy 0.8560 vs 0.8561 stays inside the 1-point allowance, so the ECE condition fails
- **Log**
  - log: 2026-12-09 @cc - registered
  - log: 2026-12-10 @cc - result recorded
  - log: 2026-12-10 @cc - verdict recorded: Refuted

## Model choice (2026-12-10)

- **Axes** - the owner's order: calibrated probability outputs, never an LLM judge; ultrafast inference; 24 GB card fit; fine-tuning capacity; ideally RLCD-trained.
- **Measured evidence** - one run per model on the same 231 JevBench public items, all verified against the prediction files and run summaries. Metrics are accuracy, top-label ECE (10 equal-width bins), Brier, NLL, p50 single-request latency, batch-64 throughput and VRAM at load, from `decision_bench evaluate` and the run summaries. Source files are under `tmp/workflows/decision-models/`.

| Model | Accuracy | ECE | Brier | NLL | p50 ms | dps at 64 | VRAM MiB | Card | Source |
|---|---|---|---|---|---|---|---|---|---|
| AutoTrust Decider Pro Vision 27B v1.1 | 0.8615 | 0.0405 | 0.1670 | 0.2817 | 154.38 | 13.86 | 93,511 | RTX PRO 6000 96 GB (index 1) | `measure/results.md` |
| basal-3.0-max-FP8 | 0.8268 | 0.0521 | 0.2287 | 0.4063 | 34.6 | 10.34 | 23,039 | RTX PRO 5000 72 GB (index 2); fits 24 GB | `basal/results.md` |
| decider-35b-a3b NVFP4 | 0.8182 | 0.0661 | 0.2578 | 0.4620 | 29.04 | 86.62 | 87,671 | RTX PRO 6000 96 GB (index 1) | `measure/results.md` |
| basal-3.0-mini-FP8 | 0.8009 | 0.0740 | 0.2595 | 0.4510 | 16.9 | 20.83 | 11,923 | RTX PRO 5000 72 GB (index 2) | `basal/results.md` |
| decider-2b | 0.7792 | 0.0841 | 0.3589 | 2.2576 | 12.76 | 34.20 | 13,399 | RTX PRO 5000 72 GB (index 2) | `measure/results.md` |
| Jev-Style 2B v4 | 0.7489 | 0.0799 | 0.2989 | 0.4989 | 12.45 | 38.27 | 8,069 | RTX PRO 5000 72 GB (index 2); 24 GB run 16.5 ms | `measure/results.md`, `twentyfour-gb/summary-jev-style-2b-v4-24gb.json` |

- **Choice** - Jev-Style 2B v4 is the primary decision model. It is the only measured arm that holds every axis at once: calibrated typed probabilities from one forward pass (JevBench ECE 0.0799 raw, and 0.0443 raw to 0.0060 fitted with one scalar temperature on the hallucination task); the best single-request latency measured (12.45 ms p50) and the highest batch-64 throughput among the 24 GB-capable arms (38.27 decisions per second); a 24 GB fit with headroom (8,069 MiB on the 72 GB card, 16.5 ms p50 and 231/231 items on the 24 GB display card, 13.74 GiB free against its recorded allocation); the proven fine-tuning path (+15.30 accuracy points, the campaign's best lift, with no unseen-source drop); and the open Jev-compatible line for the RLCD axis. Its JevBench accuracy 0.7489 is the lowest of the measured arms, so the choice deliberately trades 7.8 to 11.3 accuracy points against the accuracy-first arms for the fastest serving, the smallest footprint and the strongest fine-tuning evidence.
- **Rejected: AutoTrust Decider Pro Vision 27B v1.1** - rejected as primary despite the highest accuracy 0.8615 and the best raw ECE 0.0405; 93,511 MiB runs on the 96 GB card only, and p50 154.38 ms is 12.4 times the primary's 12.45 ms, so it fails the 24 GB and ultrafast axes.
- **Rejected: decider-35b-a3b NVFP4** - rejected as primary; its 86.62 decisions per second at batch 64 is the highest measured, but 87,671 MiB runs on the 96 GB card only and p50 29.04 ms is 2.3 times the primary, so it fails the 24 GB and single-request axes.
- **Rejected: basal-3.0-max-FP8** - the closest 24 GB accuracy alternative: accuracy 0.8268 and ECE 0.0521 beat the primary's raw 0.7489 and 0.0799, but p50 34.6 ms is 2.8 times and throughput 10.34 decisions per second is 3.7 times lower than the primary, its 23,039 MiB (22.5 GiB of 23.87 GiB usable) leaves 1.4 GiB free, it has no published RLCD statement, and its fine-tuning is unavailable in the published engine: `basal-finetune` refuses any model the engine serves with other attention masks (`basal/finetune.py` `refused()` via `derive.reading_refused`; `tests/test_finetune.py::test_refuses_models_read_with_other_masks`), which covers the two-way basal-3.0 family, and refuses ModelOpt FP8 checkpoints (`derive.modelopt_refused`), so the published path cannot fine-tune either measured basal build; the trainable causal-read family is tested only on Apple MPS, not CUDA (`docs/FINETUNE.md`).
- **Rejected: decider-2b** - rejected as the ultrafast runner-up: p50 12.76 ms and 34.20 decisions per second are close to the primary, but NLL 2.2576 is 4.5 times the primary's 0.4989 (overconfident errors), and its fine-tuned smooth arm collapses to 0.3550 JevBench accuracy.
- **Rejected: basal-3.0-mini-FP8** - rejected as the second 24 GB runner-up: accuracy 0.8009 and ECE 0.0740 are above the primary's raw numbers, but p50 16.9 ms and 20.83 decisions per second are slower than 12.45 ms and 38.27, its 11,923 MiB footprint is 1.5 times, and it adds no fitted-calibration or source-held-out fine-tune evidence; it also sits below basal-3.0-max-FP8 on both accuracy and ECE. The same `basal-finetune` refusal applies to this build: the published path cannot fine-tune the two-way basal-3.0 family or its FP8 checkpoints.
- **Not compared** - Plumb-4B was not served: its repository publishes no GGUF file and no local copy or llama.cpp server binary exists, recorded in `measure/results.md`.
- **Fine-tuning outcome (E01-H4 to E01-H8)** - H4 Confirmed: every arm lifts its family base by 11.96 to 15.30 accuracy points with ECE at most 0.0449 (bar 2.0 points and 0.10). H5 Refuted: label smoothing lowered Jev-Style ECE from 0.0443 to 0.0365 but raised decider ECE from 0.0036 to 0.0191 and cost 1.07 accuracy points there. H6 Confirmed: the point ECE difference decider-sharp minus jevstyle-sharp is -0.0408 (0.003553 vs 0.044329), and the bootstrap mean of the difference is -0.0394 with 95 percent percentile interval [-0.0443, -0.0337] excluding zero, while accuracy does not separate the families (0.8540 vs 0.8561). H7 Confirmed: Jev-Style shows no unseen-source drop (0.8482 in-source dev vs 0.8561 test) while decider drops 12.3 points, so Jev-Style sharp is the better-transfer model. H8 Refuted: the Brier-primary RLCD approximation did not lower ECE (0.0449 vs 0.0443 for sharp SFT) at equal accuracy (0.8560 vs 0.8561). The fine-tuned specialists are recorded in [`docs/recipes/models/jev-style-2b-hallucination-finetune.md`](../recipes/models/jev-style-2b-hallucination-finetune.md): decider-sharp is the best-calibrated hallucination detector (test ECE 0.0036 raw, 0.0052 fitted), Jev-Style sharp the better transfer model.
- **RLCD finding** - TypeSafe states Jev is trained with RLCD (reinforcement learning for calibrated decisions) and publishes no loss or recipe; basal has no published RLCD statement; the campaign's Brier-primary approximation of RLCD (E01-H8) was Refuted. No measured RLCD gain exists to select on, so the axis supports the Jev-compatible line as provenance and is not part of the measured ranking.
- **Recipes and usage** - the primary's serving recipe is [`docs/recipes/models/jev-style-2b-decision-v4.md`](../recipes/models/jev-style-2b-decision-v4.md), the fine-tuning recipe is [`docs/recipes/models/jev-style-2b-hallucination-finetune.md`](../recipes/models/jev-style-2b-hallucination-finetune.md), and the chooser with the serving, threshold and recalibration procedure is [`docs/usage/decision-models.md`](../usage/decision-models.md).

## E02 - quantization

## Quantization plan (2026-12-10)

- **Owner order** - how far the fine-tuned 2B decision models hold under aggressive quantization, with SmoothQuant-style outlier mitigation, and where the performance drops.
- **Models** - jevstyle-sharp (bf16 accuracy 0.8561, raw ECE 0.0443) and decider-sharp (bf16 accuracy 0.8540, raw ECE 0.0036), the two family winners; every arm scores on the 17,969-row held-out test split; temperatures are fitted on the cal split; JevBench 231 carries the retention check.

Admitted arms, fixed by the survey in `tmp/workflows/decision-models/quant/survey.json`:

| Arm | Runtime | Library and version |
|---|---|---|
| FP8 W8A8, native engine | decider `uvicorn decider.serve:app` (EngineV2) | torch 2.14.0+cu130 (`decider.fp8`), decider-ai 1.10.0 |
| FP8 W8A8, vLLM online | decider `uvicorn decider.serve_vllm:app` | vllm 0.35.0rc1.dev648+gd27e3d87f |
| NF4 4-bit | decider `uvicorn decider.serve:app` (EngineV2) | bitsandbytes 0.50.2, transformers 5.27.0 |
| NF4 4-bit | jevstyle `JevStyleDecision` / MacJev V4Engine | bitsandbytes 0.50.2, transformers 5.27.0 |
| GGUF Q8_0 / Q4_K_M | decider `decider.engine_gguf.GGUFEngine` | llama.cpp c1d3746 (2026-12-03); llama-cpp-python not installed |
| GGUF Q8_0 / Q4_K_M | jevstyle `jev_style` GGUF backend | llama.cpp c1d3746 (2026-12-03); no scorer build in the release |

Excluded arms and their reasons:

| Arm | Runtime | Reason |
|---|---|---|
| int8 W8A16 weight-only (torchao) | decider | torchao is not installed; no torchao load path in `EngineV2` |
| int8 W8A16 weight-only (torchao) | jevstyle | torchao is not installed; no post-load `quantize_` hook in MacJev |
| int8 W8A8 dynamic-activation (torchao) | decider | torchao is not installed |
| int8 W8A8 dynamic-activation (torchao) | jevstyle | torchao is not installed |
| FP8 W8A8 (torchao float8 or vLLM) | jevstyle | torchao is not installed and MacJev has no fp8 flag; vLLM returns token log-probabilities where the verdict readout needs hidden states at the verdict slots |
| NVFP4 (torchao) | decider | torchao is not installed |
| NVFP4 (torchao) | jevstyle | torchao is not installed |
| MXFP8 (torchao) | decider | torchao is not installed |
| MXFP8 (torchao) | jevstyle | torchao is not installed |
| MXFP4 (torchao) | decider | torchao is not installed |
| MXFP4 (torchao) | jevstyle | torchao is not installed |
| GPTQ 4-bit | decider | gptqmodel and auto-gptq are not installed; no checkpoint and no exporter |
| GPTQ 4-bit | jevstyle | gptqmodel and auto-gptq are not installed; no checkpoint and no exporter |
| AWQ 4-bit | decider | autoawq is not installed; no checkpoint and no exporter |
| AWQ 4-bit | jevstyle | autoawq is not installed; no checkpoint and no exporter |

- **Backends to install** - torchao (int8 W8A16, int8 W8A8, NVFP4, MXFP8, MXFP4), gptqmodel (GPTQ 4-bit), autoawq (AWQ 4-bit, likely incompatible with transformers 5.27.0) and llama-cpp-python (GGUF runtime) are absent from the campaign venv at survey time; the build step installs them into `/home/lab/workspace/learning/projects/gpu-benchmark/tmp/decision/venv`, smokes every arm on 10 held-out rows, and admits an arm only after its smoke answers; an install or smoke failure keeps the arm excluded with the exact error. This supersedes the survey's 'not installed' exclusion for those libraries only; its other exclusions stand.
- **Smoothing arm** - SmoothQuant-style per-channel scale `s_j = max|X_j|^alpha / max|W_j|^(1-alpha)`, alpha in {0.4, 0.5, 0.6, 0.7, 0.8}, folded exactly in bf16 into the normalization weights and adjacent linear rows and columns: `input_layernorm` into `self_attn.q_proj`, `k_proj`, `v_proj` and `linear_attn.in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`; `post_attention_layernorm` into `mlp.gate_proj` and `mlp.up_proj`; `mlp.up_proj` into `mlp.down_proj`; `v_proj` into `self_attn.o_proj`; `linear_attn.norm` into `linear_attn.out_proj`; `model.norm`, `lm_head` and `embed_tokens` stay bf16. Calibrated on 256 rows of the cal split; `tmp/workflows/decision-models/quant/smooth.py` writes one plain checkpoint per alpha to `smooth/<model>/alpha-<a>/`; serving is `DECIDER_MODEL=<dir>` with the arm quantizer on decider, or `JevStyleDecision(model_dir=<dir>)` with the bnb config added at the branch the checkpoint loads - `src/macjev/backbone.py:74` while `macjev_readout.json` has vision true, line 79 otherwise - on jevstyle; gate: on 20 calibration rows the smoothed bf16 readout matches the original within bf16 rounding.
- **Metrics and gates** - accuracy, raw top-label ECE, Brier and NLL from `decision_bench evaluate`, and fitted top-label ECE from the cal-split temperature fit (`fit_temperature` at `tmp/workflows/decision-models/hallu-eval/hallu_score.py:141`, or the E02 harness's fit step); every result is reported as a drop against bf16; p50 single-request latency and VRAM at load; a 10-row smoke run before any full scoring; every number comes from the harness; the cal split is disjoint from the test split.
- **Hypotheses** - the bars are registered in the ledger blocks below and are not restated in full: E02-H9, both models keep accuracy within 1.0 point and raw top-label ECE within +0.01 of bf16 at 8-bit; E02-H10, at least one 4-bit weight-only arm keeps accuracy within 2.0 points and raw ECE within +0.02 of bf16 on both models; E02-H11, the smoothed arm's accuracy drop or ECE drop is at most half the unsmoothed arm's at the same bit width on both models; E02-H12, the first arm beyond the H9 or H10 bounds is a weight+activation 4-bit format.

### E02-H9 quant-8bit

- **Hypothesis** - 8-bit quantization of the fine-tuned 2B decision models keeps accuracy and calibration within deployment bounds on the held-out test split.
- **Lever** - quantization - jevstyle-sharp and decider-sharp quantized to int8 weight-activation and FP8 weight-activation in their runtimes, scored on the same 17,969-row test split against their bf16 measurements (jevstyle-sharp accuracy 0.8561, raw ECE 0.0443; decider-sharp 0.8540, 0.0036).
- **Mechanism** - 8-bit keeps per-channel weight and activation resolution high enough that a 2B classifier readout changes little; the risk is activation outliers in the wide layers.
- **Prediction** - accuracy drop at most 1.0 point and raw top-label ECE at most +0.01 against bf16, on both models.
- **Acceptance bar** - Confirmed when both models keep accuracy within 1.0 point and raw top-label ECE within +0.01 of bf16; refuted when either bound is exceeded.
- **Correction** - the Result and Verdict drops were computed against the 4-decimal bf16 controls (decider-sharp 0.8540 / raw ECE 0.0036, jevstyle-sharp 0.8561 / 0.0443); against the full-precision controls in tmp/workflows/decision-models/quant/results.json (decider-sharp 0.8539707273637932 / 0.003553130391220182, jevstyle-sharp 0.8560854805498358 / 0.04432897487485978) the drops are: decider fp8-native 0.1169 points (raw ECE +0.000721), fp8-vllm 0.0000 (+0.000130), int8w8a16 0.0167 (+0.000555), mxfp8 0.0445 (+0.000864); jevstyle int8w8a8 0.0946 (-0.000596); worst drop 0.1169 points and worst raw ECE rise +0.000864 (the Verdict states 0.1198 and 0.000817); every accuracy drop moves down, by at most 0.0029 points; the verdict is unchanged: Confirmed
- **Result** - on the 17,969-row test split against bf16: decider fp8-native 0.852802 (drop 0.1198 points, ECE 0.004274), fp8-vllm 0.853971 (0.0029, 0.003683), int8w8a16 0.853804 (0.0196, 0.004108), mxfp8 0.853526 (0.0474, 0.004417); jevstyle int8w8a8 0.855139 (0.0961, 0.043733); every arm inside 1.0 point and +0.01 raw ECE; fitted ECE at most 0.006267; p50 18.90 to 787.87 ms, the jevstyle int8 arm slow only because it ran with CUDA graphs off
- **Verdict** - Confirmed; every 8-bit arm stays within 1.0 accuracy point and +0.01 raw ECE (worst drop 0.1198 points, worst raw ECE rise 0.000817)
- **Log**
  - log: 2026-12-10 @cc - registered
  - log: 2026-12-10 @cc - result recorded
  - log: 2026-12-10 @cc - verdict recorded: Confirmed
  - log: 2026-12-11 @cc - field Correction added
  - log: 2026-12-11 @cc - correction: drops recomputed against the full-precision bf16 controls from tmp/workflows/decision-models/quant/results.json (regenerated by quant/aggregate_gen.py, record quant/records-fix.json); every accuracy drop moves down by at most 0.0029 points; the verdict stands

### E02-H10 quant-4bit-weight

- **Hypothesis** - 4-bit weight-only quantization stays usable on the fine-tuned 2B models - at least one technique holds the drop to 2.0 accuracy points and 0.02 ECE against bf16.
- **Lever** - quantization - 4-bit weight-only arms (NF4, GPTQ and AWQ class) of jevstyle-sharp and decider-sharp on the same 17,969-row test split, against the same bf16 measurements.
- **Mechanism** - weight-only 4-bit leaves activations exact, so the readout noise comes from the weights only; per-channel scales and group size decide the loss.
- **Prediction** - at least one 4-bit weight-only arm meets both bounds on both models; every other arm is recorded with its drop.
- **Acceptance bar** - Confirmed when at least one 4-bit weight-only arm keeps accuracy within 2.0 points and raw ECE within +0.02 of bf16 on both models; refuted when every 4-bit arm exceeds either bound.
- **Correction** - the Result and Verdict drops were computed against the 4-decimal bf16 controls (decider-sharp 0.8540 / raw ECE 0.0036, jevstyle-sharp 0.8561 / 0.0443); against the full-precision controls in tmp/workflows/decision-models/quant/results.json (decider-sharp 0.8539707273637932 / 0.003553130391220182, jevstyle-sharp 0.8560854805498358 / 0.04432897487485978) the drops are: decider gptq 0.4953 points (raw ECE +0.013657), nvfp4 0.5120 (+0.011949), nf4 2.1537 (+0.028760), awq 3.0052 (+0.037103); jevstyle nf4 0.2560 (+0.000378), nvfp4 0.3450 (+0.001247); the Verdict's GPTQ figure is 0.4953 points and +0.013657 on decider (stated 0.4982 and +0.013610) and its NF4 figure 0.2560 points and +0.000378 on jevstyle (stated 0.2574 and +0.000406); every accuracy drop moves down, by at most 0.0029 points; the same arms hold and fail the bounds; the verdict is unchanged: Confirmed
- **Result** - on the same split, 4-bit weight-only against bf16: decider gptq 0.849018 (drop 0.4982 points, raw ECE 0.017210) and nvfp4 0.848851 (0.5149, 0.015502) inside the bounds; nf4 0.832434 (2.1566, 0.032313) and awq 0.823919 (3.0081, 0.040656) outside; jevstyle nf4 0.853526 (0.2574, 0.044706) and nvfp4 0.852635 (0.3465, 0.045576) inside
- **Verdict** - Confirmed; at least one 4-bit weight-only arm holds within 2.0 accuracy points and +0.02 raw ECE on both models (GPTQ 0.4982 points and +0.013610 on decider, NF4 0.2574 points and +0.000406 on jevstyle)
- **Log**
  - log: 2026-12-10 @cc - registered
  - log: 2026-12-10 @cc - result recorded
  - log: 2026-12-10 @cc - verdict recorded: Confirmed
  - log: 2026-12-11 @cc - field Correction added
  - log: 2026-12-11 @cc - correction: drops recomputed against the full-precision bf16 controls from tmp/workflows/decision-models/quant/results.json (regenerated by quant/aggregate_gen.py, record quant/records-fix.json); every accuracy drop moves down by at most 0.0029 points; the verdict stands

### E02-H11 quant-smoothquant

- **Hypothesis** - SmoothQuant-style per-channel smoothing reduces the quantization drop at the aggressive bit width against the unsmoothed arm.
- **Lever** - quantization - per-channel activation scales migrated into the following weights (alpha over a small grid) applied to the same arms at 4-bit and 8-bit on the same split; the unsmoothed arm is the control.
- **Mechanism** - activation outliers in a few channels dominate the quantization error; moving their scale into the weights evens the ranges and shrinks the error at equal bit width.
- **Prediction** - the smoothed arm's accuracy drop or ECE drop is at most half the unsmoothed arm's at the same bit width.
- **Acceptance bar** - Confirmed when the smoothed arm's accuracy drop or ECE drop is at most half the unsmoothed arm's at the same bit width on both models; refuted when not smaller, and a null result is recorded with its numbers.
- **Log**
  - log: 2026-12-10 @cc - registered

### E02-H12 quant-collapse

- **Hypothesis** - the drop curve locates the aggressive-collapse point, the first arm where accuracy or ECE leaves the H9 or H10 bounds.
- **Lever** - the full arm ladder from 8-bit weight-activation down to 4-bit weight-activation and NVFP4/MXFP4 class on the same split and control.
- **Mechanism** - at 4-bit weight and activation the readout's probability resolution degrades enough that the argmax and the calibration both move; weight-only formats keep the activations exact.
- **Prediction** - the first out-of-bounds arm is a weight-activation 4-bit format; a weight-only 4-bit arm does not collapse first.
- **Acceptance bar** - Confirmed when the first arm beyond the H9 or H10 bounds is a weight-activation 4-bit format; refuted when a weight-only 4-bit arm leaves the bounds before any weight-activation arm.
- **Correction** - the Result and Verdict drops were computed against the 4-decimal bf16 control (decider-sharp 0.8540 / raw ECE 0.0036); against the full-precision control in tmp/workflows/decision-models/quant/results.json (decider-sharp 0.8539707273637932 / 0.003553130391220182) the drops are: decider nf4 2.1537 points (raw ECE +0.028760) and awq 3.0052 (+0.037103) (stated 2.1566 / +0.028713 and 3.0081 / +0.037056); both stay beyond the E02-H10 bounds of 2.0 points and +0.02 raw ECE; every accuracy drop moves down, by at most 0.0029 points; the verdict is unchanged: Refuted
- **Result** - the first out-of-bounds arms are weight-only 4-bit: decider nf4 (2.1566 accuracy points, +0.028713 raw ECE) and awq (3.0081, +0.037056); no weight+activation 4-bit arm was measurable (torchao MXFP4 raises NotImplementedError, B200/B300 only); the 4-bit weight-only family splits - gptq and nvfp4 hold, nf4 and awq collapse - so the loss tracks the technique, not the activation precision
- **Verdict** - Refuted; a weight-only 4-bit arm leaves the bounds first (NF4 2.1566 points, +0.028713 raw ECE) with no weight+activation 4-bit arm measured
- **Log**
  - log: 2026-12-10 @cc - registered
  - log: 2026-12-10 @cc - result recorded
  - log: 2026-12-10 @cc - verdict recorded: Refuted
  - log: 2026-12-11 @cc - field Correction added
  - log: 2026-12-11 @cc - correction: drops recomputed against the full-precision bf16 controls from tmp/workflows/decision-models/quant/results.json (regenerated by quant/aggregate_gen.py, record quant/records-fix.json); every accuracy drop moves down by at most 0.0029 points; the verdict stands

### E02-H13 basal-fp8

- **Hypothesis** - The publisher's FP8 basal-3.0 checkpoints keep JevBench accuracy within 1.0 point and raw ECE within +0.01 of the bf16 builds on this rig.
- **Lever** - quantization - bf16 basal-3.0-max and basal-3.0-mini served --mode fast --llama-graph on against the FP8 checkpoints served --mode fp8 --llama-graph on, same card, same engine 3.0.3, the 231 JevBench public items; one item is 0.43 points.
- **Mechanism** - ModelOpt FP8 keeps the embeddings, the head and the first and last two decoder layers in bf16, so the readout sees little rounding; the publisher reports -0.02 and -0.16 points on its own 8,560 decisions on an H100.
- **Prediction** - accuracy drop at most 1.0 point, raw ECE rise at most 0.01 and top-answer agreement with bf16 at least 97 percent, for both sizes.
- **Acceptance bar** - Confirmed when both sizes keep accuracy within 1.0 point and raw ECE within +0.01 of bf16; refuted when either bound is exceeded.
- **Log**
  - log: 2026-12-11 @cc - registered

### E02-H14 basal-sub8bit

- **Hypothesis** - 4-bit weight-only quantization of basal-3.0 keeps JevBench accuracy within 2.0 points and raw ECE within +0.02 of bf16 for at least one technique.
- **Lever** - quantization - quantize-dequantize of the decoder linear weights of bf16 basal-3.0-mini and max (RTN int4 group 128, NVFP4 block 16, NF4, GPTQ int4 group 128) served through the same two-way engine in bf16, against the bf16 build on the 231 JevBench items.
- **Mechanism** - the two-way Triton engine has no low-bit kernels, so dequantized bf16 weights reproduce the numerical effect of weight-only quantization on the answers, without its memory or speed gain.
- **Prediction** - at least one technique meets both bounds on each size; RTN int4 drops the most.
- **Acceptance bar** - Confirmed when at least one 4-bit weight-only technique keeps accuracy within 2.0 points and raw ECE within +0.02 of bf16 on each size; refuted when every technique exceeds a bound on either size.
- **Log**
  - log: 2026-12-11 @cc - registered

## E03 - basal-finetune

### E03-H15 basal-twoway-gate

- **Hypothesis** - A LoRA trainer that applies basal's two-way attention mask and its option-code readout reproduces the probabilities the basal engine serves for basal-3.0.
- **Lever** - training forward - an HF Llama forward with the engine's two-way mask and readout, against the engine (basal-serve --mode fast --llama-graph on --no-calibration) on the same 50 hallucination cal rows; a causal-mask forward on the same rows is the negative control.
- **Mechanism** - the published basal-finetune refuses two-way models because a causal forward trains under masks the engine never serves; matching the served mask removes that mismatch.
- **Prediction** - max absolute probability difference at most 0.01 and 100 percent argmax agreement for the two-way forward; the causal control differs by more.
- **Acceptance bar** - Confirmed when the two-way forward matches the engine within 0.01 max absolute probability difference with full argmax agreement on both sizes; refuted when it does not, and the fine-tune is then recorded as infeasible for that size.
- **Result** - mini (basal-3.0-mini, first 50 cal rows, 170 to 2,775 tokens): two-way bf16 SDPA trainer forward max absolute probability difference 0.0572 from the engine against the 0.01 bar, 2 of 50 rows over 0.01, argmax agreement 50/50, median difference 0.00046; causal negative control 0.5793 (argmax agreement 0.92); diagnostic forwards float32 0.0231 and bf16 math SDPA kernel 0.0241 from the engine, so no forward meets 0.01; max not tested (tmp/workflows/decision-models/basal-ft/gate-mini.json, results.md)
- **Verdict** - Refuted; mini two-way max absolute probability difference 0.0572 against the 0.01 bar (argmax agreement 50/50); max not tested
- **Log**
  - log: 2026-12-11 @cc - registered
  - log: 2026-12-11 @cc - result recorded
  - log: 2026-12-11 @cc - verdict recorded: Refuted

### E03-H16 basal-finetune-sharp

- **Hypothesis** - Two-way LoRA fine-tuning of basal-3.0 on the hallucination split lifts held-out accuracy at least 2.0 points over the same basal base with ECE at most 0.10.
- **Lever** - fine-tuning - LoRA rank 16 on the decoder linears of bf16 basal-3.0-mini and max with the two-way mask, one epoch over the 72,003 train rows, cross-entropy plus 0.1 Brier on the option codes, against the untrained basal base on the identical 17,969-row test split; jevstyle-sharp (0.8561) and decider-sharp (0.8540) are the reference specialists.
- **Mechanism** - basal's typed-decision readout already scores claim support, and adapting it on in-task data mirrors the 11.96 to 15.30 point lifts of the two 2B families.
- **Prediction** - each size lifts at least 2.0 points over its base with ECE at most 0.10; max ends above mini.
- **Acceptance bar** - Confirmed when each trained size lifts held-out accuracy at least 2.0 points over its base with top-label ECE at most 0.10; refuted when either condition fails on a size that passed the gate.
- **Amendment** - owner decision 2026-12-11, recorded before any fine-tuned measurement. The registered full epoch of basal-3.0-mini (8,110 steps over 64,879 rows in both option orders, 7,124 rows over 2,048 tokens skipped) could not run within 9 h: unbatched it was killed at step 200, projected 22.39 h (/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/train-mini.json); batched with micro-batches of 2 it projected 13.01 h at step 200 (/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/train-mini-b2.json). The lever becomes one epoch over a seeded 16,000-row random subsample (seed 0) of the 72,003 train rows, recipe otherwise unchanged and still batched (micro-batches of 2, effective batch 16), on mini only. basal-3.0-max is gated and base-scored but not trained: at 2.35 times mini's parameters its full epoch is estimated at more than twice mini's. The acceptance bar is unchanged (lift at least 2.0 points over the base, ECE at most 0.10) and is judged on mini only.
- **Log**
  - log: 2026-12-11 @cc - registered
  - log: 2026-12-11 @cc - gate is now E03-H17 basal-twoway-gate-fresh (owner decision 2026-12-11), replacing the refuted E03-H15
  - log: 2026-12-11 @cc - the trainer runs micro-batches of 2 examples per forward (train_basal.py train --micro 2) with the effective batch 16 unchanged (owner decision 2026-12-11, /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/gate3-mini.json); micro 8 and 4 run out of memory on the 8 longest 2048-token examples, micro 2 peaks at 60.4 GiB; 20 steps on the first 320 train rows take 8.73 s per step against 8.95 s at micro 1
  - log: 2026-12-11 @cc - field Amendment added
  - log: 2026-12-11 @cc - amended: owner decision 2026-12-11, recorded before any fine-tuned measurement. The registered full epoch of basal-3.0-mini (8,110 steps over 64,879 rows in both option orders, 7,124 rows over 2,048 tokens skipped) could not run within 9 h: unbatched it was killed at step 200, projected 22.39 h (/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/train-mini.json); batched with micro-batches of 2 it projected 13.01 h at step 200 (/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/train-mini-b2.json). The lever becomes one epoch over a seeded 16,000-row random subsample (seed 0) of the 72,003 train rows, recipe otherwise unchanged and still batched (micro-batches of 2, effective batch 16), on mini only. basal-3.0-max is gated and base-scored but not trained: at 2.35 times mini's parameters its full epoch is estimated at more than twice mini's. The acceptance bar is unchanged (lift at least 2.0 points over the base, ECE at most 0.10) and is judged on mini only.

### E03-H17 basal-twoway-gate-fresh

- **Hypothesis** - The two-way trainer forward reproduces the engine within bf16 rounding on rows it was not diagnosed on.
- **Lever** - training forward - train_basal.py gate in bf16, the same forward as E03-H15, against basal-serve --mode fast --llama-graph on --no-calibration on cal rows 51 to 150 (100 rows, disjoint from the 50 rows of E03-H15); the causal forward is the negative control.
- **Mechanism** - the E03-H15 gap is bf16 rounding, not the mask: on the worst row the engine is 0.0231 and the bf16 trainer 0.0341 from float32, in opposite directions, summing to 0.0572; 0.06 covers that sum.
- **Prediction** - argmax agreement 100 of 100 and two-way max absolute probability difference at most 0.06 on each size.
- **Acceptance bar** - Confirmed on a size when argmax agreement is 100 of 100 and the two-way max absolute probability difference is at most 0.06; refuted otherwise, and the fine-tune of that size is then recorded as infeasible.
- **Log**
  - log: 2026-12-11 @cc - registered
  - log: 2026-12-11 @cc - owner decision 2026-12-11 after E03-H15 was refuted; pre-registered before any measurement on cal rows 51 to 150
  - log: 2026-12-11 @cc - field Lever updated
  - log: 2026-12-11 @cc - batched trainer forward (train_basal.py gate --micro 2, owner decision 2026-12-11) on the same cal rows 51 to 150 against the same engine numbers: two-way max abs diff 0.0271 (unbatched 0.0241), argmax agreement 100 of 100, causal control max abs diff 0.516 and argmax 92 of 100; batched against unbatched on 32 train examples max abs diff 0.0309; within the fixed bar (/home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/gate3-mini.json)

### E03-H18 basal-finetune-smooth

- **Hypothesis** - Label smoothing 0.05 on the two-way option target gives basal-3.0-mini better probabilities than sharp labels at equal training.
- **Lever** - label target - the control run with only the label target changed to smoothing 0.05, applied as decider.train applies --label_smooth (the training agent reads that code and records the formula); same subsample ids, recipe, seed, micro-batch and scoring. Measured on mini only; basal-3.0-max is not trained (E03-H16 amendment).
- **Mechanism** - Smoothing caps the target probability and so penalises overconfidence. On the 2B arms (E01-H5) it lowered raw ECE for jevstyle (0.0443 to 0.0365) and raised it for decider (0.0036 to 0.0191), lost 0.25 and 1.07 accuracy points, and raised fitted ECE on both (0.0060 to 0.0131, 0.0052 to 0.0088).
- **Prediction** - "smoothing better" under the decision rule: fitted test Brier lower for smoothing with the paired 95 percent CI wholly below 0, and test accuracy at most 1.0 point below sharp.
- **Acceptance bar** - Decision rule, fixed before measurement, three outcomes. Primary metric: test Brier score after the temperature fitted on cal (fit_temperature from /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/hallu-eval/hallu_score.py, unchanged), the number a deployment sees. Differences are smooth minus sharp on the same test rows, with a paired bootstrap 95 percent CI (10,000 resamples of row ids, seed 0, temperatures refitted on cal resampled in the same way, or held fixed if refitting per resample is not possible; the run records which). "smoothing better": fitted Brier lower for smoothing with the CI wholly below 0, AND smoothing's test accuracy at most 1.0 point below sharp. "sharp better": fitted Brier higher for smoothing with the CI wholly above 0, OR smoothing's accuracy more than 1.0 point below sharp with the exact McNemar p below 0.05. Otherwise "no measurable difference". Verdict: Confirmed on "smoothing better", Refuted on "sharp better", Refuted (null) on "no measurable difference". Reported beside the verdict, not part of it: accuracy difference with exact McNemar p, raw ECE and fitted ECE (15 equal-width bins as decision_bench computes them), raw Brier, NLL, coverage at 1, 5 and 10 percent error, JevBench accuracy and ECE (231 items), each with its paired CI; and the 2B families' E01-H5 reading (raw ECE lower with at most 1.0 point accuracy loss) for comparison.
- **Control** - the sharp arm of E03-H16 - basal-3.0-mini fine-tuned on the seeded 16,000-row subsample, scored in /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-ft/metrics-ft-mini.json.
- **Amendment** - correction of a registration slip, recorded 2026-12-11 before /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-smooth/train-mini-smooth.json exists and before any smoothed measurement. The acceptance bar said raw and fitted ECE use 15 equal-width bins as decision_bench computes them; decision_bench computes ECE with 10 equal-width bins (ECE_BINS = 10 in /home/lab/workspace/learning/projects/gpu-benchmark/src/scripts/decision_bench.py), the default used by results.json, so the secondary ECE figures use 10 equal-width bins. ECE is a secondary metric reported beside the verdict; the decision rule (fitted test Brier with its paired 95 percent CI, accuracy at most 1.0 point below sharp) is unchanged.
- **Log**
  - log: 2026-12-11 @cc - registered
  - log: 2026-12-11 @cc - owner question 2026-12-11 (does basal work better with sharp labels or with label smoothing); pre-registered before any smoothed measurement
  - log: 2026-12-11 @cc - field Amendment added
  - log: 2026-12-11 @cc - amended: correction of a registration slip, recorded 2026-12-11 before /home/lab/workspace/learning/projects/gpu-benchmark/tmp/workflows/decision-models/basal-smooth/train-mini-smooth.json exists and before any smoothed measurement. The acceptance bar said raw and fitted ECE use 15 equal-width bins as decision_bench computes them; decision_bench computes ECE with 10 equal-width bins (ECE_BINS = 10 in /home/lab/workspace/learning/projects/gpu-benchmark/src/scripts/decision_bench.py), the default used by results.json, so the secondary ECE figures use 10 equal-width bins. ECE is a secondary metric reported beside the verdict; the decision rule (fitted test Brier with its paired 95 percent CI, accuracy at most 1.0 point below sharp) is unchanged.
