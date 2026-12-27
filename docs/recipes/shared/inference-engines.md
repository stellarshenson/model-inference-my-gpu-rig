---
name: inference-engines
description: "Use when choosing, launching, checking or tuning an inference engine on this WSL2 rig (vLLM, SGLang, TensorRT-LLM, llama.cpp, ik_llama.cpp, ExLlamaV3, KTransformers, Basalt, Maya, Strata, NInfer, NInferno, Flare, Eke Hive, siphon-engine, tqLLM, RAD, Barbatos, extensa, qwengine, imp, Perence, Rhyolite, Zako, Phylotic, Lumenfold, Gravel and others): verdict TEST, WATCH or SKIP, launches, wrong defaults, proof of correct operation, tuning levers, failures and the refresh of the register."
---

# Inference engines (shared)

Which inference engines to test on this workstation, how to start each one, and how to prove that it works correctly. The [benchmarking plan](../../../.claude/skills/research-model/references/benchmarking-plan.md) uses it for every model. Last refresh: 2026-12-24; steps 2 and 3 of the refresh were repeated on 2026-12-25 and on 2026-12-26.

## Use when

- **A campaign starts** - refresh the register, then read the engine table
- **An engine is started for a measurement** - copy the launch, then run the checks under Verify
- **A result is slow or wrong** - read its wrong defaults and failures

## Steps

### Engine table

- **TEST** - screen it for every model that it supports and that fits. **WATCH** - do not test it until the event in the last column happens. **SKIP** - do not test it
- **Mistral 5 Nano** - Basalt, Flare, vLLM, NInfer-all and Eke Hive are measured. The Star Colonel decided on 2026-12-25 that this model needs no measurement of the other TEST engines; its [recipe](../models/mistral-5-nano.md) names them as not measured
- **Which programs have a row** - only an engine or a serving program that can run at least one of the four models under **Models** (Star Colonel, 2026-12-25)
- **Engine** - generates text with its own kernels, or is a changed copy of another engine
- **Serving program** - has its own request server and uses the kernels of another engine or of PyTorch: it loads the model through them, or it divides requests between several running engines. It gets a SKIP row with that reason
- **No row** - a recipe, benchmark, launcher, installer, quantiser, plugin or kernel library that is no engine by this rule. A launcher starts one server of another engine or forwards requests to it. A repository with changed kernels or patches for an engine is a changed copy and gets a row; a repository that only starts or configures an engine gets none
- **Dates** - release dates are in 2026; every row was checked on 2026-12-24, 2026-12-25 or 2026-12-26
- **WSL2 column** - "ran" means on this workstation; "?" means that no statement was found
- **Models** - Nano = Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), Qwen 4 = Qwen 4 35B-A3B, DeepSeek = DeepSeek V4.1 Flash, GLM = GLM-5.3-Flash. For another model run the support check of each TEST engine

| Engine | Verdict | Version, date | Formats | sm_120 | WSL2 | Models, or the event that changes a WATCH |
|---|---|---|---|---|---|---|
| vLLM | TEST | 0.35.0 12-08; 0.36.0 12-25 (Glimmer: nightly / image muse-glimmer-15, PR 75696) | BF16, FP8, MXFP8, MXFP4, NVFP4, AWQ, GPTQ | yes | ran | Nano (nightly), Qwen 4, DeepSeek, GLM, Muse Glimmer 1.5 (nightly or image vllm/vllm-openai:muse-glimmer-15; 0.36.0 release fails to load NVFP4, issue 77942) |
| SGLang | TEST | 1.0.1 12-22 (Glimmer: branch muse-glimmer-1.5, PR 59492) | as vLLM, GGUF | yes | 0.5.14 ran | Qwen 4, DeepSeek, GLM; Nano after PR 60501; Muse Glimmer 1.5 on branch muse-glimmer-1.5 (PR 59492), image lmsysorg/sglang:dev-muse-glimmer-15, not in 1.0.1 |
| TensorRT-LLM | TEST | 1.3.0 11-20; 1.4.0rc8 12-21 | BF16, FP8, NVFP4 | yes | 1.3.0rc9 stopped at import | Qwen 4, DeepSeek, GLM |
| llama.cpp | TEST | b13721 12-26 | GGUF | yes | ran | all four; Muse Glimmer 1.5 (PR 35153 merged 12-18; hybrid SWA KV flags PR 35154 open) |
| ik_llama.cpp | TEST | `main` 12-26 | GGUF | yes | ran | all four; Muse Glimmer 1.5 (text only; PR 2293 merged 8-12, loading fix PR 2314, DFlash 2 later PR 2345) |
| ExLlamaV3 + TabbyAPI | TEST | exllamav3 1.7.6 12-25; TabbyAPI commit e3fead4 12-25 | EXL3, BF16 | yes | 1.6.2 ran | all four; Muse Glimmer 1.5 (arch muse_glimmer; 1.7.6 fixes DFlash2 drafting and vision overflow) |
| KTransformers | TEST, only for experts in host memory | 0.7.3 12-22 | FP8, BF16, MXFP4, GGUF | yes | ? | Qwen 4, GLM |
| Basalt | TEST | 0.11.0 12-23 | `.basalt` | yes | ran | all four; Muse Glimmer 1.5 (0.10.0 or later; pack jesdga/Muse-Glimmer-1.5-Basalt) |
| Barbatos | TEST, at most 524,288 context on Qwen 4 | commit `5d8c5be` 12-24 | `.basalt` | yes | ? | Qwen 4; DeepSeek 1214 without a published speed; Muse Glimmer 1.5 NVFP4 up to 1,048,576 context (pack tools/pack_glimmer_basalt.py; no published speed) |
| Project Maya | TEST | 1.2.42 12-25 | Maya packs, FITQ, GGUF | yes | ran | all four |
| Strata | TEST | 0.2.44 12-25 | `.strata`, GGUF | yes | ran | Nano, Qwen 4, DeepSeek 1214, Muse Glimmer 1.5 (GGUF; DFlash-2 and vision sidecars; no published speed) |
| NInfer | TEST | commit 12-16 | `.ninfer` | yes | ? | Qwen 4 |
| NInfer-all | TEST | 2026-12-26.16 | `.ninfer` | yes | ran | Nano, Qwen 4, DeepSeek, Muse Glimmer 1.5 (2026-12-19.6 or later) |
| NInferno | TEST | 0.1.0-beta.3 12-08; `main` be4cf0f 12-25 | GGUF, NVFP4, MXFP4, FP8, AWQ, GPTQ | yes | yes | Qwen 4; Nano only in unreleased code; Muse Glimmer 1.5 (main; text only; no published speed for 1.5) |
| Flare (Hyperflare) | TEST | 0.7.11 12-24; commit 682c094 12-26; recipe pins fa06ae2, e9ca40c | Flare package | yes | ran, with a helper library | Nano, Qwen 4, DeepSeek, Muse Glimmer 1.5 (official NVFP4 recipe; EXL3 4.0 bpw via aktor-lab recipe) |
| Seppia | TEST | 0.8.5 12-25 | MXFP4, NVFP4, GGUF | yes | ? | Nano, Qwen 4, Muse Glimmer 1.5 (NVFP4/FP8/GGUF; Tree-DFlash2 drafter) |
| Eke Hive | TEST | `main` 7e8536b 12-26 | MXFP4, NVFP4, FP8, BF16 | yes | ran | all four; Muse Glimmer 1.5 (NVFP4) |
| siphon-engine | TEST | 0.3.0 12-18; `main` c7fa3cd 12-26 | BF16, FP8, MXFP8, MXFP4, NVFP4, INT8 | yes | ? | Nano (0.3.0 only), Qwen 4; Muse Glimmer 1.5 (main only; DFlash-2, vision) |
| tqLLM | TEST | 3.8.0 12-25 | GGUF, TQ, FITQ, EXL3, HF folder | yes | yes | Nano, Qwen 4, Muse Glimmer 1.5; DeepSeek experimental |
| RAD | TEST | 0.99.0 12-26 | GGUF, EXL3, safetensors, TFQ, MLX, NVFP4 | yes | ? | Qwen 4, DeepSeek 1214, Muse Glimmer 1.5; Nano without a published speed |
| lunatic-local | TEST | 0.7.1 12-25 | HF folder, GGUF | yes | ? | Nano, Qwen 4, Muse Glimmer 1.5 |
| FreeToken | TEST | nightly 12-18 | FP8, NVFP4, GGUF | yes | ran | Qwen 4, DeepSeek, GLM; Muse Glimmer (1.0 listed, 1.5 not named) |
| kaiLLM | TEST | `main` 9637913 12-23 | kaiPTQ, GGUF | yes | ? | Nano, Qwen 4, Muse Glimmer 1.5 |
| Ignis | TEST | 0.12.1 12-19; develop 83d0e36 12-24 | `.ignis` | yes | ? | Qwen 4 |
| FLYX | TEST | 0.4.2 12-22 | GGUF | yes | yes | Qwen 4, Muse Glimmer 1.5 |
| extensa | TEST | 0.9.0 12-25 | NVFP4 | yes | ? | Qwen 4 |
| qwengine | TEST | 2.3 12-22 | NVFP4 | yes | ? | Qwen 4 |
| imp | TEST | 0.84.0 12-25 | NVFP4, FP8, MXFP4, GGUF | yes | yes | Qwen 4, Muse Glimmer 1.5 |
| chonk.cpp | TEST | 2.4.2 12-25 | GGUF | yes | yes | all four, Muse Glimmer 1.5 (upstream llama.cpp base) |
| Perence | TEST | `main` a2c1e65 12-24 | NVFP4 | yes | ? | Nano, Qwen 4; Muse Glimmer 1.5 (RTX 5090 crate) |
| Rhyolite | TEST | `main` c9d12b3 12-14 | `.basalt`, `.rhyolite` | yes | yes | Qwen 4 |
| Zako | TEST, at most 262,144 context | 0.3.3 12-26 | `.q4iq`, `.glfp4` | yes | yes | Qwen 4; Muse Glimmer 1.5 (zako-glimmer) |
| Phylotic | TEST | `main` 8d902c0 12-26 | `.jane` | yes | ? | Nano, Qwen 4, Muse Glimmer 1.5 |
| Lumenfold | TEST | `main` 3e38b82 12-23 | `.lumenfold` | yes | yes | Qwen 4, Muse Glimmer 1.5; GLM without a published speed on one sm_120 card |
| Gravel (`acvcmaster/gravel`) | TEST, at most 262,144 context | 0.1.3 12-16 | `.gravel` | yes | ? | Qwen 4 |
| TokenSpeed | WATCH | 0.1.1 10-06 | ? | no | ? | an sm_120 build target |
| DwarfStar ds4 | WATCH | commits 12-19 | own GGUF | ? | ? | a speed on a discrete Blackwell card |
| capy-flash | WATCH | 0.20.0 12-24 | ? | yes | yes | all experts on a 96 GB card, or a PRO 4000 campaign |
| FastLLM | WATCH | 1.9.3 11-26 | EXL3, others | ? | ? | a one-card sm_120 decode speed |
| Glyd | WATCH | 0.43.0 12-23 | ? | yes | ? | a Qwen 4 or GLM speed on an sm_120 card; its changelog names both |
| phonon | WATCH | 2.1.0 12-24 | own | yes | ? | 1,048,576 context, or a second priority model |
| QEngine | WATCH | 2.7.0 12-24 | ? | ? | ? | a confirmed sm_120 one-card run |
| RustingStrata | WATCH | 1.8.8 12-21 | GGUF | ? | ? | a Blackwell benchmark |
| Xolotl | WATCH | commits 12-24 | ? | ? | ? | a Blackwell statement |
| TensorFold | WATCH | 1.4.9 12-23 | ? | yes | ? | a one-card row for a priority model |
| BreadGin | WATCH | commits 12-22 | ? | yes | ? | Nano on sm_120 |
| Aether | WATCH | 1.0.4 12-24 | as Basalt | yes | ? | a speed above Basalt on the same card |
| PolyStrata | WATCH | 0.2.20-poly.17 12-23 | as Strata | yes | ? | a speed above Strata |
| Nefon | WATCH | 0.5.17 12-24 | EXL3 | ? | ? | Nano, or a Blackwell speed |
| LoomInfer | WATCH | 0.1.0 12-17 | ? | ? | ? | an independent run |
| tinycoder-inference | WATCH | 1.0.14 12-22 | ? | yes | yes | a full read of its benchmark |
| Magnitude | WATCH | cli 0.3.51 12-23 | ? | ? | ? | an NVIDIA workstation speed |
| Colibri | WATCH | 2.4.0 12-06 | ? | ? | ? | a model larger than memory |
| Modular MAX | WATCH | 26.8 12-17 | ? | ? | ? | a Qwen 4 or Nano class, and an RTX PRO 6000 statement |
| LMDeploy | WATCH | 0.18.0 09-28 | ? | yes | ? | a row for a priority model |
| ONNX Runtime GenAI | WATCH | 0.20.0 11-14 | ONNX | ? | ? | an ONNX build of a priority model |
| ferrum-infer-rs | WATCH | 0.24.0 12-24 | GGUF, NVFP4, MXFP4 | yes | yes | a Qwen 4 speed on a discrete Blackwell card |
| Kinetic | WATCH | 0.1.1 12-15 | GGUF | ? | ? | a Blackwell benchmark |
| qwenling | WATCH | 0.4.3 12-23 | `.strata` | yes | yes | a speed on a 96 GB card |
| FLACT | WATCH | 0.1.0 12-15 | GGUF, safetensors | yes | ? | a Blackwell benchmark |
| fLLM | WATCH | 0.2.5 12-18 | GGUF, EXL3, NVFP4, others | yes | ? | Nano or Qwen 4 support |
| LocalMind | WATCH | 0.3 12-21 | safetensors, GGUF | ? | ? | a Blackwell benchmark |
| NInfer Workstation (`igorls/ninfer`) | WATCH | 2026.12.21-workstation.35 12-21 | `.ninfer` | yes | ? | a launch section here; with Qwen 4 it meets the other conditions of TEST (264.1 tok/s on one RTX PRO 6000 under Windows) |
| Mantissa | WATCH | 2.1.0 12-22 | GGUF | ? | ? | a speed on a 96 GB card |
| Ult | WATCH | 0.2.31 12-24 | GGUF | ? | ? | a Blackwell benchmark |
| vLLM-Moet | WATCH | r23 11-03; commit 12-22 | EXL3, MXFP4, FP8 | yes | ? | a documented install without Docker |
| glimmer-apex (`fjlmcm/glimmer-apex`) | WATCH | 0.6.0 12-25 | GGUF, NVFP4 | yes | ? | a Qwen 4 speed measured with glimmer-apex itself; the 713.43 tok/s on one RTX 5090 in its benchmark file come from loopy |
| loopy (`itsthecsguy/loopy`) | WATCH | 0.2.0 12-19 | GGUF, NVFP4 | yes | ? | a launch section here; with Qwen 4 it meets the other conditions of TEST (713.4 tok/s with DFlash2 on one RTX 5090) |
| Beetle | WATCH | 0.1.0 12-23 | GGUF | yes | yes | a speed on an sm_120 card |
| Paddock | WATCH | 0.1.26 12-23 | GGUF, FP8, NVFP4, MXFP4 | yes | ? | a Qwen 4 speed on a named sm_120 card |
| sm120-engine | WATCH | commits 12-08 | safetensors, `.ninfer` | yes | ? | a one-card sm_120 speed with a server on `main` |
| Magnon | WATCH | commit 0768e0d 12-24 | NVFP4 | yes | ? | a Qwen 4 speed on an sm_120 card |
| CUDAXceed | WATCH | commit b90682e 12-24 | NVFP4, FITQ, VTQ, GGUF | yes | ? | its own Blackwell kernels for Nano, Qwen 4 or DeepSeek; today they run on general CUDA kernels |
| Sylph | WATCH | commit 11a9eb3 12-07 | NVFP4, FP8 | yes | ? | a documented install without Docker |
| Tortoise | WATCH | 0.1.31 12-21 | NVFP4 | yes | yes | a speed on a discrete Blackwell card |
| YASAKANI | WATCH | 0.7.8 12-20 | `.yskn` | yes | ? | a Linux run on an sm_120 card |
| Flux Engine | WATCH | 1.3.6 12-23 | NVFP4, FP8, BF16 | yes | ? | a speed of a priority model on a discrete Blackwell card |
| Memra | WATCH | 0.141.1 11-11 | GGUF, safetensors, EXL3 | yes | ? | a published speed of Qwen 4 or GLM on one sm_120 card |
| BasaltTP | WATCH | 0.2.0 12-23 | `.basalt` | yes | ? | a one-card speed above the current Basalt on the same card, or a two-card campaign |
| Gravel engine (`reterret/gravel-engine`) | WATCH | not found | NVFP4 | yes | ? | a published decode speed with Qwen 4 |
| invram-run, Infernix | WATCH | no repository found | ? | ? | ? | a public repository |
| NemoChonk-Nano-95B-1x-RTX-Pro-6000 | WATCH | commit 6d50170 12-23 | BF16, MXFP4 | yes | ? | a documented install without Docker; it is vLLM with its own kernels for Nano |
| TurboMistral | WATCH | commit 1af4194 12-18 | `.basalt` | yes | ? | a launch section here; with Nano it meets the other conditions of TEST |
| basalt-5060ti-turbo | WATCH | 0.7.3 12-11; commit 7d280fc 12-21 | `.basalt` | yes | ? | a launch section here; with Qwen 4 it meets the other conditions of TEST |
| amperegen (`sunjeewa/amperegen`) | WATCH | 0.5.0 12-25 | NVFP4, FITQ | yes | ? | a launch section here; with Qwen 4 it meets the other conditions of TEST (577 tok/s on one RTX 5090) |
| Dragha Small Engine (`DraghaAI/small-engine`) | WATCH | 0.1.0-wave13b 12-25 | FP8, NVFP4 | yes | ? | a launch section here; with Qwen 4 it meets the other conditions of TEST (2,685.0 tok/s at 64 requests on one RTX PRO 6000, FP8). Its licence permits only non-commercial evaluation |
| Luma (`joaosump/luma`) | WATCH | 1.9.0 12-25 | EXL3, GGUF | yes | ? | a launch section here; with Qwen 4 it meets the other conditions of TEST (652.1 tok/s on one RTX 5090, at most 524,288 context); also DeepSeek |
| crow-nest (`nibor1896/crow-nest`) | WATCH | 0.15.0 10-22 | `.cnq` | yes | ? | a launch section here; with GLM it meets the other conditions of TEST (16.84 tok/s on one RTX 5090 under Windows 11, experts read from the SSD) |
| FastLocalExperts (`sirfyyn/FastLocalExperts`) | WATCH | 2.1.0 12-25 | GGUF | yes | ? | a launch section here; with Qwen 4 it meets the other conditions of TEST (360 tok/s on one RTX PRO 4500 Blackwell); a llama.cpp copy with decode kernels from Basalt; also DeepSeek |
| Strata NVFP4 (`sergqwer/strata-nvfp4`) | WATCH | 0.2.15-nvfp4.9 12-06 | NVFP4, GGUF | yes | ? | a launch section here; with Qwen 4 it meets the other conditions of TEST (564 tok/s on one RTX 5090); a copy of Strata 0.2.15 with its own Qwen 4 engine |
| qwen4-sm120-inference-opt (`kciceblue/qwen4-sm120-inference-opt`) | WATCH | commit 96db7eb 12-12 | GGUF | yes | ? | a launch section here; with Qwen 4 it meets the other conditions of TEST (502.6 to 524.3 tok/s on one RTX 5090); a patch of 32 files for one llama.cpp commit |
| DACAN (`tirex999/DACAN`) | WATCH | 0.53.3 12-25 | GGUF | yes | ? | a Qwen 4 speed on an sm_120 card |
| yas (`Licenser/yas`) | WATCH | 0.3.3 12-24 | GGUF | ? | ? | a speed on an sm_120 card; Nano, Qwen 4 and DeepSeek ran on an A40 |
| ptx-serve (`barbatos-maker/ptx-serve`) | WATCH | commit 22385e8 12-20 | NVFP4 | yes | ? | a Qwen 4 speed on one sm_120 card; today only on two RTX 5060 Ti |
| basalt-p2p (`martonsagi/basalt-p2p`) | WATCH | commit 354283a 12-24 | `.basalt` | yes | ? | a two-card campaign, or a one-card speed above Basalt on the same card |
| SSDamn (`selimsengil/ssdamn`) | WATCH | 0.1.1 12-25 | `.basalt` | yes | ? | a model larger than memory; Basalt with another decode path for experts on the SSD |
| Lucy Engine (`lucy-labs/lucy-engine`) | WATCH | 1.5.5 12-20 | MXFP4, FITQ | yes | ? | a Nano or Qwen 4 speed on an sm_120 card; today only on V100 and P100 |
| AmaFloat (`AmaLS367/AmaFloat`) | WATCH | commit 11b667f 12-25 | safetensors | ? | ? | a Qwen 4 speed on an sm_120 card; today only on an L40S |
| Tintero (`GodGMN/tintero`) | WATCH | commit 42a4c0e 12-25 | GGUF | ? | ? | a Qwen 4 speed on an sm_120 card; today on an RTX 4070 |
| Wizza Engine (`siriwiz/wizza-engine`) | WATCH | 2.5.8 12-24 | GGUF | ? | ? | a Qwen 4 speed on an sm_120 card |
| Limbo (`ITERFORM/Limbo`) | WATCH | 0.1.0 12-01; commit e6f263a 12-22 | GGUF, NVFP4 | ? | ? | a Qwen 4 speed on an sm_120 card; today on an RTX 4060 Ti |
| MegaSlot (`BenjaminHornung/MegaSlot`) | WATCH | 0.4.7 12-15; commit a572021 12-22 | EXL3, GGUF, MXFP4 | yes | yes | a Nano or Qwen 4 speed on an sm_120 card; built on Nefon |
| Zwaan (`zwaan-labs/zwaan-inference`) | WATCH | 0.1.0-beta.4 12-23 | GGUF | ? | ? | a Qwen 4 speed on an sm_120 card; its README calls Blackwell not tested |
| hg4-engine (`santhoshsathish94/hg4-engine`) | WATCH | commit 7f3e11f 12-23 | `.hg4` | no | ? | an sm_120 build; Qwen 4 and DeepSeek |
| M3TiS (`CanadaApollo6/M3TiS`) | WATCH | commit 87b4a91 12-24 | EXL3, NVFP4, MXFP4, FP8 | no | ? | an sm_120 build; Nano, Qwen 4 and GLM |
| Qml-engine (`KPST-LAB/Qml-engine`) | WATCH | 0.1.2 12-21 | GGUF, NVFP4, BF16 | no | ? | an sm_120 build; Qwen 4 and DeepSeek |
| live-vlm (`PrithviSeran/live-vlm`) | WATCH | commit 852ccd7 12-24 | BF16 | ? | ? | a Qwen 4 speed on an sm_120 card; today only on an H200 |
| Flide (`OmniJev/Flide`) | WATCH | 0.2.6 12-24 | FP8, BF16 | yes | yes | a Qwen 4 speed on an sm_120 card, and a campaign of decision requests |
| MegaInfer (`ohtensorplay/megainfer`) | WATCH | commit b627e28 12-24 | FP8, INT4 (AWQ, compressed-tensors) | yes | ? | a measured speed of the complete Qwen 4 on one card; today a projection on two RTX 5090 |
| Kindi (`ahtx/kindi`) | WATCH | 1.2.2 12-25 | GGUF | ? | yes | a Qwen 4 speed on an sm_120 card; today on an RTX 3090 |
| Air.rs (`SunayHegde2006/Air.rs`) | WATCH | 2.1.0 12-25 | GGUF, safetensors | ? | yes | a Qwen 4 speed on an sm_120 card |
| NormandyLLM (`OneZmodrinth/NormandyLLM`) | WATCH | commit 2c4a1a9 12-25 | GGUF | ? | ? | a Qwen 4 speed on an sm_120 card |
| draggy-engine (`Lucki74/draggy-engine`) | WATCH | commit f44a0c8 12-25 | GGUF | ? | ? | a Qwen 4 speed on an sm_120 card; its Qwen 4 check ran on a CPU |
| Tritium (`Quitetall/tritium`) | WATCH | commit 6689711 12-24 | own ternary | ? | ? | a Qwen 4 speed on an sm_120 card, and a quality check of its ternary file |
| Sandwich Engine (`sandeepmuttvarpu-png/sandwich-engine`) | WATCH | commit 27fbb13 12-22 | GGUF | ? | ? | compute kernels that differ from llama.cpp; Qwen 4 ran at 44.20 tok/s on an RTX 5050 Laptop |
| Icarus (`legendarylolo318-cloud/Icarus-engine`) | WATCH | xe0.2.25-1 12-04 | GGUF | ? | ? | a Qwen 4 speed on one PC with an sm_120 card; it divides a model between two PCs |
| llmx (`mxxm-t/llmx`) | WATCH | nightly 12-24 | GGUF | ? | ? | a tested CUDA build; today it runs on Vulkan and ROCm |
| gr8 (`kindlingai/gr8`) | WATCH | 1.8.0 11-29 | EXLR8 | yes | ? | a GLM speed on a discrete Blackwell card without Docker; today GLM runs on DGX Spark |
| Basalt of Aesoteric Labs (`aesoteric-labs/basalt`) | WATCH | based on Basalt 0.8.0; updated 12-24 | `.basalt` | yes | ? | a published speed on one sm_120 card; a changed copy of Basalt, mainly for DeepSeek; also Qwen 4 and GLM |
| llama.cpp of Torad Labs (`torad-labs/llama.cpp`) | WATCH | updated 12-21 | GGUF | yes | ? | a GLM speed on one sm_120 card; a changed copy of llama.cpp with its own sm_120 kernels; the speeds in its README are for Ternary Bonsai 2 |
| NInfer of wljmmx (`wljmmx/ninfer`) | WATCH | updated 12-25 | `.ninfer` | yes | ? | a Qwen 4 speed on one sm_120 card; a changed copy of NInfer for RTX 5090 and RTX 4090 |
| Quasar of Lesilva (`Lesilva/quasar`) | WATCH | 0.35.0; updated 12-23 | NVFP4, FP8, BF16 | yes | ? | a launch section here; with Qwen 4 it meets the other conditions of TEST (643 to 687 tok/s on one RTX PRO 6000); a changed copy of SGLang with its own sm_120 kernels |

| SKIP | Reason |
|---|---|
| Ollama, LM Studio, KoboldCpp, Unsloth Desktop, InferSSD, Betelgeuse, Phollama, Atomic-Chat, TensorSharp (default backend), text-generation-webui, Quasar (`retroheim/quasar.cpp`), Cluaiz, RAMforge, Skippy-QM, Twarok, kvmem-qwen4-nvfp4, KVDeck (`matlowai/KVDeck`) | use llama.cpp kernels |
| ninfer-all-swap, ninfer-dual5090-1m, basalt-avx, qwen4-35b-a3b-rtx5070ti, Strata-1 (`abddba1313-art/Strata-1`) | copies of NInfer-all, Basalt, Zako or Strata for another use (model switching, two RTX 5090, a CPU without AVX2) or in an earlier state; the README of Strata-1 is identical to the README of Strata |
| NVIDIA Dynamo, Narwhal, fluxibri_core, llamaMan (`nullata/llamaMan`), GPUStack (`gpustack/gpustack`), Stratum (`ananyat6979-commits/stratum`), Soulsteads Model Router (`soulsteads/soulsteads-model-router`), LLM Systems Manager (`llmsyscore/llm-systems-manager`), GPU Connect (`Himesh-29/GPUConnect`), SolanaLM (`cryptuon/solanalm`), InferenceFlow (`manishklach/InferenceFlow`), c0mpute (`profullstack/c0mpute`) | serving programs without their own kernels: they divide requests between other engines |
| Transformers | serving program without its own kernels: it runs on PyTorch |
| GCPU (`Generated-Computers/GCPU`) | serving program without its own model kernels: it uses the kernels of vLLM |
| ljqinfer (`lsdefine/ljqinfer`) | written for servers with NVIDIA A100 or A800, Ascend 910B or MetaX C588 cards |
| Quartz | written for one RTX 5060 Ti together with one RTX 3070 |
| ChonkStream | Windows 11 only: its requirements exclude Linux |
| QJet | RTX 5090 only: its requirements exclude every other card |
| DeepSeek-V4.1-Flash-1214-SGLang-8x-RTX-PRO-6000D (`JZY-Naoc/DeepSeek-V4.1-Flash-1214-SGLang-8x-RTX-PRO-6000D`) | patches and sm_120 kernels for SGLang, verified only on eight RTX PRO 6000D cards |
| submoe-splice (`KIM2548TH/submoe-splice`), WARMIND (`jcartu/WARMIND`), sm120-kit (`adi-suresh01/sm120-kit`), dgx-spark-recipes (`atakann/dgx-spark-recipes`) | patches for another engine beside a tool with another main purpose |
| OpenVINO GenAI, FastFlowLM, Radiance, Brilliance, Saber Engine, Gufo, halogen-flash-server, Pyroclast, Ocak, crucible-strix-halo, OmegaHIP, robigus, strata-hrx-loom, xe-serve, B-Line, asymarc-nano, ArcHitecture, intel-arc-inference-server, ruby-gfx906, mi-scream, SnowLLM, blueshift, llama.cpp-rdna-lab, caldera, ferrite (`grym3s/ferrite`), Lucebox, Keyhole, sycl-infer, Loki, Mantic, annul, artlite, vk-amd-kit (`Hydr0neFN/vk-amd-kit`), exl3-rdna4-recipes (`parth-thakre/exl3-rdna4-recipes`), moonshine (`outerreaches/moonshine`) | Intel, AMD or Vulkan |
| mlx-lm, MLX-Serve, Splash, Kapitsa, Sushi, OXIL, inferrax, MacFlash, Genie, mlx-engine, oMLX, Quench, nanoattention, mlx-vlm, vllm-mlx, nemo-engine, Locals, Vesperforge, qwen4-35B-A3B-metal, pmetal, evonwork, Rapid-MLX, gmlx (`asher/gmlx`), Splash for M1 and M2 (`paperniuk/splash`) | Apple |
| spark-lang, spark.cu, bare-engine, WenFeng, qwengine-dual-sparks, nosia-nano, basalt_gx10, LlamaTurbo, Mirage, STBLarge, dsv41-flash-1214-cuda-spark, qwen4-35b-a3b-dgx-spark-tinygrad, tenyak, Dluth, BeastLlama (`random-llama/spark-1000gbs-moe`), pico-dgx-ds4, pico-thor, openjev-qwen4, Alzeo (`hasso5703/alzeo`), NemoChonk-Nano-95B-DGXSpark (`ZackO2o/NemoChonk-Nano-95B-DGXSpark`), Mistral5-NemoChonk-Nano-Single-DGX-Spark (`prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark`), DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark (`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`), dsv41-tp4-dgx-spark (`kaka86mm/dsv41-tp4-dgx-spark`), Omega v1 (`elezior/DeepSeek-V4.1-Flash-1214-Omega-v1-4x-DGX-Sparks`), ArcFlash (`wojo/ArcFlash-DSV41-1214-4M-2x-Spark`), dsv41-1214-dgx-spark-toolkit (`npushkarev/dsv41-1214-dgx-spark-toolkit`), DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark (`sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark`), mistral5-nano-dgx-spark-w8 (`art22s/mistral5-nano-dgx-spark-w8`), Qwen4-hyperflare (`Actu4l-Human/Qwen4-hyperflare`), gx10_qwen4_35b_a3b (`Zerius486/gx10_qwen4_35b_a3b`), DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`) | DGX Spark, Jetson Thor or DRIVE Thor |
| Scream-P100, Scream-NC, 1CatRT, VoltaXceed, AmpereXceed, Tenseries, oce-pascal-llm-engine, aerinfer-t10, Basalt-Ampere, Basalt-Ampere-Next, Basalt-RTX40, llamAmpere, ninfer-4090, ninfer-3090, inkling-4090-engine, seppia-sm86, Strata-HotRod, manhattan-strata-inference-engine, ada-rust-8g, Basalt-4090 (`antoinewakim/Basalt-4090`), Scream-P100 of Leca-pt (`Leca-pt/Scream-P100`) | written for NVIDIA cards before Blackwell |
| REXL3, ALDRISE, Lapilli, volta-revival-35B, ninfer-all-rtx4090 | one other card only |
| Delta, qwen-blackwell-engine, ninfer-5090-windows, MobiInfer, TriPi, llm.asm, inferzero, tLLM, Densillion, Xinfer, bareback (`junioroo/barebackA`), MoE-Turbo, hot-context, Lightning-Infer, WinInfer, Tachyon-Qwen4, HyperStrata, Mantiq, xLLM, cv84x6-gguf-jit, hybrid-engine | Windows, phone, CPU or other platform |

### Every launch

- **Label** - **Run here** lists what ran on this workstation. Flags with the label "documented, not run here" come from the engine's own pages
- **Names** - `$MODEL` local path, `$DRAFT` drafter file, `$N` number of agents, `P6="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"` selects the PRO 6000, `P65="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2"` selects both cards
- **Publisher page** - copy its flags for this model and card first
- **No Failures line** - no error text is recorded yet: read the open issues of that engine
- **Context** - give the number; defaults start at 2,048 tokens
- **Slots** - the usual default is one request at a time, so a ladder measures a queue. The queue limit must be at least 32 in both launches
- **Two launches** - one agent and many agents; several engines stop drafting above one slot
- **Request fields** - send `temperature`, `max_tokens` and the reasoning effort in every request. `bench_saturation.py`, `qbench_codegen.py` and `run_quality.py` send the effort with `--reasoning-effort`. `run_context_1m.py` cannot send it: set the server default at launch where the engine has one, and record it
- **Cold prefill** - prefix caches are usually on: use a new prompt or clear the cache. `bench_saturation.py` sends the same prompt in every request, so turn the cache off for a cold reading: vLLM and kaiLLM `--no-enable-prefix-caching`, SGLang `--disable-radix-cache`, TensorRT-LLM `enable_block_reuse: false` in `kv_cache_config`, llama.cpp `--no-cache-prompt --cache-ram 0`, ik_llama.cpp and chonk.cpp `--cache-ram 0` with a new prompt, Basalt, Strata and Rhyolite `--prompt-cache 0` (Strata on `.strata` packs of Nano `--prefix-cache 0`), Maya on Nano and Qwen 4 `--prompt-cache 0`, NInfer, NInfer-all, NInferno and Lumenfold `--no-prefix-reuse`, Seppia `--cache-isolation off`, siphon on Qwen 4 `--no-prefix-cache`, tqLLM `--prompt-cache off`, Barbatos `BARBATOS_QWEN4_PREFIX_POOL_MAX=0`. No switch was found for Flare, lunatic-local, TabbyAPI, Perence on Qwen 4 and siphon on Nano: use new prompts. The other sections name their switch
- **Copied text** - many engines also draft by copying repeated text, which makes a repeated prompt or answer faster than new text. Turn it off to measure the drafter alone: Basalt, Strata and Rhyolite `--suffix-draft 0`, Maya on Nano and Qwen 4 `--drafting mtp`, lunatic-local on Qwen 4 GGUF files `LUNATIC_SUFFIX_BYPASS=0`, Seppia `SEPPIA_DFLASH2_SUFFIX=0 SEPPIA_MTP_SUFFIX=0`, siphon on Qwen 4 `SIPHON_PROMPT_LOOKUP=0`, Barbatos `BARBATOS_QWEN4_DISABLE_LOOKUP=1`, Lumenfold `LUMENFOLD_SUFFIX_SPEC=0`, lunatic-local on Muse Glimmer `LUNATIC_SUFFIX=0`. The other sections name their switch
- **Warm-up** - discard one request of 512 tokens; the first request compiles kernels and fills caches
- **Drafting** - background in [Speculative decoding](speculative-decoding.md)

A model larger than one card needs one of these placements. Entries marked * ran here; the others are documented, not run here. For two cards replace `$P6` by `$P65`; the PRO 6000 is then device 0. Basalt, Maya and Strata select cards with their own flag.

| Placement | Engines and flags |
|---|---|
| Layers on the PRO 6000 and PRO 5000 | llama.cpp `-ts 96,72` *, ExLlamaV3 `gpu_split` *, Maya `--gpus 1,2` *, Strata `--gpu 1,2` *, vLLM `pipeline_parallel_size=2` with `VLLM_PP_LAYER_PARTITION` (ran on the PRO 6000 and PRO 4000), NInfer-all `--tensor-parallel` without `--cuda-graph` * (lost 43.4 %), Basalt `--gpu 1,2 --gpu-mode peer` |
| Experts partly in host memory | llama.cpp `--n-cpu-moe` *, NInfer-all `--expert-residency host --expert-host-mib <MiB> --cuda-graph` *, FreeToken `--moe-strategy offload --moe-cache-auto` *, Strata and Maya (automatic) *, Flare deployment `gb202-tp1-pool`, KTransformers, chonk.cpp, SGLang `--enable-paged-experts`, vLLM `--cpu-offload-gb` (not with CUDA graphs), Eke Hive (automatic, see its **Host memory**), Seppia `--moe-host-budget`, tqLLM `--moe-host-mb`, Lumenfold `--host-moe-layers`, Gravel `--gpu-experts` below 100%, Zako (experts above `--vram-budget`), Basalt (automatic; on WSL2 the first request fails, issue 3480) |

### vLLM

- **Run here** - 0.24.0 to 0.35.0rc1.dev648: `--max-model-len`, `--max-num-seqs`, `--gpu-memory-utilization`, FP8 KV, MTP 3, prefix caching, both parsers. 0.36.0rc1.dev801 with Nano, 1, 8, 12, 16 and 32 slots: the flags of **Nano adds**, MTP 2 and 3, `draft_lm_head_quantization` `fp8`; start script in [Mistral 5 Nano](../models/mistral-5-nano.md). `b12x` with Nano: three starts, with 12 and 16 slots, see Traps. 0.36.0rc1.dev801+g3f73d2829 with Muse Glimmer 1.5: BF16 and NVFP4, `--max-num-seqs` 1 and 32, `--kv-cache-dtype` `nvfp4_swa_fp8` and `fp8`, `VLLM_KV_CACHE_LAYOUT=BLNHC`, DFlash2 15, `--enable-prefix-caching`, `--generation-config auto`, `--enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer`, `--chat-template` with `preserve_thinking` and `--default-chat-template-kwargs '{"reasoning_effort":"high","preserve_thinking":false}'`. Other flags: documented, not run here
- **Before the start** - export the block of [Toolchain env](toolchain-env.md)
- **Support check** - search the `architectures` value of `config.json` in `vllm/model_executor/models/registry.py` of the installed package. No match: use a newer nightly

```bash
env $P6 VLLM_ENGINE_READY_TIMEOUT_S=3600 vllm serve $MODEL --max-model-len 1048576 --max-num-seqs 1 \
  --enable-auto-tool-choice --tool-call-parser <name> --reasoning-parser <name> \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

- **Nano adds** - `--tokenizer-mode mistral --config-format mistral --load-format mistral --kv-cache-dtype fp8_ds_mla --kernel-config.linear_backend_per_quant '{"mxfp8":"flashinfer_cutlass"}'`, and in the environment `PYTHONPATH` with the helper folder `no-cutedsl-cuda-quant` of the [Nano recipe](../models/mistral-5-nano.md). `{"mxfp8":"b12x"}` is a CuTe-DSL kernel and runs without the helper folder; a gain is not proven here, see **Levers, many agents**
- **Qwen 4 adds** - `--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8`; in the speculative block `"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"`
- **Many agents** - `--max-num-seqs` at the highest level. Context is per request; one shared KV pool
- **Wrong defaults** - no drafting without `--speculative-config`. `--max-model-len auto` lowers the context. The default 1,024 slots exceed memory with Nano at 1M. `--enforce-eager` turns CUDA graphs off. The API server reads at most 8,192 prompt tokens per step on a card of 70 to 160 GiB and 2,048 on a smaller one: `--max-num-batched-tokens 16384`. `generation_config.json` of the model fills omitted sampling fields, and its `max_new_tokens` limits the output: `--generation-config vllm`. `--kv-cache-dtype auto` follows the checkpoint, on Nano `fp8_ds_mla`: give and record the format. A drafter with a shorter context can lower the context with only the warning `reducing max_model_len`. In 0.36.0rc2 the n-gram table of Qwen 4 and DeepSeek is in host memory: `--engram-config '{"cpu_offload": false}'` when it fits on the card
- **Proof** - log `Resolved architecture`, `Using max model len`, `Maximum concurrency for`, `Graph capturing finished`, `Avg Draft acceptance rate`, kernel `FlashInferCutlassMxfp8LinearKernel`, for b12x `B12xMxfp8LinearKernel`; slots: `Running: N reqs` reaches the level; metric `vllm:num_preemptions` 0. Placement: `Model loading took N GiB memory` close to the size of the weights, and no `--cpu-offload-gb`
- **Levers, one agent** - MTP 3, then 2, 4, 5 → b12x (published +22 % on our card type) → `draft_lm_head_quantization` → FlashInfer autotune on. Nano here, not alternated: MTP 2 gave no gain over MTP 3; the gain of `draft_lm_head_quantization` `fp8` is not proven, 577.1 against 545.0 tok/s in total at 8 agents is inside the spread of the control
- **Levers, many agents** - smaller KV format → `--max-num-seqs` → `--max-num-batched-tokens 16384` → b12x → drafting off. Nano here, 16 slots: b12x 791.3 against 709.8 tok/s in total at 12 agents, inside the spread of the control, which ran at higher host load; both miss 70 tok/s per agent. With `flashinfer_cutlass` and 12 slots 12 agents had 841.8 and 856.6 in total, 74.0 and 75.0 each
- **Quality** - KV below BF16 needs the quality set. `rejection_sample_method: fly` is lossy
- **Muse Glimmer 1.5** - supported from PR 75696 (merged 12-21); recipe PR 75897; page recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B, YAML `nightly_required: true`, `min_vllm_version: 0.36.0`, `rtx_pro_6000: supported`, `rtx_5090: verified`. Use nightly or image `vllm/vllm-openai:muse-glimmer-15` (0.36.0rc1.dev494); the 0.36.0 release of 12-25 fails to load the NVFP4 checkpoint (issue 77942). Checkpoints: BF16 `meta-models/Muse-Glimmer-1.5-30B` 59.582 GB + `-assistant` 5.544 GB; NVFP4 `-NVFP4` 17.430 GB + `-NVFP4-assistant` 1.870 GB; INT4 cannot be loaded. Flags: `--generation-config auto --max-model-len auto --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer`; DFlash2 `--speculative-config '{"method":"dflash","model":"meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant","num_speculative_tokens":15}'` with `--max-num-seqs 64` on RTX PRO 6000; the per-batch schedule `[[1,7,15],[8,31,7],[32,128,3]]` is published for GB200/GB300/RTX 5090; `--kv-cache-dtype nvfp4_swa_fp8` is listed for B200/B300/GB200/GB300 in the YAML (`hardware: default unsupported`), and on SM120 with DFlash2 use `VLLM_KV_CACHE_LAYOUT=BLNHC` (issue 75894)
- **Published, Muse Glimmer 1.5** - RTX 5090 32 GB at 400 W, NVFP4 + DFlash2, medium effort, 1,024-token output: 413.5 tok/s one user decode, 1,454 tok/s total at 32 requests; GB200 838.9 / 8,805 at 128; GB300 804.3 / 9,919; DGX Spark 64.7 / 492 at 64; MI355X 548.1. RTX PRO 6000: no vLLM figure; llamaperf user report 12-19: 74.7 tok/s without draft, 139.3 with DFlash (NVFP4A16 GPTQ, context not stated)
- **Muse Glimmer 1.5 ran here** - 0.36.0rc1.dev801+g3f73d2829 with Meta BF16 + BF16 DFlash-2 assistant (65.126 GB) and Meta NVFP4 + NVFP4 assistant (19.300 GB): BF16 loaded 1,048,576 context at 1 and 32 slots; NVFP4 loaded 1,048,576 at 32 slots (the NVFP4 one-agent launch was not measured); DFlash2 15 drafts best (7, 8 and the per-batch schedule slower); `--max-num-seqs` 32 for several agents (16 and 64 gave no gain); `--max-num-batched-tokens 16384` no gain; prefix caching on. `--kv-cache-dtype nvfp4_swa_fp8` with `VLLM_KV_CACHE_LAYOUT=BLNHC` keeps 16,712,696 KV tokens (15.94x at 1M) and gives 2,928.2 tok/s total at level 8 (391.3 per agent) for NVFP4; `--kv-cache-dtype fp8` loads (3,502,058 tokens) but is 172 tok/s slower at level 8; default KV is BF16 (`kv_cache_dtype=auto`). One-agent BF16 is 255.5 tok/s at level 1. `--generation-config auto` loads temperature 1.0, top_p 0.95, top_k 64; requests at temperature 0 are greedy
- **Muse Glimmer 1.5 strip finding** - the stock Muse template has no `preserve_thinking` variable, so only the campaign template (model template plus `preserve_thinking`; kept at `configs/muse-glimmer-chat-template.jinja`) makes the strip act. With it, `--default-chat-template-kwargs '{"reasoning_effort":"high","preserve_thinking":false}'` sets effort high and strips earlier thinking while keeping the active tool loop: earlier-thinking request 184 tokens with and without reasoning (NInfer-all and vLLM); active tool loop keeps 30 extra tokens (779 against 749 on vLLM); request `preserve_thinking: true` gave 211. The agent task ran 8 of 8 on the BF16 reference. `/tokenize` drops `reasoning_content` on an assistant message with `tool_calls`, while `/v1/chat/completions` keeps it and streams reasoning in `reasoning`
- **Published** - Nano, PRO 6000 Max-Q 300 W, 1M context, default kernel: 97.7 / 413.1 / 581.1 tok/s at 1 / 8 / 16
- **Failures** - `cudaErrorUnknown` (999): see Traps. `CuTe-DSL backend requested but CuTe-DSL is not available`: the helper folder of **Nano adds** is missing. `UVA is not available`: `VLLM_WSL2_ENABLE_PIN_MEMORY=1`. `KV cache is needed`: smaller KV format, then fewer slots. Muse Glimmer 1.5: `The size of tensor a (6656) must match the size of tensor b (3328)` loading Muse-Glimmer-1.5-30B-NVFP4 on the 0.36.0 release: use the nightly or image `muse-glimmer-15` (issue 77942). DFlash2 warmup `CUDA error: an illegal memory access` at the 512-request warmup batch on RTX PRO 6000 with default `--max-num-seqs`: `--max-num-seqs 256`; fix PR 76653 open (issue 75912). With DFlash2 + `--kv-cache-dtype nvfp4_swa_fp8` on SM120 the 64 KiB drafter page pads the 9 KiB NVFP4 page: KV capacity 14.9M tokens to 2.04M at 1M; `VLLM_KV_CACHE_LAYOUT=BLNHC` works around it; proper fix PR 72024 open (issue 75894)
- **Failures, Muse Glimmer 1.5** - `--kv-cache-dtype nvfp4_4over6_swa_fp8` refused before loading: `ValueError: No valid attention backend found for cuda ... kv_cache_dtype=nvfp4_4over6 ...`; unquoted `--speculative-config` fails argument parsing. DFlash2 warmup illegal memory access (issue 75912) did not occur at 1 or 32 slots, so `--max-num-seqs 256` was not needed. Startup warnings with this model: `FlashInfer's precompiled kernels are missing or do not match flashinfer-python 0.7.7`, `Auto-initialization of reasoning token IDs failed`, `Draft model DFlash2Qwen3ForCausalLM does not support external multimodal embeddings`, `Add 8 padding layers, may waste at most 160.00% KV cache memory`, `Raising encoder_cache_size from 8192 to 76800 tokens`, `[Flashinfer]: Error querying CC state: Not Supported`; the parser separated reasoning in every request. First BF16 start ready in 766 s (643 s first-use FlashInfer `topk` JIT), later 117 to 121 s; NVFP4 ready in 327 s; one Triton JIT warning during coding: `_gumbel_sample_kernel`
- **EXL3 plug-in** - vllm-exl3 on two cards never answered here: cudart `driverStatus` is not written (repaired with a preload library), the `cudaHostRegister` alias differs (repaired in `_uva_alias`), and a Gloo all-reduce cannot be captured in CUDA graphs (not repaired)

### SGLang

- **Run here** - 0.5.14 with default settings. Every flag below: documented, not run here
- **Install** - own environment, cu134 torch index, full CUDA 13 toolkit
- **Support check** - the cookbook page of the model offers "RTX PRO 6000"

```bash
env $P6 python -m sglang.launch_server --model-path $MODEL --trust-remote-code --context-length 1048576 \
  --max-running-requests 1 --mem-fraction-static 0.85 --chunked-prefill-size 8192 --enable-metrics \
  --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --reasoning-parser auto --tool-call-parser auto
```

- **Qwen 4 adds** - `--qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 --no-ple-offload-embedding`
- **Many agents** - set `--max-running-requests $N` and add `--cuda-graph-max-bs-decode $N`. Context is per request; one shared pool
- **Wrong defaults** - no drafting, no metrics, no parsers; the n-gram table of BF16 Qwen 4 goes to host memory. With a drafter and no `--max-running-requests` the limit is 48 requests. Omitted sampling fields come from the model: `--sampling-defaults openai`. Qwen 4 on Blackwell gets the 4-bit KV format `fp4_e4m3_block16` when the checkpoint names none: `--kv-cache-dtype fp8_e4m3`, control `bf16`. On Qwen 4 `--mamba-full-memory-ratio` is 0.9, so about 47 % of the cache memory goes to the recurrent states and the rest to KV; this can limit the context or the number of requests: read `max_mamba_cache_size` and `#tokens` in the start log and set the ratio. `--disable-radix-cache` lowers the state slots per request from 5 to 1
- **Proof** - start line with `max_running_requests` and `context_len`; `Decode batch` lines with `cuda graph: True` and `#queue-req: 0`; metric `sglang:spec_accept_rate`. Placement: `Load weight end. ... mem usage=N GB` close to the size of the weights, with no `--enable-paged-experts` and no `--cpu-offload-gb`
- **Levers, one agent** - DFlash2 drafter → NEXTN depth → n-gram table on the card → `--moe-runner-backend`
- **Levers, many agents** - `--mem-fraction-static` in steps of 0.01 → KV format → DFlash2 → `--moe-runner-backend flashinfer_cutlass`
- **Quality** - pin `--kv-cache-dtype`. `flashinfer_cutlass` uses 4-bit activations, Marlin BF16. Keep acceptance thresholds at 1.0
- **Published** - Qwen 4 NVFP4, DFlash2, PRO 6000, power not stated: 320.3 / 1,167.8 / 1,757.2 tok/s at 1 / 8 / 32
- **Failures** - `KV cache pool is full. Retract requests.` makes a peak invalid. `CUDA_HOME environment variable is not set`: toolkit missing. Muse Glimmer 1.5 on branch muse-glimmer-1.5: open issue 60165 (TP2 + DFLASH on sm_120 hangs in draft-verify CUDA graph capture); verified RTX PRO 6000 config is BF16 + BF16 KV with `--context-length 65536`; NVFP4 verified only on B200

### TensorRT-LLM

- **Run here** - only the import of 1.3.0rc9, which never returned from `MPI_Init`. Every flag below: documented, not run here
- **Install** - `tensorrt_llm==1.4.0rc8`; the plain name installs 1.3.0, which has no PRO 6000 file for Qwen 4
- **First step** - `timeout 120 python -c "import tensorrt_llm"`. If it does not return, record the failure and stop with this engine
- **Support check** - `supported-models.md`, then a `rtx-pro-6000` file in `examples/configs/curated/`
- **Start** - `env $P6 trtllm-serve $MODEL --port 8080 --reasoning_parser auto --tool_parser auto --config <file>`

```yaml
max_seq_len: 1048576
max_batch_size: 1   # many agents: N here and in cuda_graph_config; context is per request, one shared KV pool
enable_chunked_prefill: true
cuda_graph_config: {enable_padding: true, max_batch_size: 1}
kv_cache_config: {free_gpu_memory_fraction: 0.9}
speculative_config: {decoding_type: MTP, max_draft_len: 3}
```

- **Wrong defaults** - no CUDA graphs and no drafting on Qwen 4. Curated files stop at 16 requests and half of the free memory. For models with recurrent states, `avg_seq_len` in `kv_cache_config` is half of `max_seq_len` when absent, and the memory split between states and KV follows it: set it to the length of the test requests
- **Proof** - `enable_iter_perf_stats: true` gives `numActiveRequests` and `numQueuedRequests` in `/metrics`; `per_request_spec_decode_stats: true` gives acceptance. Turn both off for the speed run. The resolved configuration shows context and graphs. Placement: no such output found
- **Levers, one agent** - CUDA graphs → MTP 3 → `moe_config.backend` → n-gram table on the card
- **Levers, many agents** - batch and graph size → KV format → `enable_block_reuse` with `mamba_state_config.periodic_snapshot_interval: 256` → `max_num_tokens`
- **Quality** - KV `dtype` overrides the checkpoint. Keep `use_relaxed_acceptance_for_thinking` off; set `use_rejection_sampling: true` above temperature 0
- **Failures** - CUDA invalid argument at start: lower `free_gpu_memory_fraction`

### llama.cpp

- **Run here** - `4fc4ec5`, b12977: drafter flags, `-c`, `-np`, `-ngl`, `-ngld`, `-fa on`, `--fit off`, `-ts`, `-t`, `-b`, `-ub`, `--n-cpu-moe`. b13721 with Muse Glimmer 1.5 BF16 GGUF: `--mmproj`, `--image-max-tokens 4096`, `--model-draft`, `--spec-type draft-dflash`, `--spec-draft-n-max 15`, `-ngld 999 -ngl 999 -fa on -c 1048576`, `-np 1` and `-np 32 -kvu --kv-unified-per-slot 1048576`, `--fit off --metrics -lv 4`, `--top-k 0 --top-p 1 --min-p 0`; build script in the Muse Glimmer recipe. Other flags: documented, not run here
- **Build** - [llama.cpp CUDA build](llamacpp-build.md); `vendor/llama.cpp` is older than Nano support
- **Support check** - search the architecture in `src/llama-arch.cpp`, and the pull requests for MTP

```bash
env $P6 llama-server -m $MODEL -md $DRAFT --spec-type draft-mtp --spec-draft-n-max 3 \
  -c 1048576 -np 1 -ngl all -ngld all --fit off -fa on --metrics --port 8080
```

- **DeepSeek** - its drafter is DSpark: `--spec-type draft-dspark` with the DSpark file in `-md`
- **Many agents** - `-np $N -kvu --kv-unified-per-slot 1048576 -c <pool>`. Without `-kvu` each slot gets `-c` divided by `-np`
- **Wrong defaults** - `--fit on` reduces the context without an error. No `-np` means 4 slots. No drafting. Temperature 0.8. `-cmoe` and `-ncmoe` put experts in host memory. Samplers `top_k` 40, `top_p` 0.95 and `min_p` 0.05 are on: `--top-k 0 --top-p 1 --min-p 0`, or send the fields. With a full shared pool the newest request pauses and is computed again: use a larger `-c`; `--no-kv-unified-preempt` shows the shortage
- **Proof** - `offloaded N/N layers to GPU`, `n_slots`, `n_ctx_slot`, `flash_attn`, `draft acceptance`, `USE_GRAPHS = 1`; metric `llamacpp:n_busy_slots_per_decode`
- **Levers, one agent** - drafting → CUDA graphs on (off: 68.26 against 184.62) → draft depth 1 to 5 → n-gram drafting for copied text → `-ub`, `-b` for prefill
- **Levers, many agents** - slots equal to the level → `-kvu` against divided → drafting on or off per level → `-ub`, `-b`
- **Quality** - MXFP4 uses 4-bit activations on Blackwell; `GGML_CUDA_MMQ_PREC=q8` uses 8 bits. Precision can differ between 1 and many requests: run the quality set at both
- **Muse Glimmer 1.5** - supported: PR 35153 merged 12-18 (vision/video projector and converter); `muse-glimmer` in `src/llama-arch.cpp`; DFlash types in `common.h`. GGUF `meta-models/Muse-Glimmer-1.5-30B-GGUF` revision `916bf4e6`: INT4-Q4_K 15.686 GB + dflash 1.884 GB + mmproj 1.664 GB (19.235 GB). Launch: `llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 4096 --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 -ngl 999 -fa on`; add `-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16` only with PR 35154 (open on 12-26) or its draft copy; build CUDA with `q4_1-q4_1` in `-DGGML_CUDA_FA_QUANTS`; video needs ffmpeg and ffprobe. For Muse Glimmer use `--spec-type draft-dflash` (some issues write `draft-dflash2`), not `draft-mtp`
- **Muse Glimmer 1.5 ran here** - b13721 with `ggml-org/Muse-Glimmer-1.5-30B-GGUF` `4d7120d7` BF16 GGUF + BF16 dflash + BF16 mmproj (65.136 GB), not the `meta-models` INT4 build: one-agent 202.6 tok/s level-1 mean (175.7, 213.9, 218.1); 32 slots `-np 32 -kvu --kv-unified-per-slot 1048576 -c 1048576` highest passing level 4 at 521.5 tok/s total / 133.0 per agent, level 16 highest total 760.5 at 48.6 per agent (below the 50 tok/s floor); quality 60/60; coding screen 157.9 s; draft acceptance 78.8% on the ladder against 20.3% on codegen and 15 to 24% on probes and prose. `--spec-type draft-dflash` resolves to `draft-dflash2`; `-lv 4` is needed to print the GGML INFO proof lines (`offloaded N/N layers to GPU`, `flash_attn = enabled`, KV buffer sizes; default verbosity 3 filters them); `--top-k 0 --top-p 1 --min-p 0` removes the wrong sampler defaults; BF16 KV fits at 1,048,576 (13,312 MiB non-SWA, SWA 2,515.50 MiB and draft SWA 1,290.00 MiB at 32 slots). Prompt sharing between slots is disabled for a sliding-window model (`not supported with a sliding window, it needs --swa-full`); hybrid SWA KV flags need PR 35154 (open on 2026-12-26, not in b13721) and were not tried
- **Quirks, Muse Glimmer 1.5** - no start failure or failed request; startup prints `load: setting token '<|message|>' attribute to USER_DEFINED`, `security: no API key is set and CORS allows all origins` and `chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)`; `reasoning_tokens` is null in the codegen JSON because llama.cpp `usage` has no `completion_tokens_details` (completion tokens include reasoning); vision loaded but no image or video request was sent
- **Published, Muse Glimmer 1.5** - no first-party Blackwell speed found; llamaperf user report 12-19: RTX Pro 4000 Blackwell SFF 24 GB, 70 W cap, UD-Q5_K_M, Q8 KV, 262,144 context, DFlash n_max=15 (38.67% acceptance): 84.6 tok/s best tuned
- **Failures** - library errors: see the build recipe. The DeepSeek drafter lost 22 to 37 % at 32 agents. Muse Glimmer 1.5 + `draft-dflash2`: CUDA illegal memory access mid-generation on one RTX 4060 Ti (open issue 35476); CUDA Windows `unparsed peg-native output` server error (open 35402); Metal garbage tool-call arguments (open 35393); broken tool_calls with 1.5 (open 35250); Vulkan Windows changes greedy output on Japanese prose (open 35653). Hybrid SWA KV flags need PR 35154, still open (12-26)

### ik_llama.cpp

- **Run here** - build 5380: drafter flags, `-c`, `-np`, `-ngl`, `-ngld`, `-fa on`. Other flags: documented, not run here
- **Build** - `main` of 2026-12-24 or later for Nano; `vendor/ik_llama.cpp` has no CUDA server
- **Support check** - as llama.cpp, in its own source

```bash
env $P6 llama-server -m $MODEL -md $DRAFT --spec-type mtp:n_max=3 -np 1 -c 1048576 -ngl 999 -ngld 999 \
  -fa on --jinja --reasoning-format deepseek --metrics --no-context-shift --port 8080
```

- **DeepSeek** - `--spec-type dspark:n_max=3` with the DSpark file
- **Many agents** - remove `-md` and `--spec-type`: drafting works with one slot only. `-np $N -c <N × context>`; the slots divide `-c`
- **Wrong defaults** - GLM needs `--dsa`. MTP drafting stops below a probability of 0.75: `--spec-type mtp:n_max=3,p_min=0.0`. Temperature 0.8, `top_k` 40, `top_p` 0.95 and `min_p` 0.05: `--top-k 0 --top-p 1 --min-p 0`, and send the temperature
- **Proof** - `offloaded N/N layers`, `KV self size`, slots: `initializing slots` with `n_slots`, `n_ctx_slot`, `draft acceptance rate`
- **Levers** - one agent: `n_max` 1 to 5 → `--spec-autotune` → `-ub 4096 -b 4096`; CUDA graphs are on in a build with `USE_CUDA_GRAPH`, and `-cuda graphs=0` is only a control. Many agents: slots → `-ub`, `-b`
- **Quality** - never use `-ser`, which removes experts. `--nvfp4-precision auto` can select 4-bit activations and `--fp8-precision auto` 8-bit ones; control: `--nvfp4-precision int8 --fp8-precision w8a16`
- **Failures** - DeepSeek reserves the full context in every slot: 32 slots exceeded the card (4.05 tok/s). Qwen 4 gave 65.26 tok/s with default flags (llama.cpp: 187.6), cause unknown

### ExLlamaV3 with TabbyAPI

- **Run here** - 1.6.2: `max_seq_len`, `cache_size`, `cache_mode`, `max_batch_size: 1`, `chunk_size`, `gpu_split`, MTP. Other keys: documented, not run here
- **Install** - torch 2.13.0+cu132, release wheel, TabbyAPI checkout
- **Support check** - `arch_string` in `exllamav3/architecture/`
- **Start** - save the block as `config.yml` in the TabbyAPI checkout and run `env $P6 python main.py` there

```yaml
model: {model_name: <folder>, max_seq_len: 1048576, cache_size: 1048576, cache_mode: FP16, max_batch_size: 1, chunk_size: 2048, warmup: true, reasoning: true, tool_format: <name>}
draft_model: {draft_mode: mtp, draft_num_tokens: 3}
network: {port: 8080, disable_auth: true, enable_metrics: true}
```

- **Many agents** - `max_batch_size: N`, `cache_size` as large as fits; all requests share it
- **Wrong defaults** - 4 requests at a time on recurrent models such as Nano. `draft_mode: model` drafts nothing. `warmup: false` gave 29.33 tok/s in round 1 here. Without `cache_size` the cache gets the size of `max_seq_len`; a smaller `cache_size` lowers `max_seq_len` to the same number: set both. While other requests generate, prompts are read in half chunks with a pause of 4 steps: `shared_chunk_size: 2048`, `prefill_cooldown: 0`. The n-gram table is read from the disk: `ngram_ram: true`
- **Proof** - `Context: max_seq_len`, `Using main model MTP component for drafting`, `draft a/b accepted`; metric `requests_deferred` 0. Placement: no line `Running N MoE layers ... on the CPU`
- **Levers** - one agent: MTP → depth 2 to 5 → smaller build → `dynamic_draft`. Many agents: `max_batch_size` → drafting off → `chunk_size`
- **Quality** - bits per weight, `cache_mode`, `EXL3_INT8_GEMV`. `recurrent_state_fp32: true` as control, because the recurrent state is FP16
- **Failures** - `Insufficient VRAM in split`: leave working memory in `gpu_split`. Tensor parallel needs more than the 64 MiB of `/dev/shm`. No Anthropic route. Muse Glimmer 1.5 needs 1.7.6: 1.7.5 had sliding_window 4096 windowed-attention corruption (issue 838) and vision fp16 overflow (issue 818)

### KTransformers

- **Documented, not run here** - every flag. It computes experts on the CPU
- **Support check** - a page for the model in `doc/en/`

```bash
env $P6 python -m sglang.launch_server --model-path $MODEL --kt-weight-path $MODEL --kt-method FP8 \
  --kt-cpuinfer 32 --kt-threadpool-count 1 --kt-num-gpu-experts <as many as fit> --context-length 1048576 \
  --max-total-tokens <pool> --max-running-requests 1 --cuda-graph-bs 1 --trust-remote-code
```

- **Qwen 4** - every routed expert stays on the CPU and drafting is not supported, so neither is a lever. Use `--kt-num-gpu-experts 0 --disable-radix-cache --disable-overlap-schedule --disable-cuda-graph-padding --moe-runner-backend triton --attention-backend triton --mamba-scheduler-strategy no_buffer`
- **GLM** - `--kt-gpu-prefill-token-threshold 0`: above 0 the engine sets the number of experts on the card to 0 without a message
- **Many agents** - `--max-running-requests $N --cuda-graph-bs 1 2 4 8 16 32`; other batch sizes run without graphs. On GLM the engine always uses the graph sizes 1, 2 and 4 and turns the prefix cache off: more than 4 requests run without graphs, record it. Context is per request; one shared KV pool of `--max-total-tokens`
- **Wrong defaults** - example contexts of 8,192 and 16,384; more threads than 32 physical cores. `--kt-method` is AMXINT4 and `--kt-threadpool-count` 2: the launch sets both
- **Proof** - `kt_kernel.__cpu_variant__` is an AVX512 BF16 variant; graph sizes in the start log; VRAM before and after loading for the experts. Context, slots and draft acceptance: no such output found
- **Levers** - one agent: graphs → experts on the card → threads → EAGLE drafting. Many agents: graph sizes → experts on the card
- **Quality** - `AMXINT4` and `--kt-max-deferred-experts-per-token` above 0 lose accuracy
- **Failures** - `CUDA compiler not found`: put `nvcc` on the path

### Basalt

- **Run here** - 0.11.0 with Nano on the PRO 6000 and the PRO 5000: `--gpu`, `--max-context 1048576`, `--kv int8`, `--max-running` 1 to 32, `--spec` 0 to 8, `--answer-room 0`, `--draft-vocab none`, `--pool-workers`, `--reproducible`; start script in [Mistral 5 Nano](../models/mistral-5-nano.md). 0.11.0 with Muse Glimmer 1.5 on the PRO 6000 and PRO 4000: `--max-context 1048576`, `--kv int8|fp8|nvfp4|fp16`, `--max-running` 1,2 and 32, `--spec` 0,8,12 and 16, `--prompt-cache 0`, `--answer-room 0`, `--thinking-loop-tokens 0`, `--vision dynamic`, `--gpu 1` and `--gpu 0`; MXFP8 conversion with `tools/convert/convert.py --checkpoint ... --drafter ... --vision-from ... --out ... --workers 16`; start script in the Muse Glimmer recipe. On Nano `--kv-pool` with a number is refused, and all slots share one pool that holds one full context. Other flags and models: documented, not run here
- **Card** - `--gpu` uses nvidia-smi numbers; do not set `CUDA_VISIBLE_DEVICES`
- **Support check** - `docs/models/models.json`, then a start with `--gpu-plan`

```bash
bin/basalt serve $MODEL --gpu 1 --max-context 1048576 --kv <format> --host 127.0.0.1 --port 8080
```

- **KV format** - `int8` for Nano and Qwen 4, `fp8` for DeepSeek (it refuses `int8`), `fp16` for GLM
- **Drafting** - defaults: Nano `--spec 4`, Qwen 4 `--spec 8`, GLM 0; state the value
- **Many agents** - `--max-running $N`; context per slot, one shared pool. On Nano 1, 2, 3, 4, 8, 16 and 32 slots were granted as asked. No best number of slots is proven: 8 agents got 811.2 tok/s with 8 slots and 639.3 with 32, and one round of the control reached 792.4; 2 agents got 310.8 / 259.6 / 329.6 / 323.0 with 2 / 3 / 4 / 32 slots. With 16 slots 12 agents had 971.6, 918.5 and 876.1 tok/s in total in three measurements, 81.1, 76.9 and 73.2 each; 13 agents had 69.86 each. GLM has one slot and refuses `--max-running`
- **Wrong defaults** - context 8,192 (Nano 32,768), one request, GPU 0. On Nano `top_p` below 1 or `top_k` above 64 can turn the fast output head off; `top_p` 1.0 does not. `--answer-room auto` ends the thinking to keep a quarter of the output limit: `--answer-room 0`. Set `--thinking-loop-tokens` (default 256) to 0, and `--mtp-window` (default 32,768) for the MTP drafter of Qwen 4 to 0. `--ple-io direct` reads the n-gram table of Qwen 4 and DeepSeek from the SSD: `--ple-io ram`. Nano knows only the efforts low, high and max: `medium` becomes high, `minimal` and `none` become low, `xhigh` becomes max
- **Proof** - load line `512 of 512 a layer`, `0 GiB in RAM` (Nano names a second copy there, `46.31 GiB in RAM`, with every expert on the card), `context C`; request line `hit=100%`, `acc=`; `/metrics` `batch_slots_asked` equals `batch_slots_granted`. The load line of the experts is in the engine log, whose path the server prints as `engine log:`; all starts write to this file
- **Levers** - one agent: drafting → all experts on the card → KV format. Many agents: `--max-running` → KV format. `--draft-vocab none` on Nano was slower at 1, 2 and 3 agents on the PRO 6000 with 4 slots; on the PRO 5000 no difference is proven
- **Quality** - keep `--relaxed-drafting`, `--route-prior`, `--route-tail-skip` off
- **EXL3 packs** - fork `abliter8-ai/basalt`, `--spec 6`
- **Muse Glimmer 1.5** - supported from 0.10.0 (`docs/models/museglimmer.md`, arch id `museglimmer`); pack `jesdga/Muse-Glimmer-1.5-Basalt` revision `cc9927ff`, `Muse-Glimmer-1.5-30B-NVFP4.basalt` 19.308 GB (17.98 GiB; repo 19.311 GB; text + vision + DFlash-2); own converter `tools/convert/convert.py --checkpoint DIR --drafter DIR`; STQ PAIR1 packs 10.93-15.32 GiB; MXFP8 pack 30.14 GiB; context up to 1,048,576; `--kv int8|fp8|nvfp4|fp16`; `--spec 16` default with drafter; `--max-running` up to 64; `--vision dynamic`
- **Muse Glimmer 1.5 ran here** - 0.11.0 on the PRO 6000: MXFP8 pack 30.14 GiB made here by the converter from Meta BF16 + NVFP4 assistant + NVFP4 vision; `--kv int8 --spec 16` one slot gives 402.0 tok/s level-1 mean in the screen and 420.1 tuned; 32 slots highest passing level 2 at 480.3 tok/s total / 240.2 per agent (drafting drops out from 16 running slots: `drafts accepted 0 of 0`); coding with `--kv fp16 --spec 16` is 54.28 s mean e2e (KV sweep: `--kv int8` 112.91 s, `--kv nvfp4` 71.13 s, `--kv fp8` 78.57 s, `--kv fp16` 54.28 s; fp8 and fp16 pass Accept, fp16 is strongest); `--spec 0` drafting off 45.95 tok/s single thread, `--spec 8` and 12 are losses; `--kv fp8`/`fp16` single-thread gains stay below the control spread, `--kv nvfp4` is unstable at 512 tokens (306.32, 173.75, 187.53 tok/s); `--prompt-cache 0`, `--max-running 2` and `--kv int8` (PRO 4000) gave no accepted gain. Dense model: the expert proof lines (`512 of 512 a layer`, `0 GiB in RAM`, expert `hit=`) do not print; use `weights: N GiB ... on the card` and `/metrics` `host_weight_bytes 0`. STQ-2.50bpw-Attn3.00 pack 13.306 GB (avg 2.59 bpw) with `--kv nvfp4` on the PRO 4000 loads 1,048,576 context (9,727 MiB VRAM free at ready), scores 60/60 and measures 340.5 tok/s level-1 mean, peak 389.2 at level 4; BF16 KV does not fit the 24 GB card (31.102 GB used)
- **Failures, Muse Glimmer 1.5** - `--draft-vocab none` refused for `museglimmer`: `unknown argument: --draft-vocab (requested --kv int8)` (or `--kv nvfp4`); in `data/flags.toml` `draft-vocab` is limited to `inkling2`, `mistral5`, `qwen4exp`, and `--suffix-draft`, `--prefill` and `--no-capture` are not offered for `museglimmer`. 512-token effort-high replies print `warning: max tokens reached while thinking, no answer (set reasoning_budget_tokens, or start with --reasoning-budget-tokens)`; video is off (`no FFmpeg libraries found`); no WSL2 staging failure occurred (issues 4538/4559 did not occur); 0 out-of-memory or failed request
- **Published** - 300 W Max-Q, 60K context, conversation text: Nano 320.9, Qwen 4 NVFP4 554.8 tok/s
- **Published, Muse Glimmer 1.5** - RTX PRO 6000 at 600 W, NVFP4 pack, `--kv int8`, `--spec 16`: 292 conversation / 1,128 structured / 235 prose tok/s (drafter off 99/97/99); MXFP8 pack 178 / 638 / 127 (off 53/52/53); RTX 5090 400 W: 292 / 999 / 199 (off 91/89/90), total 236-1,545 at 1-64 requests; context not stated
- **Failures** - WSL2 defect (issue 3480, closed by 12-26): the first request failed when experts were partly in RAM on Nano. Exit code 78: a setting was refused. Muse Glimmer 1.5: release archive v0.11.0 decodes 3-8% slower than a CUDA 13.2 source build of the same tag (open issue 4440); STQ concurrent prefill starves decode to 5-11% (open issue 4268); WSL2 DFlash 2 startup `verify: mapped staging allocation failed` on v0.11.0 (open issues 4538/4559, Qwen 4)

### Barbatos

- **Documented, not run here** - every flag and variable, read in the source at commit `5d8c5be`
- **Build** - `cargo build --release -p barbatos-server` with `nvcc` on the path
- **Model file** - no public pack was found. Make one from the BF16 checkpoint with `tools/pack_qwen4_basalt.py`; it needs the module `model_file` of the Basalt tools on `PYTHONPATH` and a built `libqwen4_quant.so`. Whether a public Basalt pack loads is unproven
- **Support check** - `./target/release/barbatos inspect --model $MODEL`

```bash
env $P6 BARBATOS_QWEN4_SLOTS=1 BARBATOS_QWEN4_TIR=0 ./target/release/barbatos serve --model $MODEL \
  --qwen4-dflash2 $DRAFT --spec dflash2 --max-ctx 524288 --bind 127.0.0.1:8080
```

- **Context** - the code refuses more than 524,288 tokens on Qwen 4, so 1,048,576 is not possible: record a fallback result
- **Drafter** - `$DRAFT` is the folder of `RadixArk/Qwen4-35B-A3B-Dflash2`
- **Many agents** - `BARBATOS_QWEN4_SLOTS=$N`, at most 32, or 64 with `BARBATOS_QWEN4_SLOTS64=1`. Each slot has its own full `--max-ctx`. `BARBATOS_QWEN4_PAGED_KV=1` selects paged KV memory
- **Wrong defaults** - context 262,144; 12 slots; `BARBATOS_QWEN4_TIR` on, which lets the server run tools inside a request; 16,384 output tokens when the request gives no limit; port 8012. Above temperature 0 omitted fields get presence penalty 0.5 and frequency penalty 0.05 (with tools 0.15 and 0.03), and an omitted temperature is 0.7 (with tools 0.35): send all three, both penalties as 0. Above 256 output tokens the thinking ends early to keep a quarter of the limit, at most 2,048 tokens, and no switch was found: send a large `max_tokens`. A request without streaming ends after 600 s: `BARBATOS_REQUEST_TIMEOUT_SECS=3600`. DFlash2 drafts for at most 6 requests together; `BARBATOS_QWEN4_WIDE_SPEC_BATCH=1` gives 12, and with `BARBATOS_QWEN4_SPEC16=1` 16
- **Proof** - context, slots and VRAM: `Barbatos Standalone Qwen4 ready: <name> (<N> chat lanes x <context> ctx, ...)`; KV: `KV quant: fp8`; drafting: `Speculative method: dflash2` and the status field `qwen4_dflash2_mean_accept_len`; CUDA graphs: `qwen4_graph_replays`. Placement: no such output found
- **Levers** - one agent: `--spec none` → `dflash2` → `BARBATOS_QWEN4_PLE_VRAM=1` (n-gram table on the card). Many agents: slots → `BARBATOS_QWEN4_WIDE_SPEC_BATCH=1` with `BARBATOS_QWEN4_SPEC16=1` → `kv_quant` `nvfp4` in a `--profile` file
- **Quality** - the pack holds NVFP4 experts, and Q8_0 experts in the last four layers. No score against BF16 was found
- **Published** - Qwen 4 with altered weights ("Obliterated"), PRO 6000, power not stated: 128.5 tok/s at 1; 2,067.1 at 24 with 262,144 context per slot
- **Failures** - `exceeds QSA_MAX_IDX_BLOCKS limit (524288)`: lower `--max-ctx`. `--spec dflash2 requires a DFlash2 drafter`: add `--qwen4-dflash2`

### Project Maya

- **Run here** - 1.1.14, 1.2.19: the setup command, `--drafting auto`, `--parallel 8`, `--tp 1`, `--dspark on`. Other flags: documented, not run here
- **WSL2** - its README excludes WSL2, but it ran here. Missing headers: [Qwen 4 recipe](../models/qwen4-35b-a3b.md)
- **Support check** - `docs/MODELS.md`, then `./maya.sh --check --model <id>`

```bash
./maya.sh --setup --backend cuda --model <id> --context 1048576 --gpus 1 --kv q8 --drafting on \
  --no-vision --download-model --plain --yes --no-start --models-dir <project>/models
./maya.sh --port 8080
```

- **KV format** - `--kv` acts on Nano. Qwen 4 uses `--qwen4moe-kv`, whose default is already q8
- **Many agents** - repeat the setup with `--parallel 8`, the maximum; each slot has its own full context. On Qwen 4 give `--drafting mtp` (the same as `on`), because `auto` turns drafting off above one slot; the setup refuses `mtp+lookup` for this model
- **Measure one slot and eight** - Qwen 4 total 287.71 against 180.62 (drafting off at eight); DeepSeek 74.13 against 144.78
- **Wrong defaults** - without `--setup` changed flags are ignored on an installed configuration. `--drafting measure` can leave drafting off. Without `--context`: 32,768 on Nano and GLM, 65,536 on DeepSeek, 128K on Qwen 4. Thinking ends after 32,768 tokens (8,192 on the GLM build Maya-XS): `"thinking_budget": 0` in the model configuration. The loop guard removes repeated text and can end the answer: `MAYA_LOOP_GUARD=0`. FITQ builds of Qwen 4 convert the 16-bit dense layers to 8 bits: `MAYA_Q4_GPU_DENSE8=0`. Prompt reuse is on in Qwen 4: `MAYA_Q4_NO_REUSE=1` for a cold prefill. On Nano and Qwen 4 an output limit of 40,960 tokens or less ends the thinking early to keep part of it for the answer: send `"answer_reserve": 0`. With `"thinking_budget": 0` Qwen 4 does not do this, and Nano does it at 4,096 tokens or less. On GLM and DeepSeek a limit of 1,024 tokens or less does the same: use a larger limit or `"thinking_budget": 0`. The setup of GLM-5.3-Flash writes `--kv-streaming on`, which keeps the KV in host memory, and on Nano the default `auto` can do the same when experts do not fit: put `"--kv-streaming", "off"` in `"args"` of the model configuration. MTP drafting stops below a probability of 0.5: `--spec-min-p 0`. Omitted sampling fields and an omitted thinking level come from `"sampling"` and `"reasoning_effort"` in the model configuration: send them. Variables go into `"env"` of the model configuration, or `--env NAME=value` at the setup
- **Wrong defaults, DeepSeek** - drafting from copied text is on beside DSpark (`--suffix-draft 3`) and makes repeated text faster: `"--suffix-draft", "0"` in `"args"` of the model configuration. The engine keeps the state of two system prompts for new conversations: `MAYA_DS4_PREFIX_KEEP=0`; it also continues the conversation that it holds, so use new prompts for a cold prefill. Restore points can stop the read of a prompt and make it slower: `MAYA_DS4_RESTORE_POINTS=0`. After each answer the engine writes the routing counts into the pack, and they decide which experts the next start puts on the card: `"--profile-readonly"` in `"args"`. On a layer split the cards compute each step one after the other: `MAYA_DS4_PIPE=1` lets them work at the same time from 4 running requests (`MAYA_DS4_PIPE_MIN`), but not for requests with `ignore_eos`, `logit_bias` or `logprobs`. A new setup removes `--suffix-draft` and `--profile-readonly`: write them again
- **Wrong defaults, GLM** - the KV is INT8: control `MAYA_GLM_KV_INT8=0` or the engine argument `--kv fp16`. Prompt reuse is on: `MAYA_GLM_NO_REUSE=1` for a cold prefill. With one slot and reuse on, the read of a long prompt stops every 16,384 tokens for a checkpoint, which makes it slower: `MAYA_GLM_CKPT_EVERY=0`. The engine has its own loop guard beside `MAYA_LOOP_GUARD`: `MAYA_GLM_LOOP_THINK=0 MAYA_GLM_LOOP_ANSWER=0`. After a finished answer the model can start a second thinking phase: `MAYA_GLM_ROLE_STOP=1` ends the answer there. On one NVIDIA card GLM-5.3-Flash does not draft with MTP: `MAYA_GLM_MTP_DECODE=1`, or `--draft dflash2` at the setup, both for one slot only. On one card the DFlash2 drafter stops its drafts below a confidence of 0.95: `--spec-min-p` changes this limit. Several requests that run together get no drafts: `MAYA_GLM_MULTI_MTP=1` (up to 7 drafts), on several cards also `MAYA_GLM_SPLIT_ROWS=1` (up to 8), on one card also `MAYA_GLM_MTP=1`, which loads the draft block (1.2.19 source); above 4 running requests these drafts stop: `MAYA_GLM_MULTI_MTP_MAX=0`. Repeatable prompt reads cost 2 to 5 % of the prompt speed: `MAYA_GLM_PREFILL_STABLE=0`. The first prompt after a start is slower: `MAYA_GLM_WARM_PROMPT=64`
- **Proof** - `ready: ... context 1048576 tokens`; `/metrics` `cpu_experts` 0; one `KV_ALLOC` line per slot; no line `drafting: off`
- **Levers** - one agent: drafting on or off → all experts on the cards → `--calibrate`. Many agents: `--parallel` with explicit drafting
- **Quality** - no `--fast-prefill`, Turbo or `--experts N`; record `MAYA_LOOP_GUARD`
- **Failures** - `unsupported GNU version`: `--host-compiler g++-12`

### Strata

- **Run here** - 0.1.44.1, 0.2.13: `--family`, `--model`, `--gpu`, `--context`, `--kv`, `--vision off`, `--dspark`, `--parallel 8`. Other flags: documented, not run here
- **Support check** - the README, then `strata launch --plan --family <f> --model <m>`

```bash
strata launch --family <f> --model <pack> --context 1048576 --mtp on --vision off --gpu 1 --port 8080 --no-tui --yes
```

- **DeepSeek** - 0.2.41 runs 1214 only: leave out `--mtp` and `--dspark`, because DSpark is on by default. `--dspark on` was valid in 0.2.13 with 1017
- **Many agents** - `--parallel $N`: DeepSeek up to 8. For Qwen 4 the command help says 16 and the model page 8: read the granted number in `INFO batch_slots=N`. Each slot has its own KV memory, which is mapped on demand for `.strata` files. Nano is fixed at one request: record the limit
- **Wrong defaults** - context 131,072 on Nano; one request on Nano and DeepSeek, but a number fitted to the card on Qwen 4, so give `--parallel 1` for one agent; saved settings of an earlier start. From 1,024 output tokens the thinking ends early to keep a quarter for the answer: `"answer_room": false` in the run config of the model, not in the request. `max_tokens` is shortened to the free context: `--no-fit-max-tokens`. The Compact, Balanced and Ultra builds of Qwen 4 use a 4-bit n-gram table when host memory is short: `--ple q8`; the kquants builds and GSQ-RCO-IQ3_S: `--ple bf16`. On `.strata` packs of Nano `--kv` has no effect: read the KV format in the start log. On Qwen 4 the KV is INT8 when `--kv` is absent: give `--kv int8`, control `--kv fp16`. On `.strata` packs of Nano a request above temperature 0 is not drafted: `NCX_SPEC_SAMPLED=1`. With the MTP drafter of Qwen 4 set `--mtp-window` (default 32,768) to 0. Engine options such as `--mtp-window`, `--suffix-draft` and `--prompt-cache` go into `user_args` of the run config
- **Proof** - `INFO ... vram_experts=A/B ... mtp=1` with A equal to B; `READY 1048576`; slots: `INFO batch_slots=N` on Qwen 4, `live.slots` in `/metrics`. The KV pool grows later: only a long prompt proves the context
- **Levers** - one agent: drafting → all experts on the card. Many agents: `--parallel` → smaller KV
- **Quality** - never use `--speed faster`, which removes an expert. Prefill uses 8-bit activations; control: `STRATA_PF_GEMM_W8A8=0`
- **Failures** - WSL2 pins about 1 GB: keep every expert on the card. CUDA 13.2.0 and 13.2.1 compile sm_120 code wrongly
- **Published, Muse Glimmer 1.5** - not found (README lists GGUF builds, DFlash-2 1.53 GiB and vision 1.91 GiB sidecars; no speed table)

### NInfer

- **Documented, not run here** - every flag. The "NInfer 2026-12-03.2" of the 1017 recipe is NInfer-all
- **Build** - source, preset `rtx5090-release`, CUDA 13.4
- **Support check** - the model table of the README
- **One agent** - `env $P6 ninfer-serve $MODEL --max-context 1048576 --kv-dtype fp8 --spec dflash2 --draft-tokens 7 --proposal-head full --max-pending-requests 64 --pending-timeout 3600`
- **Many agents** - add `--max-concurrency $N --context-capacity auto`. `--max-context` is per request; `auto` makes one memory pool that all slots share
- **Wrong defaults** - context 8,192, one request, no drafting; 16 waiting requests for at most 30 s. The n-gram table can go to host memory or disk: `--ple-placement device`. `top_k` is at most 20, and 0 also means 20: record it. On Qwen 4 with thinking off, omitted fields get presence penalty 1.5, temperature 0.7 and `top_p` 0.80: send them. The output limit is 8,192 tokens: send `max_tokens`
- **Proof** - the start log prints every value with its source; `draft_n_accepted` in `timings`. Placement: `expert_host_bytes` 0 and `ple.placement` in `resources` of `/monitor/info`
- **Levers** - DFlash2 → KV format; many agents: concurrency first. `--spec-length-policy fixed` against the default `adaptive`
- **Quality** - experts use 4-bit activations

### NInfer-all

- **Run here** - 2026-12-03.2 and 2026-12-15.1 with DeepSeek: `--max-context`, `--max-concurrency`, `--expert-residency`, `--expert-host-mib`, `--spec dspark`, `--draft-tokens`, `--draft-experts`, `--cuda-graph`, `--kv-capacity`, `--tensor-parallel`. 2026-12-24.5 with Nano: `--kv-page-budget`, `--kv-dtype fp8`, `--spec mtp`, `--lookup-ngram`, `--thinking-answer-reserve`; start script in [Mistral 5 Nano](../models/mistral-5-nano.md). 2026-12-26.16+f52abfe with Muse Glimmer 1.5: `--kv-dtype fp16`, `--spec dflash2`, `--draft-tokens` 7 and 15, `--lookup-ngram` 4, 8 and 16, `--prefill-chunk 4096`, `--no-cuda-graph`, `--no-prefix-reuse`, `--kv-page-budget 53924`, `--default-reasoning-effort high`, `--chat-template` with `--no-preserve-thinking`; start script in the Muse Glimmer recipe. Other flags: documented, not run here
- **Version** - Nano needs 2026-12-18.10 or later; `vendor/` holds only 2026-12-15.1
- **Support check** - `./download-model.sh --list`, then a start with `--memory-plan`

```bash
env $P6 ninfer-serve $MODEL --max-context 1048576 --max-concurrency 1 --expert-residency device \
  --max-pending-requests 64 --pending-timeout-ms 3600000 \
  --request-log-jsonl logs/ninfer-requests.jsonl --host 127.0.0.1 --port 8080
```

- **Drafting** - DeepSeek and Qwen 4 add `--ngram-table <file>`; DeepSeek also adds `--spec dspark --draft-experts 0`. On Nano with one slot leave `--spec` out: the engine selects two drafts and a lookup. With two slots give `--spec mtp --draft-tokens 2`, because the engine does not draft there by default
- **Many agents** - `--max-concurrency $N`. Each slot reserves the full context, also with `--kv-capacity`; `--kv-page-budget <MiB>` makes one shared pool; on Nano leave it out, see Wrong defaults. Seven slots of 1,048,576 fit with Nano. Leave DSpark out: it decodes one request at a time in at most 8 slots
- **Wrong defaults** - context 8,192, one request, 16 waiting requests. CUDA graphs are off on WSL2 with experts in host memory: `--cuda-graph` gave +84 % here. On Nano two or more slots do not draft without `--spec`: 2 agents got 137.6 to 185.9 tok/s in total with 7 slots, and 310.1 with 2 slots and `--spec mtp --draft-tokens 2`. 32 slots with `--kv-page-budget 26240` gave one agent 75.3 tok/s, 7 slots without the pool 154.5: use fewer slots and no pool. `--thinking-answer-reserve` keeps 512 tokens for the answer: set it to 0. With `--spec`, `--ngram-draft-tokens` is 15 and copies repeated text: set it to 0, or use new prompts. Above 8 slots an answer that the pool cannot extend ends with `length`: `--no-kv-lease-growth`, and count the finish reasons. With experts in host memory only 32,768 positions of the Qwen 4 KV stay on the card: `--kv-resident all`. On WSL2 the host memory for experts is an estimate: give `--expert-host-mib`
- **Proof** - `CUDA graphs ready`, `every expert on the GPU`, `n_ctx` in `/slots`, `accepted_tokens` in the request log, `n_busy_slots_per_decode` close to the level, `requests_deferred` 0
- **Levers, one agent** - experts on the card → CUDA graphs → drafting → depth (best: 5 with experts on the card, 3 in host memory) → `--draft-experts 0` (+3.8 %) → with host experts, warm-up at levels 4 and 8 (+31.9 %). `--prefill-chunk` (default 1,024): 4096 for Qwen 4 with every expert on one card, 2048 for DeepSeek
- **Levers, many agents** - `--max-concurrency` → drafting off → `--kv-page-budget`. On Nano: 2 slots with two drafts; more slots gave less in total at 2 agents, because only slots 0 and 1 have CUDA graphs; `--lookup-ngram 8` gave no gain
- **Quality** - keep `--expert-route-bias`, `--expert-tail-skip`, `--experts-per-token` off. NVFP4 weights run with 4-bit activations, and prefill uses integer activations; control: `--nvfp4-w4a16 --no-prefill-a8`
- **Published** - Nano, PRO 6000: 300.0 tok/s at 1 with two drafts (600 W); in another test 167.9 / 275.1 / 403.7 / 564.6 at 1 / 2 / 4 / 8 (power not stated)
- **Muse Glimmer 1.5** - supported; needs 2026-12-19.6 or later; `WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all` revision `a777cced`, `Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer` 19.305 GB (17.98 GiB, text + vision + DFlash2); also IQ3_XXS 16.247 GB, IQ2_S 15.425 GB, IQ2_XS 14.609 GB; guide https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html; `--spec dflash2` 1-15 drafts, `--lookup-ngram N`, `--kv-dtype` F16 default or int8/sk4v4/rk2v4-e8 etc; one slot drafts 7 + lookup 8, 2-8 slots 4 drafts; `--max-concurrency` to 64; docs note for GGUF IQ3_XXS that under Windows/WSL2 `--embedding-residency auto` keeps the BF16 table on the GPU (`host` moves it)
- **Muse Glimmer 1.5 ran here** - 2026-12-26.16+f52abfe with WaveCut NVFP4 `.ninfer`: `--kv-dtype fp16 --spec dflash2 --draft-tokens 15` gives 644.8 tok/s level-1 mean on the PRO 6000 and 594.2 on the PRO 5000; draft 7 is the coding winner (38.83 s mean e2e, 8 of 8 agent runs); `--draft-tokens 3` loses (242.93 against 419.41 control), `--lookup-ngram 8` gains +50.46 but the combination `--draft-tokens 15 --lookup-ngram 8` is 498.17 against draft-15 alone 644.29; `--kv-dtype int8` 404.51 and `--prefill-chunk 4096` 404.62 against 419.41 control; coding: prefix cache off, lookup 4/8/16, `--prefill-chunk 4096`, `--kv-dtype int8` and `--no-cuda-graph` all lose. 32 slots must run drafting off (`--spec none --kv-page-budget 53924`, one shared pool 1,048,832 tokens): level 32 1,495.8 tok/s total at 46.9 per agent (below the 50 floor), highest passing level 16 1,007.0 total / 63.1 per agent. `--kv-dtype fp16` is the listed F16 value (generic default `bf16`); `--embedding-residency` default `auto` keeps the BF16 token table on the GPU on WSL2 (`device`). `/monitor/info` returns the Web UI HTML in this build; use `/stats` and `/v1/load`; `/stats` has no `requests_deferred` field. First PRO 5000 NInfer-all start was ready after 3 m 34 s (213,994 ms) because the cached `nvidia-rtx-pro-5000-72gb-blackwell-sm120` route profile was ignored and calibrated on that start (card 80.2 C at ready); the second start took 5,637 ms
- **Muse Glimmer 1.5 strip finding** - the artifact's embedded template (byte-identical to the model template) has no `preserve_thinking` variable, so native `--preserve-thinking` alone does not strip earlier thinking (earlier-thinking fixture 211 tokens against 184 without; explicit request `"preserve_thinking": false` still 211). The campaign template `configs/muse-glimmer-chat-template.jinja` with `--no-preserve-thinking` strips it (earlier 184 against 184; active tool loop keeps 30 tokens, 780 against 750); `--default-reasoning-effort high` sets `Reasoning strength: 256.`; no parser flags are needed (built-in Muse Glimmer parser)
- **Failures, Muse Glimmer 1.5** - `--spec dflash2` refused above 8 slots: `ninfer-serve: a block drafter runs at most 8 requests at once. Use --max-concurrency 8 or less, --spec mtp or --spec none`; `--ngram-draft-tokens` not available: start log `Muse Glimmer drafts with its drafter and context lookup (--lookup-ngram); n-gram copy proposals (--ngram-draft-tokens) are not available for it`; 512-token effort-high replies end at the cap with thinking only (`output_limit`); `/metrics` exposes `llamacpp:*` counters, so `qbench_agent.py` records 0 requests and 0 tokens for NInfer; no server error, out-of-memory or failed request in the campaign
- **Published, Muse Glimmer 1.5** - RTX PRO 6000 Server 600 W, 65,536 context, 128 new tokens, F16 KV, NVFP4: 4,097 input: 0.38 s first token, 104.9 tok/s without drafts, 239.5 with 7 drafts + lookup 8; 64,000: 6.9 s, 97.1 / 252.2; RTX 5090 600 W: 117.2 / 280.7
- **Stop** - Ctrl+C twice within 5 seconds; one Ctrl+C does not stop the server
- **Failures** - HTTP 429 `server overloaded`: raise the pending limit. `--spec dspark verifies 1 to 5 drafts a round`: 5 is the maximum. Two cards with CUDA graphs stopped in expert delivery with HTTP 503: record it, do not repeat it. `expert delivery needs N MiB`: fewer slots or a smaller build

### NInferno

- **Documented, not run here** - every flag. It is derived from NInfer, with its own kernel routes
- **Install** - the signed installer `tools/release/install.sh`, or a source build with CUDA 12.8, 13.2 or 13.4 and `-DCMAKE_CUDA_ARCHITECTURES=120a`
- **Nano** - beta.3 does not support it. The code on `master` is not released
- **Support check** - `env $P6 ninferno-serve <model> --quant <q> --max-context 1048576 --plan --no-load`

```bash
env $P6 ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-Q4_K_M --device 0 --max-context 1048576 --max-concurrency 1 \
  --host-table device --request-log-jsonl logs/ninferno.jsonl --port 8080
```

- **Many agents** - `--max-concurrency $N --kv-capacity auto --max-pending-requests 64`, 8 slots at most: record the limit. `--max-context` is per request; all slots share one KV pool. When the pool is short, the request admitted last pauses
- **Wrong defaults** - one request; context fitted to the free memory; 16 waiting requests; the n-gram table can go to host memory; thinking ends at three quarters of the output limit unless `--no-answer-room` or a thinking budget is given. An explicit `--spec` leaves out the measured load table: give `--spec-load` with it. `--ngram-draft-tokens auto` can add 15 copied tokens per round beside MTP: set it to 0, or use new prompts. Prompts are not read together: `--concurrent-prefill`. `--kv-capacity auto` can shrink the pool to one full context: read `plan | rung k of N`, or give the number
- **Proof** - context and pool: start lines `plan | rung k of N`, `context |`, `capacity |`; drafting: `speculation | serves <config>` and `accepted_tokens` in the request log; slots: running and deferred requests in `/metrics` (`llamacpp:*`). Placement: this release has no expert offload; for the n-gram table no such output was found
- **Levers** - one agent: `--spec auto` → `--spec mtp --draft-tokens 3 --lm-head-draft` → `--spec dflash2` → `--kv-dtype`. Many agents: `--max-concurrency` → `--spec-load` → `--kv-dtype`
- **Quality** - control: `--activations exact --kv-dtype bf16`. KV is INT8 on Qwen 4. `--activations fast`, which the engine normally selects when the flag is absent, lowers activations to 8 bits, on NVFP4 to 4
- **Published** - Qwen 4, RTX 5090 575 W, 32K context, MTP 3, at 1 / 4 / 8: UD-IQ3_XXS 535 / 1,039 / 1,328 tok/s, UD-Q4_K_M 505 / 992 / 1,235
- **Published, Muse Glimmer 1.5** - no 1.5 speed found (main onboarding 12-20, issue 1617; open tracker 1633). The 12-07/08 measurements are Muse Glimmer 30B (1.0) on RTX 5090, UD-Q4_K_XL, DFlash x7: 215 tok/s C=1, 762 at C=8, 213 decode at 24K
- **Failures** - HTTP 429 `server_overloaded`: raise `--max-pending-requests`. HTTP 503 `request_queue_timeout`: raise `--pending-timeout-ms`. `--spec auto` can turn drafting off when the pool is short: read the `speculation |` line

### Flare

- **Run here** - 0.7.11 with Nano on the PRO 6000: `--publisher-keys`, `--dangerously-approve-key`, `--dangerously-accept-publisher`, `--verify-weights`, `--deployment gb202-tp1`, `--max-concurrency` 1 and 32, both policies of this section, `--kv-cache-limit memory`, `--kv-cache-extend off`, `--no-advertise`; start script in [Mistral 5 Nano](../models/mistral-5-nano.md). 0.7.11 with Muse Glimmer 1.5 on the PRO 6000: EXL3 6.0 bpw export, `--publisher-keys` (local development key), `--dangerously-approve-key`, `--dangerously-accept-publisher`, `--verify-weights`, `--deployment gb202-tp1`, `--gpus 0`, `--max-concurrency` 1 and 32, `--scheduler-policy` `interactive` and `throughput`, `--kv-cache-limit memory`, `--kv-cache-extend off`, `--no-advertise`; start script in the Muse Glimmer recipe. Other flags and models: documented, not run here
- **WSL2** - without help 0.7.11 stops at the start with `host CUDA address collision at 0xc0000000000`, 2 of 2 starts. The library `flare-va-guard.so` of the [Nano recipe](../models/mistral-5-nano.md) refuses one guard page, and 4 of 4 starts worked with it. No request hung and error 999 did not appear. The library does not change the booking library
- **Booking** - the start script of the recipe passes no hub token, approved by the Star Colonel on 2026-12-25. The booking library stays loaded and does not ask the hub about the card. Book the card through the hub before the start; never bypass the booking check
- **Trust** - a package holds executable kernels signed by its publisher. The Star Colonel approves each publisher
- **Hyperflare name, and the Muse Glimmer 1.5 package** - the engine's README names it NVIDIA Hyperflare (`NVIDIA/hyperflare-inference`); the CLI is `flare`. `aktor-lab/Muse-Glimmer-1.5-30B-Hyperflare` is a recipe and installer that quantises to EXL3 and starts `flare run`, so by the row rule it has no row. The official recipe is `hyperflare_recipes/recipes/muse_glimmer` in `local-inference-lab/hyperflare-recipes` (page `docs/models/gemma4-and-muse.md`, checked 12-26)
- **Muse Glimmer 1.5** - supported. Official NVFP4 recipe: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` revision `10be8b0a` (17.430 GB; 16.2 GiB stored, 19.8 GiB resident with vision, DFlash2, BF16 embeddings) + `-NVFP4-assistant` revision `29586efd` (1.870 GB; 5-layer W4A16_NVFP4 DFlash2, defaults 7 draft tokens up to 15); qualified TP1 on SM120 with FP8 KV, vision and DFlash2 on exported cores via `flare run --verify-weights`; context 1,048,576; concurrency 4 up to 32; `--kv-cache-dtype {fp8,bf16}`; `--language-model-only` (not served through `flare run`); `ignition export MODEL --gpus 0`, then `flare run <EXPORTED_CORE_DIR> --gpus 0`. EXL3 path `aktor-lab/Muse-Glimmer-1.5-30B-Hyperflare`: EXL3 4.0 bpw `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw` revision `6c8e10a5` (17.863 GB) + assistant EXL3 4.0 bpw mixed `8412b274` (1.708 GB) or QAT NVFP4 assistant (1.870 GB); pins `NVIDIA/hyperflare-inference` `fa06ae29d6d5f3a83ad32d6aba53ee91f3bfc5da` and `aktor-lab/hyperflare-recipes` `e9ca40c4`; auto profile for RTX PRO 6000 is 4.0 bpw, 1M context, concurrency 16; `--speculative-graph-budget 16 --kv-cache-dtype fp8`; plain mode `--no-mtp`
- **Muse Glimmer 1.5 ran here (EXL3 6.0 bpw)** - `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-6.0bpw` + QAT NVFP4 assistant (`-NVFP4-assistant` copied into `assistant/`), exported by `ignition export ... --mtp-draft-tokens 15 --no-mtp-adaptive-verification --speculative-graph-budget 16 --kv-cache-dtype fp8 --max-concurrency 32` from `hyperflare-recipes` `e9ca40c4`. The exported core fixes context at 262,144: `ignition export` has no `--context` option, the recipe declares `context=262144`, and `flare run 0.7.11` has no context flag; 1,048,576, 786,432, 655,360 and 524,288 are not selectable, so 1,048,576 was refused (`ignition export: error: unrecognized arguments: --context 1048576`) and the reading is a fallback result. Loaded 262,144 with fp8 KV in the core, 23.7 GiB GPU and 0.0 GiB host: 438.3 tok/s one-agent level-1 mean; 32 slots highest passing level 4 1,195.4 total / 299.9 per agent; quality 60/60; coding 50.0 s. Sampling is fixed temperature 1.0, top_p 0.95, top_k 64, min_p 0.0: every temperature-0 request is clamped and `flare_sampling_parameter_clamped_total` rises 1 per request. The core's concurrency ceiling is captured: a 16-concurrency core refuses `--max-concurrency 32` (`Error: runtime concurrency must be 1 through the captured maximum 16`), so the core was re-exported at 32. Core placed with `cp -a` (`ignition convert <cache_entry> --output ...` refuses `error: core is already in directory form`); export environment pinned `flashinfer-python` to `local-inference-lab/flashinfer@98971d932b0a` with `ulimit -l 8192`, `CUDA_HOME`/`LIBRARY_PATH`/`CPATH` and `uv run --no-sync`
- **Failures, Muse Glimmer 1.5** - `ignition export: error: unrecognized arguments: --context 1048576`; `error: preparation failed: RuntimeError: b12x.loader native build failed: /usr/bin/ld: cannot find -lcuda` (set `CUDA_HOME`, `LIBRARY_PATH`, `CPATH`); `error: preparation failed: RuntimeError: io_uring bounce support is unavailable: install liburing development headers and pkg-config` (`ulimit -l 8192`); `error: preparation failed: RuntimeError: failed to prepare compiled forward prefill2048` and `prefill4096` with `torch._dynamo.exc.UserError: Could not extract specialized integer from data-dependent expression u32` (fixed by pinning flashinfer and `uv run --no-sync`); `--no-compile`: `error: preparation failed: ValueError: mutable buffers k_cache and v_cache must not overlap`; `Error: runtime concurrency must be 1 through the captured maximum 16`; `ignition convert`: `error: core is already in directory form`. The core reports image input unavailable (text only)
- **Published, Muse Glimmer 1.5** - RTX PRO 6000 Blackwell 96 GB, power limit not stated, EXL3 4.0 bpw + DFlash-2 QAT W4A16_NVFP4 (15 drafts), 5-domain prompts: 284.65 tok/s one agent (KV 32K); 274.60 tok/s one agent and 961.52 tok/s total at 16 agents (KV pool 75.38 GiB); plain `--no-mtp` 75.41 tok/s one agent (`kv_pair` live) and 83.38 tok/s (`e55a84a0`). No published speed of the official NVFP4 recipe was found
- **Failures** - open WSL2 issue 1501 (12-26): `va_guard` bookend host-VMM reservations under WSL2 give `host CUDA address collision`; no WSL2 statement in the recipes. No open issue on 12-26 names Muse Glimmer
- **Support check** - `env $P6 flare models search <name> --gpus 0`

```bash
env $P6 flare run <package> --revision <rev> --filename model.safetensors --deployment gb202-tp1 --gpus 0 \
  --max-concurrency 1 --kv-cache-limit memory --kv-cache-extend off --scheduler-policy interactive --no-advertise --host 127.0.0.1 --port 8080
```

- **Context** - fixed by the package, 1,048,576 for Nano; there is no context flag
- **Local package** - give the path of `model.safetensors` and `--publisher-keys <publisher.json>`: without this file the start is refused. The first start without a terminal also needs `--dangerously-approve-key <fingerprint> --dangerously-accept-publisher <namespace>`, only after the approval of the publisher. Leave out `--revision`, `--filename` and `--cache-dir`: they are refused. Weights are checked only with `--verify-weights`
- **Many agents** - `--max-concurrency $N --scheduler-policy throughput`, at most 32; one shared pool
- **Wrong defaults** - without `--max-concurrency` it lowers the number of requests. KV can go to host memory: `--kv-cache-extend off` in the launch prevents this. `--embedding-table-storage auto` can read the n-gram table from the disk: `ram`. Temperature 0 can be raised to the package minimum: read `flare.sampling_ranges` in `/v1/models`; the Nano package fixes temperature 1.0, `top_p` 1.0 and `min_p` 0.005, and answers a request with temperature 0 at 1.0 without a notice. `flare_sampling_parameter_clamped_total` counts these requests. Compare it with the best other engine at 1.0, by the rule **Fixed temperature** of the benchmarking plan. 0.7.11 does not update itself, `main` does: on a later version set `[updates] auto = false` in `~/.config/flare/config.toml`
- **Proof** - `/metrics`: `flare_speculative_drafts_total` rises (`flare_speculative_draft_tokens` is only the setting), `flare_host_kv_pages` 0, `flare_preemptions_total` 0; context in `/v1/models`; no `-pool` in the deployment name. Slots: `flare_active_requests` equal to the level and `flare_pending_requests` 0 during a run
- **Levers** - one agent: package → `--mtp-draft-tokens` → policy. Many agents: `--max-concurrency` → drafting → policy
- **Quality** - set by the package; read its card
- **Measured here** - Nano, PRO 6000, temperature 1.0, server with 32 requests: 187.9 / 540.6 / 1,210.4 / 1,877.9 tok/s total at 1 / 4 / 16 / 32 agents. With 16 agents over 19 rounds 1,211.7 in total and 78.1 each: the winner for several agents
- **Published** - Nano, 300 W Max-Q: 196.4 / 559.8 / 1,198.0 / 1,464.1 tok/s at 1 / 4 / 16 / 32

### Seppia

- **Documented, not run here** - every flag. Licence: free for personal use and below USD 1M revenue
- **Support check** - the model table of the README, then `env $P6 seppia plan $MODEL`
- **One agent** - `env $P6 seppia serve $MODEL --drafter mtp --quant dense=mxfp8,kv=int8 --ctx 1048576`
- **Many agents** - add `--max-batch $N --multi-slot-spec on`; all slots share one pool of `--ctx` tokens
- **Wrong defaults** - context 65,536; `--ctx auto` stops at 512,000; loop guard on (`--thinking-loop-guard off`); 512 tokens are kept for the answer when the request has no thinking budget (`--thinking-answer-reserve 0`); `--max-batch auto` gives up to 64 slots, so give `--max-batch 1` for one agent; experts that do not fit go to host memory (`--moe-host-budget off`); vision is loaded from 30 GiB of VRAM (`--no-vision`); without `--quant` the engine selects FP8 for the dense layers and the KV
- **Proof** - `--strict-fastpath on` stops on a slow fallback; `seppia doctor`; `/metrics`. Placement, context, slots and draft acceptance: no such output found
- **Levers** - one agent: drafter → KV format → `--draft-tokens`. Many agents: `--max-batch` → `--multi-slot-spec`
- **Quality** - control: `--quant dense=bf16,kv=bf16`; keep `--lm-head-q6` off
- **Published, Muse Glimmer 1.5** - RTX PRO 6000, NVFP4, 140,000 context, hybrid drafter, power not stated: 317.4 tok/s solo, 344.3 at C=4, 475.3 at C=8, prefill 10,392 tok/s, VRAM 27.0 GiB, quality 64.2%

### lunatic-local

- **Documented, not run here** - every flag, read at tag `v0.7.1`
- **Support check** - `lunatic-local catalog`, then `lunatic-local info $MODEL --ctx 1048576`
- **Muse Glimmer 1.5** - supported on CUDA: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (17,430,148,363 B) and `-NVFP4-assistant` (1,870,271,176 B) import directly to `.lunatic-glimmer-v1.{gguf,qsc}` and `.lunatic-glimmer-dflash2-v1.{gguf,qsc}`; GGUF from `unsloth/Muse-Glimmer-1.5-30B-GGUF` (UD-IQ2_M 12,251,578,656 B to Q8_0 29,612,982,336 B) and `meta-models/Muse-Glimmer-1.5-30B-GGUF` (INT4-Q4_K 15,686,273,440 B); 50-layer `muse_glimmer_vision` tower; DFlash-2 tree
- **Published, Muse Glimmer** - DGX Spark GB10 (128 GB UMA, sm_121a), power not stated, HF NVFP4 + NVFP4 DFlash-2: 32,768 context, C=1 greedy 32-node tree 99.5 to 104.5 tok/s, plain 14.77 tok/s; 1,048,576 context 99.8 to 104.6 tok/s; C=64 1,436 to 1,450 tok/s E2E (code), 817 to 877 prose; BurstEdit 580.4 tok/s. 2x / 4x RTX 3090 Q8_0: 256 / 309 tok/s. No sm_120 speed found
- **Version** - `main` of 12-26 has a CUDA Glimmer fix (`470a364`) for NVFP4 drafter tensor scales; v0.7.1 is the release
- **One agent** - `env $P6 lunatic-local serve $MODEL --draft $DRAFT --ctx 1048576 --moe-stream off --port 8080`
- **Many agents** - add `--slots $N`; `--ctx` is per slot, and each slot has its own KV memory. When the free VRAM is too small, the engine lowers the context of every slot: read `max_model_len`, then use fewer slots. Nano is fixed at one slot: record the limit
- **Wrong defaults** - on Qwen 4 without `--draft` the engine uses the MTP drafter of the checkpoint or a DFlash2 folder that it finds beside the model: give `--draft`, and `--no-draft` for the run without drafting; context 2,048 for GGUF and 32,768 for a folder; one slot. A number that the program cannot read becomes the default without a message: write digits only and read `max_model_len`. On Nano leave `--draft` out: the drafter is in the checkpoint and on by default. `--moe-stream auto` can read experts from disk
- **Proof** - context: `max_model_len` in `/v1/models`; `perf_qwen4_cuda --verify-parity`, on Nano `perf_nemochonk --verify-parity`. Placement, slots and draft acceptance: no such output found
- **Levers** - one agent: drafter → weight format. Many agents: `--slots` → drafter
- **Quality** - the KV format can change above 131,072 tokens: record it. A folder runs with MXFP8 dense layers and FP8 KV; control: `--bf16 --kv-bf16`, which on Qwen 4 leaves the routed experts in 4 or 8 bits

### Eke Hive

- **Run here** - commit 42696b1 with Nano on the PRO 6000, started natively without a container: `--max-ctx 1048576`, `--max-batch` 1, 6 and 8, `HIVE_ML5_TRUNK_MXFP8=2`, `HIVE_ML5_LM_HEAD_INT8=1`, `HIVE_ML5_DRAFT_HEAD_Q4=1`, `HIVE_ML5_MTP_BATCH_ROWS`, `HIVE_MTP_FIXED_K`, `HIVE_MTP_BATCH_FULL`; start script in [Mistral 5 Nano](../models/mistral-5-nano.md). `HIVE_MTP_BATCH_FULL=1` with `HIVE_MTP_FIXED_K=3` and `HIVE_ML5_MTP_BATCH_K=2` gave wrong answers with several agents: 50 and 45 of 60. `HIVE_ML5_MTP_BATCH_ROWS=32` gave 3.4 % more at 5 agents, inside the spread; `HIVE_MTP_FIXED_K=3` gave no gain with one agent. The start below is the form that ran. Other flags and models: documented, not run here
- **Build** - `cmake -S engine -B engine/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build engine/build -j` with CUDA 13.0 and GCC 13. The server needs Python 3.10 with `requirements.txt` and CPU torch
- **Host memory** - Nano 51 to 72 GiB, GLM about 385 GB, DeepSeek about 480 GB, or 295 GB with `HIVE_ENGRAM_SSD=1`. The memory is pinned and needs an unlimited `memlock`; the publisher does not test WSL2, and Nano ran here on it
- **Support check** - `HIVE_MODEL=ml5-nano HIVE_CKPT=$MODEL HIVE_DRY_RUN=1 scripts/hive-start.sh` prints the settings without Docker and GPU
- **One agent, Nano** - from the repository root; `$RUN` is a writable folder with a short path, because the socket name must stay below 108 characters

```bash
set -a; . config/ml5.env
HIVE_MAX_BATCH=1 HIVE_ML5_TRUNK_MXFP8=2 HIVE_ML5_LM_HEAD_INT8=1 HIVE_ML5_DRAFT_HEAD_Q4=1 HIVE_HANJA_FILTER_DEFAULT=0
set +a
unset HIVE_ML5_TOKEN_MASK HIVE_ML5_TOKEN_CTX HIVE_ML5_TOKEN_MASK_KOR HIVE_ML5_TOKEN_MASK_GLUE HIVE_ML5_TOKEN_MASK_ENG
env $P6 engine/build/hived_ml5 --ckpt $MODEL --sock $RUN/hive.sock --cache-state "" --cpu-threads 16 \
  --max-ctx 1048576 --max-chunk 4096 --max-batch 1 --host-session-mb 65536 &
CUDA_VISIBLE_DEVICES= python3 server/hive_server.py --ckpt $MODEL --sock $RUN/hive.sock --host 127.0.0.1 --port 8435
```

- **Other models** - the `.env` file of the model in `config/` with its daemon: `hived_qwen` for Qwen 4, `hived` for DeepSeek, `hived_glm` for GLM
- **Many agents** - `HIVE_MAX_BATCH=$N` and `--max-batch $N`, at most 8 on Nano: the code lowers a larger value to 8 and further requests wait. Record the limit. Context is per request; all sessions share one KV pool in VRAM, and idle sessions move to host memory
- **Wrong defaults** - dense layers in BF16 (`HIVE_ML5_TRUNK_MXFP8=0`); `HIVE_HANJA_FILTER_DEFAULT=1` changes token probabilities; the profile `ml5-nano` lowers the context to 131,072; paths in `ml5.env` are container paths; the prefix cache is on: send `POST /flush_cache` between runs; the reasoning effort `none` still thinks, the request log shows effort low. DeepSeek and GLM start with 262,144 context: `--max-ctx 1048576`. The token filter is also on for Qwen 4: `HIVE_HANJA_FILTER_DEFAULT=0`, and unset `HIVE_QWEN_TOKEN_MASK`, `HIVE_QWEN_TOKEN_CTX` and the `HIVE_QWEN_TOKEN_MASK_` variables. `HIVE_QWEN_DRAFT_VOCAB` is a container path: use `config/qwen4-draft-vocab-32k.bin` of the repository. `HIVE_SUFFIX_DRAFT_SAMPLED=1` makes repeated text faster on Nano and Qwen 4: set it to 0, or use new prompts
- **Proof** - context and drafting: `[ml5] runtime: ... ctx 1048576 | mtp on (k=7, batch_k=3, batch_rows=<n>)`; slots: `batch_rows` in the response field `hive`, the number of requests that run together; placement: `[hived] cache fit: <n> slots`, 14,848 is every Nano expert, and `decode_cpu` 0 in the response field `hive`; acceptance: `mtp_accepted` in the same field
- **Levers** - one agent: `HIVE_ML5_TRUNK_MXFP8=2` with the INT8 head → `HIVE_ML5_MTP_K`. Many agents: `--max-batch` → `HIVE_ML5_MTP_BATCH_K`
- **Quality** - control: `HIVE_ML5_TRUNK_MXFP8=0 HIVE_ML5_LM_HEAD_INT8=0`. On DeepSeek and GLM `HIVE_CACHE_PRIOR` is on and changes the choice of experts. `HIVE_DECODE_DEFER=1` (DeepSeek) and `HIVE_GLM_DEFER=1` add some CPU experts one layer later; control: set it to 0 together with `HIVE_CACHE_PRIOR=0`. On DeepSeek `scripts/hive-start.sh` passes the approximation `--decoder-replay` in `HIVE_DAEMON_ARGS`: remove it for the control. Dense layers in 8 bits on Qwen 4: `HIVE_QWEN_DENSE8` and `HIVE_QWEN_DENSE8_HEAD`, control: set them to 0. KV in FP8 on GLM: `HIVE_GLM_KV_FP8`, control: 0 gives BF16
- **Published** - Nano, PRO 6000 at 350 W: 295.3 / 420.0 / 596.6 / 820.9 tok/s at 1 / 2 / 4 / 8; no 300 W value. At 300 W and 1 / 4 / 8: DeepSeek 82.9 / 115.8 / 157.9, GLM 69.4 / 102.5 / 129.3
- **Published, Muse Glimmer 1.5** - RTX PRO 6000 96 GB, 450 W, 262,144 context, vision on, DFlash-2: c1 195.6 tok/s (per-stream 206.5, code 317.6-321.7), c4 509.4 / 152.1, c8 874.9 / 126.9; 350 W c1 172.7; 37.1 GB VRAM
- **Failures** - `free VRAM ... < needed`: free the card

### siphon-engine

- **Documented, not run here** - every flag, read in v0.3.0
- **Version** - use v0.3.0 for Nano. `main` of 2026-12-24 removed the Nano engine, and no drafting for Nano was found there. Muse Glimmer 1.5 is on `main` only (v0.3.0 tag predates it): commit `c7fa3cd1` 12-26; `siphon serve .../Muse-Glimmer-1.5-30B-NVFP4 --drafter .../Muse-Glimmer-1.5-30B-NVFP4-assistant --kv nvfp4 --context 1048576 --streams 4 --vision`; published RTX 5090 `sm_120a`: 97.2 plain, 406-576 DFlash-2, 723 at B=8, 10,105 prefill at 4K, 1M-3.5M context
- **Install** - release archive `siphon-v0.3.0-x86_64-unknown-linux-gnu.tar.gz` (prebuilt executable code), or `pixi run cargo build --release -p siphon-cli`
- **Support check** - `siphon inspect $MODEL`; for Qwen 4 also `siphon plan $MODEL` with the launch flags
- **One agent, Nano** - `env $P6 siphon serve $MODEL --weights fp8 --context 1048576 --queue 64 --default-reasoning-effort high --port 8000`
- **One agent, Qwen 4** - `env $P6 siphon serve $MODEL --weights nvfp4 --lm-head nvfp4 --kv fp8 --gdn-state fp16 --streams 1 --context 1048576 --queue 64 --default-reasoning-effort high --port 8000`
- **Many agents** - Qwen 4: `--streams $N`, at most 128; `--context` is the maximum per stream, and all streams share one KV pool (without CUDA VMM support each stream reserves its own); `--kv fp8-host` puts it in host memory. Nano is fixed at one slot: record the limit
- **Wrong defaults** - context 65,536 on Nano; one stream; 8 waiting requests; reasoning effort 0.9, which is high. On Qwen 4 the planner can lower the context or the number of streams; without `--context` it is 131,072, or 524,288 with KV in host memory; below 48 GiB of free host memory the n-gram table is read from the SSD (`--ple pinned`). On Nano every `--weights` value except `fp8` and `auto` loads BF16 without a message
- **Proof** - Nano: `Mistral 5 CUDA engine ready: ... | mtp_depth=3 | weights=<n> GiB | context=1048576`; drafting: `draft_rounds` and `tokens_per_round` in `timings`; slots: metric `siphon:max_concurrent_streams`. Qwen 4: start line `loaded Qwen4 (...) (kv=..., streams=N, ...)` with `capacity C tokens` at one stream or `pooled T tokens across N streams (max C/stream, ...)` above one, and `max_model_len` in `/v1/models`. Placement, Qwen 4: no `offload=` in that line. Placement, Nano: no such output found; compare `weights=` with the VRAM in use
- **Levers** - one agent: `--weights fp8` → `--prefill-chunk` (at most 512 on Nano); drafting is on by default. Many agents, Qwen 4: `--streams` → KV format → `--draft off`. Draft depth with several streams is 4, with KV in host memory 3: `SIPHON_BATCH_SPEC_K`
- **Quality** - control: `--weights bf16`, on Qwen 4 `--weights bf16 --kv bf16 --gdn-state f32`; record `--prefill-attention`, whose default uses FP8 above 2,048 keys. Leave `--moe-top-k`, `--moe-prune`, `--accept-margin` and `--spec-beta` at their defaults: they change the output
- **Published** - Nano, PRO 6000, power not stated: 189.6 to 248.9 tok/s, without drafting 157.6. No run at 1M. Qwen 4, RTX 5090 600 W: 503.2 at 1; 6,845 at 128 streams of 4,096 tokens
- **Failures** - `prompt of N tokens exceeds CUDA context limit of M`: raise `--context`. A full queue refuses requests: raise `--queue`

### tqLLM

- **Documented, not run here** - every flag, read at tag `v3.8.0`
- **Install** - `tqllm==3.8.0` from PyPI (a wheel with prebuilt executable code, `tqllm-3.8.0-py3-none-manylinux_2_34_x86_64.whl`, 90,524,883 bytes) in [its own extra and Make target](../../../.claude/skills/research-model/references/benchmarking-plan.md#where-the-files-are), Python 3.10 or newer, driver 580 or newer
- **Support check** - `tqllm doctor`, then `docs/SUPPORTED.md`. DeepSeek is experimental and has not passed the project's release check
- **Muse Glimmer 1.5** - supported since 3.5.0, text and vision; TQX files need 3.8.0. Published builds: `YTan2000/Muse-Glimmer-1.5-30B-TQ` (TQ_L 15,116,100,096 B, TQ_M 12,524,413,472 B, TQ_S 11,970,634,272 B, TQ_XS 11,802,530,304 B; drafter Q8_0 2,946,445,760 B, Q4_0 1,560,539,584 B; mmproj BF16 3,846,029,376 B) and `YTan2000/Muse-Glimmer-1.5-30B-TQX` (TQX_M 14,222,073,120 B, TQX_S 13,330,435,360 B, TQX_XS 11,924,075,808 B)
- **One agent, Muse Glimmer** - `env $P6 tqserve --model <file.gguf> -md <assistant-Q8_0.gguf> --mmproj <mmproj-BF16.gguf> --context 1048576 --np 1`; add `--qsa-from N` with the TQX files for long chats (approximate; one user, one card)
- **Published, Muse Glimmer** - RTX 5060 Ti 16 GB (sm_120), power not stated, DFlash2 Q4_0, TQX files: TQX_M code 126 / maths 147 / story 48 / JSON 142 tok/s; TQX_S 133 / 155 / 53 / 144; TQX_XS 140 / 142 / 59 / 166. RTX 3090, TQ_L + DFlash2 Q8_0, 32,768 BF16 KV: 273.9 tok/s text; TQX_M code 176 / maths 206 / story 74 / JSON 203. 1,048,576 context plain on RTX 3090 (TQ_S, q4_0 KV): 18.62 tok/s after 248,347 tokens
- **One agent, Nano** - `env $P6 tqserve --model $MODEL --context 1048576 --np 1 -fitl off --reasoning on --reasoning-effort high --port 8080` with the official folder, which holds the drafter. For `NemoChonk-Nano-95B-A7B-TQ_Compact.gguf` add `-md $DRAFT` with `NemoChonk-Nano-95B-A7B-TQ-MXFP4-MTP.gguf`
- **One agent, Qwen 4** - the same command with `--drafter auto`
- **Many agents** - Qwen 4: `--np $N --context <N × context>`; the slots divide `--context`. At most 16 slots with the automatic number of expert slots. Nano and DeepSeek are fixed at one slot: record the limit
- **Wrong defaults** - context 2,048; one request; `-fitl on` can lower the KV format or the context; `--reasoning` off; port 8086; on Qwen 4 with one slot it downloads a DFlash2 drafter unless `--no-auto-draft` is given. KV older than 32,768 positions goes to host memory: `TQFN_KV_HOST=0`. The fit step moves experts, KV, embeddings and the output layer to host memory: `--moe-host-mb 0 --kv-host 0 --embed-host off --head-host off`. The automatic drafter and `--mtp` work with one slot only: give `-md` with the DFlash2 file for several. `--max-tokens` 32,768 is also the upper limit of a request: raise it. Set `--repeat-limit` (default 256) to 0. On Qwen 4 the efforts `high` and `max` become `xhigh`
- **Proof** - placement: Nano `expert banks X..Y/512 slots` with X and Y 512, Qwen 4 `E experts, S slots/layer` with S equal to E; context: `context` and an empty `fit` in `/health`; slots: `/admin/slots`, only above one slot; drafting: `drafted` and `accepted` in `/api/monitor/v1/snapshot`
- **Levers** - one agent: drafter → `--draft-max` 1 to 15 → on the official Nano folder `--dense-quant q8_0`, then `nvfp4`. Many agents, Qwen 4: `--np` → `--kv` with a format of `--list-kv`
- **Quality** - keep `--exact on`. `--dense-quant nvfp4` changes the output most, `q8_0` least. No quality score of TQ_Compact was found
- **Published** - Qwen 4 UD-IQ4_XS, RTX 5060 Ti 16 GB, power not stated: 128.1 tok/s; in 3.0.0 with DFlash2 on code 215.7. Nano on one Blackwell card: none. 1,048,576 context is not published as tested
- **Failures** - `--np N does not fit: ... Largest that fits: --np M`: use M. `nemochonk: out of memory for MoE expert banks`: lower `--context`. After a Nano start the port opens only when all experts are loaded. Muse Glimmer 1.5: `--qsa-from` is an approximation and the text can differ; TQX_XS is not for a 12 GB card (13,300 MiB used on a card limited to 12,288 MiB)

### RAD

- **Documented, not run here** - every flag, read in v0.99.0
- **Install** - `rad-0.99.0-linux-x86_64-cuda.tar.gz` (prebuilt executable code), or `bash kernels/cuda/build_rad_ops.sh && RAD_BACKEND=cuda cargo build --release --bin rad`
- **Support check** - `docs/models.md`, then a start and the two probes: `rad info -m $MODEL` does not test the architecture. Nano is in the README and in the model list with the official checkpoint, but no test and no speed is published
- **Muse Glimmer 1.5** - listed in the README and in `crates/rad-serve/src/models_hub.rs` (`muse-glimmer-1.5-30b`, aliases `muse-glimmer`, `muse-glimmer-1.5`, `glimmer-1.5`, `glimmer`; `unsloth/Muse-Glimmer-1.5-30B-GGUF` UD-Q4_K_XL 15,686,273,120 B, dflash-Q4_K_M 1,883,987,232 B, mmproj-Q8_0 2,055,298,080 B; also Q8_0 29,612,982,336 B and NVFP4 16,358,746,144 B); `docs/models.md` has no row; `ArchKind::MuseGlimmer` is in `crates/rad-core/src/arch/standard.rs`. No NVIDIA Blackwell speed found
- **Published, Muse Glimmer** - M5 Max (Metal), power not stated: 134.6 code, 126.4 2K code, 118.8 rewrite, 85.4 math; B=8 248.6 aggregate. AMD R9700 (ROCm), power not stated: 144.4 code f16, 125.3 code tq3; 256K context, 8 seats
- **One agent, Qwen 4** - `env $P6 rad serve -m $MODEL --dflash2 $DRAFT --ctx 1048576 --max-seqs 1 --kv-cache f16 --port 6733` with the drafter `incoai/Qwen4-35B-A3B-DFlash2`
- **One agent, Nano** - the same command without `--dflash2`. The prompt code of this version sends neither the reasoning effort nor a tool list to Nano: record it
- **Many agents** - `env $P6 RAD_MULTI_FULL_CTX=1 rad serve ... --max-seqs $N`. Each slot has its own KV memory. Without the variable only the first slot has the full context at 1M. At most 8 slots when one full slot needs 4 GiB or more. The slot plan can count free host memory as VRAM: watch the VRAM at the start
- **Wrong defaults** - context 8,192; 32 slots; thinking off without a launch flag, so the request must send `reasoning_effort`; `max_tokens` 4,096 and never above 16,384; the port listens on all addresses without a key: give `--api-key`. On Qwen 4 after 2,048 reasoning tokens, drafted steps use 12 experts per token when `max_tokens` is 1,024 or more: `RAD_THINK_TOPK=0`. The suffix drafter and the prefix cache are on: `RAD_SUFFIX_SPEC=0 RAD_PREFIX_CACHE=0`, or use new prompts. A model larger than the VRAM is read from the SSD: `RAD_SSD_STREAM=0`. Vision is loaded: `--no-vision`
- **Proof** - slots and context: `rad target multi: want=<n> cap=<n> long_ctx=<n> short_ctx=<n>`, and `n_ctx` in `/props`; drafting: metric `rad_spec_accepted_tokens_total`; queue: `rad_requests_queued`. Placement: no such output found
- **Levers** - one agent: DFlash2 → `--mtp` with `--mtp-depth` → `--prefill-chunk-size 2048`. Many agents: `--max-seqs` → `--kv-cache tq4`. From 3 active requests with one of 4,096 tokens or more the draft depth is 4: `RAD_MULTI_SPEC_LONG_K`
- **Quality** - control: `--kv-cache f16 --no-spec`. `tq3` and `tq4` lose accuracy. Unquantized layers become 4 bits by default: use `--q8` or a finished quantized build
- **Published** - Qwen 4 GSQ-RCO-IQ3_XXS, RTX 5080 16 GB, power not stated: 121.9 tok/s without drafting; with DFlash2 134.0 on prose, 162.1 on code. No value for many agents
- **Failures** - HTTP 400 `prompt has N tokens which exceeds max_ctx M`: raise `--ctx`

### FreeToken

- **Run here** - nightly e0886ccfb: `--moe-strategy offload`, `--moe-cache-auto`, `--kv-reserve-tokens`, `--max-seq-len-override`, `--max-running-requests`. Other flags: documented, not run here
- **Support check** - `docs/models.md`, then `scripts/checkpoint_diagnose/diagnose.py <folder>`
- **Muse Glimmer** - architecture `muse-glimmer` (GGUF) and `muse_glimmer` safetensors: `docs/models.md` lists Muse-Glimmer 30B (`meta-models/Muse-Glimmer-30B`, `RedHatAI/Muse-Glimmer-30B-NVFP4`) with image input; merged PRs #481, #724, #741, #830; Muse Glimmer 1.5 has the same architecture and config fields; no 1.5-specific PR, run or speed found. GGUF for 1.5: `meta-models/Muse-Glimmer-1.5-30B-GGUF` INT4-Q4_K 15,686,273,440 B, dflash 1,883,980,192 B, mmproj 1,664,293,760 B
- **One agent** - `ft serve --model $MODEL --gpu <UUID> --max-seq-len-override 1048576 --max-running-requests 1 --speculative-algorithm mtp --moe-strategy fused`
- **NVFP4 experts** - 0.1.2 refused `fused`; 0.2.5 accepts it. `--moe-strategy offload --moe-cache-auto` kept all experts on the card here
- **Many agents** - `--max-running-requests $N --cuda-graph-max-bs $N`. Context is per request; one shared KV pool
- **Wrong defaults** - no drafting, 4 requests; the first request took 114 s. `--moe-cache-auto` reserves only 8,192 tokens of KV, and the context falls to the KV size: give `--kv-reserve-tokens 1048576`. `--moe-strategy auto` puts experts in host memory: give `fused` also for many agents. The n-gram table is read from the disk: `--ple-backend pinned`. `--memory-ratio 0.9` limits the KV pool: `--num-tokens 1048576`. The prefix cache is on: `--cache-type naive`. On models with image input the vision tower is built and takes VRAM: `--text-model-only`
- **Proof** - placement: `--moe-collect-stats` logs the expert hit rate; KV pool: `/v1/cache/status`; drafting: `draft_n_accepted` with `--enable-timings-report`; `/metrics` returned 404. Context and slots: no such output found
- **Levers** - one agent: drafting → expert cache. Many agents: requests → graph size → drafting
- **Quality** - record the KV format in use. DeepSeek uses only the last 128 prompt tokens in 20 decoder layers: `--swa-decoder-replay exact`
- **Failures** - open sm_120 issues: #649 `test_gemv_path_matches_the_transcription` fails on sm_120 (bf16 rounding tie exceeds the tolerance), #611 GLM-5.3-Flash-NVFP4 CUDA OOM during load on RTX 5070 Ti 16 GB (sm_120)

### kaiLLM

- **Documented, not run here** - every flag, read at `main` 9637913. It is a vLLM plug-in: the vLLM section also applies
- **Support check** - the model list of the README
- **Muse Glimmer 1.5** - native serving from 2026-12-23 (PR #9 merged 12-23; `main` 9637913 fixes 16 GB VRAM spikes): GGUF and kaiPTQ, `muse_glimmer` parsers, DFlash-2 with an official assistant. Builds: `kaitchup/Muse-Glimmer-1.5-30B-dondon-GGUF` `Muse-Glimmer-1.5-30B-dondon-Q3_K_S.gguf` 16,038,628,608 B; `kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ` `Muse-Glimmer-1.5-30B-chimachima-IQ2_M.gguf` 14,154,988,800 B; assistant `meta-models/Muse-Glimmer-1.5-30B-assistant` 5,544,328,424 B or `-NVFP4-assistant` 1,870,223,840 B. Validated on RTX PRO 6000 (sm_120, 262k) and RTX 5060 Ti 16 GB; no tok/s figure published. Guide: `docs/glimmer.md`
- **One agent, Muse Glimmer** - `env $P6 kaillm serve <gguf> --tokenizer meta-models/Muse-Glimmer-1.5-30B --max-model-len 262144 --kv-cache-dtype auto --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --speculative-config '{"method":"dflash","model":"meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant","num_speculative_tokens":15,"draft_sample_method":"probabilistic"}' --extra-vllm-args '["--language-model-only","--dtype","bfloat16","--trust-remote-code"]'`
- **One agent, Qwen 4** - `env $P6 kaillm serve $MODEL --ple <n-gram file> --max-num-seqs 1 --max-model-len 1048576 --plan exact`
- **One agent, Nano** - `kaillm serve` does not support it. Use Mistral's vLLM fork at commit `16916ca8d`; the publisher validated 262,144 tokens

```bash
env $P6 KAILLM_RUNTIME_FAMILY=mistral5 python -m vllm.entrypoints.cli.main serve $MODEL \
  --tokenizer-mode mistral --config-format mistral --load-format mistral --max-num-seqs 1 --max-model-len 1048576 \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

- **Many agents** - `--max-num-seqs $N --enable-prefix-caching`. Context is per request; one shared KV pool
- **Wrong defaults** - context 8,192, 8 slots, no drafter above 8 slots. CUDA graphs cover only decoding: `KAILLM_QWEN4_FULL_GRAPHS=1`, `KAILLM_DEEPSEEK41_FULL_GRAPHS=1`. On Qwen 4 a step reads at most 2,048 prompt tokens: `--max-num-batched-tokens 8192`. `--spec-tokens` sets the draft depth
- **Proof** - `kaillm doctor`, then the vLLM checks
- **Levers** - drafter → file size → `--plan`; many agents: `--max-num-seqs` first
- **Quality** - `--plan exact` is the control; other plans approximate
- **Failures** - `unsupported GNU version`: set `NVCC_CCBIN`

### Ignis

- **Documented, not run here** - every flag. No Anthropic route was found
- **Support check** - `ignis-server model list`
- **One agent** - `env $P6 ignis-server --model-id qwen4-35b-a3b --profile rtxpro6000 --model-max-context 1048576 --model-idle-unload 0`; the profile sets the same context and MTP 7, but the engine can lower the context of the profile in steps of 65,536; it never lowers a context given with the flag
- **Many agents** - the same launch: the profile sets 8 decode lanes, the maximum on this card. Record the limit. Context is per request; one shared KV pool
- **Wrong defaults** - KV compressed 7.11 times; the loop guard restarts replies (`--model-loop-guard off`). Thinking ends after 32,768 tokens (`--model-thinking-budget off`); vision is in VRAM (`--vision-enabled off`); the prompt cache is on (`--reuse-prompt off`)
- **Proof** - KV pool and weights: event `ignis.runtime.vram_plan`; context: `kv_pool_tokens` in that event; drafting: metric `ignis_speculative_accepted_tokens_total`; slots: no such output found; no warning `prefill_graphs_off`, `verify_graph_capture_incomplete` or `expert_cache_below_floor`
- **Levers** - one agent: MTP against `dflash2`. Many agents: drafting off
- **Quality** - the compressed KV needs the quality set. Control: `--model-kv-format bf16 --model-prefill-dense-activations bf16 --model-prefill-hc-activations bf16 --model-prefill-attention-pairs off`
- **Failures** - error texts: the project's `troubleshooting.md`

### FLYX

- **Documented, not run here** - every flag
- **Support check** - search `docs/models.md`
- **Muse Glimmer 1.5** - native from v0.4.1 (12-20); v0.4.2 (12-22) makes `--kv nvfp4` the default on Muse Glimmer and adds Muse Q4_K on 8 to 16 GB cards. One agent: `flyx serve unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ2_M`; builds `UD-IQ2_M` 12,251,578,656 B with `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` 1,883,987,232 B and `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` 2,055,298,080 B, or `meta-models/Muse-Glimmer-1.5-30B-GGUF` `INT4-Q4_K` 15,686,273,440 B
- **Published, Muse Glimmer** - v0.4.1, greedy, FP8 K/V, power not stated: RTX 5090 32 GB, UD-IQ2_M: plain 112.7, DFlash2 code 405.6, 4K long 206.9; INT4-Q4_K + DFlash2 199.6 chat (plain 93.4). RTX 5070 Ti 16 GB (Windows 11): plain 59.2, DFlash2 chat 112.9, code 228.4, 32K Strata 117.6. RTX 4090 255.0 code; H100 293.3 code; A100 172.7 code. Context tested up to 32K (Strata)
- **WSL2** - Linux/WSL2 tarball; keep build trees and model files on the Linux filesystem: `/mnt/<drive>` degrades model load times severely
- **One agent** - `env $P6 flyx serve $MODEL --shard <n-gram file> --drafter dflash2 --drafter-file $DRAFT --ctx 1048576 --sessions 1 --kv-method exact --queue 64`
- **Many agents** - `--sessions $N` (default limit 8); one shared pool
- **Wrong defaults** - KV spills to host memory (`--kv-ram auto`); `--kv-method auto` approximates long contexts. Qwen 4 requests are decoded together only with the weights on the card, `--ple gpu` or `host`, and MTP or no drafter; with DFlash2 they run one after the other. For many agents compare `--ple gpu --drafter mtp --width <N>` with `--no-spec`; at most 16 rows together. A waiting request ends after 600 s: `--queue-timeout 3600`. `--threads` 64 limits running and waiting requests: set 128. Prompt lookup and an 8 GB host cache are on: `--no-lookup --host-cache 0`
- **Proof** - `/v1/telemetry`: `context`, `max_sessions`, `accepted`, and `memory` for the placement; `flyx run --rounds <file>` lists accepted drafts
- **Levers** - one agent: drafter. Many agents: `--sessions`
- **Quality** - keep `--accept-min-p` and `--accept-typical` off. Control: `--kv 16 --activations exact`; the defaults are FP8 KV and 4-bit activations for NVFP4 prompts

### extensa

- **Documented, not run here** - every flag, read in v0.9.0
- **Install** - `extensa-v0.8.1-linux-x86_64-sm120a-blackwell.tar.gz` from the release page; needs glibc 2.38 and the CUDA 13 runtime libraries. Source build: `python3 configure.py --models=qwen4_moe && ninja`
- **Support check** - the README at the release tag; of the four models only Qwen 4 in NVFP4

```bash
env $P6 ./extensa serve $MODEL --dflash $DRAFT --ctx 1048576 --kv-mode int8 --effort high --buffered-ple \
  --prefix-cache-disk-mib 0 --port 8080
```

- **WSL2** - `--buffered-ple` is for file systems without `O_DIRECT`; its README names WSL2. Avoid WSL2 for full speed; pass `--buffered-ple` on WSL2
- **Many agents** - the same launch: there is no slot flag. One request runs with the full context and up to 64 wait: record the limit of one slot
- **Wrong defaults** - context 16,384; no drafting without `--dflash`; effort `low`; temperature 0.7; port 8087; a prefix cache of 2,048 MiB on disk, so a repeated prompt is not a cold prefill. The suffix cache makes repeated text faster: `EXTENSA_SUFFIX_CACHE=0`
- **Proof** - placement and KV: `[extensa] ready: ... vram_cache=A/B slots ... [KV=INT8] [DFlash2 ON]` with A at least B; context: `max_model_len` in `/v1/models`; drafting: `speculative.accepted` in `/metrics`. Slots: no such output found
- **Levers** - one agent: `--dflash` → `--spec-window` 1 to 64 → `--kv-mode`. Many agents: none. `EXTENSA_DECODE_GRAPH=1` turns the CUDA graph for decoding on
- **Quality** - keep `--spec-relaxed` off. `--kv-mode int4` needs the quality set. Dense layers are converted to FP8 and prefill uses 4-bit activations; control: `EXTENSA_DENSE_BF16=1 EXTENSA_PREFILL_FP4_TC=0`
- **Published** - RTX 5060 Laptop 8 GB 115 W, v0.8.0, INT4 KV: 200.6 tok/s on chat, 155.9 at 470K context. No figure for a larger card
- **Failures** - HTTP 503 `server request queue full`: more than 64 requests wait

### qwengine

- **Documented, not run here** - every flag, read in 2.3
- **Build** - `cmake --preset release -DCMAKE_CUDA_COMPILER=<nvcc>`, then `cmake --build build -j`, with CUDA 13.4. `setup.sh` also downloads a model with altered weights: do not use it
- **Support check** - the README at the release tag; of the four models only Qwen 4 in NVFP4

```bash
env $P6 build/apps/qwengine-serve --model-dir $MODEL --dflash-dir $DRAFT --ctx 1048576 --kv k8v8 --no-vision --port 8080
```

- **Context** - the publisher documents 262,144. The code accepts 1,048,576, but no test above 262,144 is published
- **Many agents** - `--slots $N --max-active $N --max-batch 8 --max-pending 64 --pending-timeout-ms 3600000`; at most 16 slots, 8 decoded together: record the limit. `--ctx` is per slot; all slots share the free VRAM, and idle slots move to host memory
- **Wrong defaults** - context 131,072; one slot; 8 waiting requests for 30 s; port 8002. The suffix cache makes repeated text faster: `QWENGINE_SUFFIX_CACHE=0` measures DFlash2 alone. `--branches` 16 keeps earlier prompts: set it to 0. A drafter in `<model>/dflash2` is loaded without a flag: `--spec none` for the run without drafting
- **Proof** - context: `N slots at --ctx 1048576: X GiB free for KV growth`; slots: `enabled N VRAM-resident sequence slots`; drafting: `spec=A/D` in each `request ... done` line; queue: `waiting_requests` in `/health`. Placement: no such output found
- **Levers** - one agent: `--spec dflash` against `--spec mtp` → `--dflash-full-head` → `--prefill-chunk`. Many agents: `--slots`, `--max-active` and `--max-batch` → `--kv k4v4 --idx-keys fp8`. `--prefill-share 0.5` for many agents
- **Quality** - control: `--dense bf16 --kv bf16`. Keep `--spec-relaxed` and `--loop` off
- **Published** - RTX 5090, power not stated: 405 tok/s without drafting; with DFlash2 on a coding turn 1,100; 1,445 to 2,432 in total at 4 to 8 requests
- **Failures** - `one slot needs up to X GiB more state at full context`: lower `--ctx`. `batched decode disabled`: the slots do not decode together

### imp

- **Documented, not run here** - every flag, read in v0.84.0
- **Install** - `imp-0.84.0-linux-x86_64.tar.gz` from the release page; it holds the CUDA libraries and needs only the driver
- **Support check** - `docs/MODELS.md` at the release tag
- **Muse Glimmer 1.5** - supported from v0.81.0 (12-22): `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (17,430,148,363 B, SafeTensors Modelopt `MIXED_PRECISION`, loaded directly), chat, tool calls and images; PPL 5.9329 against 5.8755 CPU reference (4,095 rows); memory 18.2 GB at start, 20.0 GB after 32 streams plus 2.6 GB host RAM; DFlash-2 with `--set speculative.dspark_model=$DRAFT` (`-NVFP4-assistant` 1,870,223,840 B), 31-node draft tree
- **Published, Muse Glimmer** - RTX 5090, power not stated: 98.3 / 169.7 / 645.2 / 2,037.0 tok/s aggregate at 1 / 2 / 8 / 32 streams, pp4096 9,997 tok/s; DFlash2 267.4 against 99.4 tok/s over 8 greedy thinking chats (2026-12-25); NIAH 9/9 up to 82,012 prompt tokens; `runtime.max_seq_len=1048576` is the launch flag, no 1M test found

```bash
env $P6 imp-0.82.0-linux-x86_64/bin/imp-server --model $MODEL --set runtime.max_seq_len=1048576 --max-batch 1 \
  --set speculative.mtp_k=2 --set speculative.ngram=false --set runtime.no_vision=true --port 8080
```

- **DFlash2** - replace the `mtp_k` setting by `--set speculative.dspark_model=$DRAFT`
- **Many agents** - `--max-batch $N --max-concurrent 64`. `max_seq_len` is per request; all requests share one KV pool. DFlash2 drafts for one request at a time
- **Wrong defaults** - no drafting on Qwen 4 until `mtp_k` is given; KV is NVFP4; reasoning ends at half of the output (`--think-budget 0` turns this off) or at 32,768 tokens (`runtime.think_max_tokens`); above 90 % KV use the engine drops old context, and no switch was found. A request ends after 1,800 s, waiting time included: `--request-timeout 0`. The KV pool starts at 25 % and gives memory back after 120 s: `--set kv_cache.growable=false --set kv_cache.idle_release_s=0`. The prefix cache is on: `--set server.prefix_cache=false`. At temperature 0 the answer of Qwen 4 can depend on earlier requests: `--set runtime.deterministic=true`
- **Proof** - context: `max_model_len` in `/v1/models` and `kv_capacity_tokens` in `/health`; KV on the card: `kv_pool_bandwidth_gbps` in `/health`, about 1,530 on the card and 237 in host memory; drafting: `imp_spec_mtp_accepted_total`; `imp_streaming_kv_auto_enables_total` must stay 0. Expert placement and slots: no such output found
- **Levers** - one agent: `mtp_k` 2, then 3 → DFlash2 → `kv_cache.dtype`. Many agents: `--max-batch` → drafting off → `kv_cache.dtype`. MTP drafts are checked for at most 8 requests together: `speculative.mtp_batch_verify` and `speculative.mtp_history_slots`. One agent at a long context: `attention.qsa=true`, which allows one request only
- **Quality** - control: `--set kv_cache.dtype=fp16`, and for the activations `gemm.nvfp4_smallm_a4=false`, `gemm.nvfp4_prompt_a16_attn=true`, `gemm.nvfp4_prompt_a16_moe=true`, `gemm.fp8_attn_proj=off` and `gemm.nvfp4_lm_head=off`, each with `--set`. A prompt of 1,047,991 tokens missed the needle because old context was dropped: keep the prompt below 90 % of the pool
- **Published** - Qwen 4 NVFP4, RTX 5090 on WSL2, power limit not stated: 426.5 tok/s with MTP at 1; 940.5 / 1,824.0 at 8 / 32 with prompts of 37 tokens. 1,048,576 tokens on a 96 GB card: "not measured"
- **Failures** - `/ready` answers 503 for 7 to 22 s after the start: wait. `/health` 503 `kv_pool_floored`: free card memory

### chonk.cpp

- **Documented, not run here** - every flag, read at v2.4.2. It is a llama.cpp fork with its own expert cache; the patch base is llama.cpp `5090ef2`, the base of the 12-25 build
- **Support check** - as llama.cpp, in its own source
- **Muse Glimmer 1.5** - architecture is in the upstream base: `LLM_ARCH_MUSE_GLIMMER` and `src/models/muse-glimmer.cpp` exist at `5090ef2`; `patches/chonk-v2.4.patch` has no Muse Glimmer change; README lists MoE packs only and publishes no Muse Glimmer run or speed. GGUF: `meta-models/Muse-Glimmer-1.5-30B-GGUF` INT4-Q4_K 15,686,273,440 B, dflash 1,883,980,192 B, mmproj 1,664,293,760 B. Upstream PR 35153 (vision and video) merged 12-18; PR 35154 (hybrid SWA KV cache types) open
- **One agent** - `env $P6 chonk -m $MODEL -md $DRAFT -c 1048576 -np 1`; `--print-cmd` shows the full command
- **Many agents** - `-np $N -c <N × context>`: the slots divide `-c`. The launcher refuses a drafter above 16 slots: remove `-md` there
- **Wrong defaults** - without `-c` and `-np` a 96 GB card gets 65,536 context for 8 slots, 8,192 each; `--preset` is off, and a preset sets 65,536 or 131,072: always give `-c` and `-np`. From 131,072 context `-ub` is 1,024 and from 524,288 it is 512: `-ub 4096`. The draft depth falls to 2 at 2 to 10 slots and to 1 at 11 to 16. On Nano with one slot and temperature 0 n-gram drafting is added: `--spec-type draft-mtp`. `-cmoe` is added when the memory estimate does not fit: check `--print-cmd`. "Warm" figures of its README repeat one prompt
- **Proof** - the `[chonk]` start banner, `/chonk_stats`, then the llama.cpp checks
- **Levers** - expert cache, then as llama.cpp
- **Quality** - keep `--moe-cache-bias` off. KV is always `q8_0`; control: take the command of `--print-cmd` and start `llama-server` with `-ctk f16 -ctv f16`. `--preset quality` turns only the exact prefill on: add `-c`
- **WSL2** - on WSL2, update the NVIDIA driver in Windows only

### Perence

- **Documented, not run here** - every flag, read in commit a2c1e65. The Nano server ignores unknown flags and a wrong `--context` value without a message. The Qwen 4 server stops on an unknown flag; it ignores a wrong value of `--context-profile` or `--l2-arena-mode`
- **Build, Nano** - `(cd crates/NemoChunk-Nano-PB6000 && cargo build --release --features cuda)` from the repository root, where the program is then in `target/release`. `quickstart-pro6000.sh` also installs packages and downloads the model: do not use it
- **Build, Qwen 4** - `cargo build --release --workspace --features cuda`, then `nvcc -O3 -gencode arch=compute_120a,code=sm_120a --use_fast_math -DQWEN4_WIDE_L2_SM120A -DQWEN4_ENABLE_PDL -cubin crates/perence-5090/kernels/qwen4_rtx5090_sm120a.cu -o target/qwen4_sm120a.cubin`
- **Model file, Nano** - `PCIFIC/NemoChonk-Nano-5-NVFP4`; join the three parts of the `.ncbin` file with `cat`
- **Support check** - Nano: the launch with `--plan` prints the memory plan without a start. Qwen 4: the README
- **Muse Glimmer 1.5** - `crates/muse-glimmer-5090` (RTX 5090 `sm_120a`, 32 GiB; PR #15 merged 12-21): 52-layer dense, SWA-2048, DFlash-2 block-16 drafter, 50-layer ViT-G/14 vision, WebSockets. Build: `crates/muse-glimmer-5090/scripts/pack_mgbin.py --target <Muse-Glimmer-1.5-30B-NVFP4 dir> --assistant <NVFP4-assistant dir> --out <file>.mgbin --include-vision`; no published `.mgbin` found. Source: target safetensors 17,401,429,896 B, assistant 1,870,223,840 B; exact `.mgbin` size not published. No statement for RTX PRO 6000
- **One agent, Muse Glimmer** - `env $P6 ./crates/muse-glimmer-5090/target/release/muse-glimmer-5090 --mgbin <file.mgbin> --tokenizer <tokenizer.json> --host 127.0.0.1 --port 8020 --context 524288 --slots 32`
- **Published, Muse Glimmer** - RTX 5090 32 GiB, power not stated (0.890 valid tok/W, 1.124 J/tok NVML), Meta defaults T=1.0, DFlash-2: 203.5 tok/s wall / 211.1 decode at C=1; 1,092.6 at C=8; 1,652.2 at C=16; 424.9 valid tok/s aggregate HTTP; prose 286.5; JSON 702.3; context 512K x 32 slots; needles 3/3 at 32K, 131K, 262K; 0.89 s boot
- **One agent, Nano** - `env $P6 ./target/release/nemochunk-nano-pb6000 --host 127.0.0.1 --port 8000 --ncbin $MODEL/nemochonk_nano_95b_nvfp4.ncbin --tekken $MODEL/tekken.json --context 1m --slots 1`
- **One agent, Qwen 4** - `env $P6 ./target/release/perence-pro6000 --bind 127.0.0.1:8000 --model-dir $MODEL --cubin target/qwen4_sm120a.cubin --dflash2-dir $DRAFT --max-seq-len 1048576 --max-concurrent-slots 1 --l2-arena-mode ssm-only --power-mode full --no-vision`
- **Many agents** - Nano `--slots $N`, Qwen 4 `--max-concurrent-slots $N`, at most 64. All slots share one KV pool; on Nano the pool always holds about 2.1 million tokens, whatever `--context` says. Nano drafts only while exactly one request is active
- **Wrong defaults** - 64 slots; Nano listens on all network addresses. Qwen 4: context 262,144, no DFlash2 without `--dflash2-dir`, the planner halves the slots when memory is short, and `--power-mode auto` can limit the clock to 1,650 MHz with one request (`--power-mode full` prevents this). Nano limits `max_tokens` to 32,768 and keeps a prefix cache on the card: `--prefix-cache off`. Qwen 4 drafts with MTP only after `--enable-mtp --mtp-steps 3`. On ordinary text Qwen 4 checks at most 4 drafted tokens per round: `QWEN4_MAX_PROSE_DRAFTS=7`
- **Proof** - Nano: `max_context`, `max_concurrent_slots` and `mtp_enabled` in `/health`, `mtp_accept_hist` in `/metrics`, which does not grow with two or more active requests; placement: `live_gpu_loaded` true in `/health` and `weights_bytes` in `/metrics` equal to the weights of the file. Qwen 4: start line `[perence-pro6000] 96 GB VRAM plan ...: ctx=... slots=... kv_pages=...`, and `max_seq_len` and `max_concurrent_slots` in `/health`; drafting: in the log line `completed generation`, `mtp_accepted` with one request, `avg_emit` above 1 in `decode_stats` with several. Placement on Qwen 4: no such output found
- **Levers** - one agent: drafting on against off (Nano `--no-mtp`). Many agents: slots
- **Quality** - the Nano weights are converted to NVFP4 and no score against the original was found: the quality set decides. KV control: `--kv-dtype bf16` with one slot on Qwen 4. Nano has none: its KV is always FP8, and `--kv-bf16` changes only the memory plan. Qwen 4 runs with `--precision nvfp4-dense` and an NVFP4 output layer; control: `--precision stock --no-nvfp4-lm-head`. On Qwen 4 the experts use 4-bit activations when one step computes 9 or more tokens; control: `QWEN4_W4A4_PREFILL_MIN_B=0`
- **Published** - RTX PRO 6000. Nano, power not stated: 258.1 tok/s prose, 295.5 to 311.3 HTML and JS, 793.0 in total at 12. Qwen 4, power not stated, repeated text: 388.2 at 1, 2,904.5 at 32, 4,081.2 at 64
- **Failures** - `insufficient VRAM: need N bytes`: fewer slots or a smaller context

### Rhyolite

- **Documented, not run here** - every flag, read in commit c9d12b3. It is a Basalt fork for Qwen 4 with its own sampler and kernels
- **Build** - `./kit/build.sh` with CUDA 13, CMake, Ninja, GCC 13 and Python 3.12. `--sampler protected` makes a build that changes the output: do not use it
- **Support check** - the README; only Qwen 4. Model file: `Qwen4-35B-A3B-NVFP4.basalt` from `jesdga/Qwen4-35B-A3B-Basalt`
- **One agent** - `bin/rhyolite serve $MODEL --gpu 1 --max-context 1048576 --kv int8 --max-running 1 --drafter dflash2 --port 8080`. `--gpu` takes nvidia-smi numbers, so leave `$P6` out. `kit/rhyolite-serve.sh` is set for 16 GB cards and one request
- **Context** - the README states up to 512K, the model page up to 1,048,576. No published test above about 480K was found
- **Many agents** - `--max-running $N`, at most 64; one shared KV pool. The engine starts with fewer slots when the card cannot hold them
- **Wrong defaults** - context 8,192, one request, KV fp16. The n-gram table is read from the SSD: `--ple-io ram`. `--answer-room 0 --thinking-loop-tokens 0` turn off the two rules that end the thinking. Set `--prompt-cache` (default 6) to 0, and `--mtp-window` (default 32,768) for the MTP drafter to 0
- **Proof** - context and slots: the start line `N slots: ... per slot (T tokens)` in the `engine.log` whose path the console prints, and `/slots`; placement: the start line `experts live in VRAM ... (100%)` in the same file, and `hit=` in the `done` log line; drafting: `acc=` in the `done` log line
- **Levers** - one agent: drafter. Many agents: slots, then KV format
- **Quality** - `--exp dense_nvfp4` changes the output; the start log then prints a warning. Prompt parts of 1,024 tokens or more use 4-bit activations, and no flag was found: record it
- **Published** - RTX 5060 Ti 16 GB: 328.0 tok/s with exact output against 294.0 for its baseline; 358.3 with the protected sampler. Many agents, RTX 5090 at 400 W, structured output, 16,384 context: 1,059 / 2,398 / 3,386 / 5,581 at 1 / 4 / 8 / 32

### Zako

- **Documented, not run here** - every flag and field, read at v0.3.3
- **Build** - `make -C engines/zako ARCH=sm_120a -j`, then `cargo build --manifest-path services/Cargo.toml --release -p zako-fe -p zako-worker`
- **Model file** - pack the weights with `python engines/zako/tools/pack_q4km.py --gguf <first shard> --out <file>.q4iq`. Pack the drafter in a second call with `--dflash-dir $DRAFT --dflash-out <file>`. Keep the GGUF shard that holds the n-gram table in the folder of the `.q4iq` file: `zako-core` reads the table from it and stops with `Failed to open PLE GGUF` without it
- **Muse Glimmer 1.5** - backend `zako-glimmer` (repo `LazyGreed/zako`): 52-layer dense 3:1 SWA-2048 / Global-NoPE GQA NVFP4, DFlash-2 5-layer drafter (`glimmer_dflash2.cuh`), vision tower (`glimmer_vision.cuh`). Build: `make -C engines/zako ARCH=sm_120a glimmer -j` and `cargo build --manifest-path services/Cargo.toml --release -p zako-pack`. Pack: `zako-pack glimmer-nvfp4 --src <Muse-Glimmer-1.5-30B-NVFP4 dir> --out <file>.glfp4` (source safetensors 17,401,429,896 B), `zako-pack glimmer-assistant --src <NVFP4-assistant dir> --out <file>.glas` (1,870,223,840 B), `zako-pack glimmer-vision --src <Muse-Glimmer-1.5-30B-NVFP4 dir> --out <file>.glvis` (BF16); no published `.glfp4` found; exact packed sizes not published
- **One agent, Muse Glimmer** - `env $P6 engines/zako/zako-glimmer --model <file.glfp4> --assistant <file.glas> --vision <file.glvis> --max-seq <N> --max-slots <N> --kv-cache-dtype nvfp4 --serve-uds <sock>`; `--mode` and `--dflash` print `ignoring unsupported flag`; drafting is enabled by `--assistant`; `--max-seq` defaults to 32,768
- **Published, Muse Glimmer** - none found; `docs/04-benchmarks.md` has Qwen 4 and Gemma 4 rows only
- **Support check** - `docs/05-models-and-formats.md`, and `docs/01-architecture.md` for `zako-glimmer`: Qwen 4 and Gemma 4 in `docs/05`; `zako-glimmer` is Muse Glimmer 1.5 30B
- **One agent** - write `pool.json` with one entry in `models`: `model_id` "qwen4-35b-a3b" (required), `engine` with the path of the `zako-core` program, `max_seq` 262144, `max_slots` 1, `lazy_load` false, `resident` true, `extra_args` ["--vram-budget", "95000"] and the paths `model`, `tokenizer` and `dflash` (the packed drafter file). Compare the field names with the documentation of the installed release. Then start both processes:

```bash
env $P6 ZAKO_ALLOW_OVERCAP_VRAM=1 services/target/release/zako-worker --pool-config pool.json --listen 127.0.0.1:8989 --allow-unauthenticated &
services/target/release/zako-fe --listen 127.0.0.1:8990 --workers http://127.0.0.1:8989
```

- **Context** - the publisher's limit is 128K to 256K, so 1,048,576 is not possible: record a fallback result
- **Many agents** - `max_slots` $N, at most 32. At 262,144 context the worker reduces the slots to about 8 without a message, because it estimates about 10 GiB per slot against `--max-memory-gib` (default 105). Start the worker with `--max-memory-gib 350` for 32 slots; the value is an estimate for admission, not an allocation. All slots share one paged KV pool: each slot can reach `max_seq`, the pool in VRAM holds `max_seq` tokens in total, and further pages come from host memory, which is slower. Drafting stops above 8 requests (`ZAKO_SPEC_MAX_BATCH`) and pauses when the mean number of accepted draft tokens is below 0.50 (`ZAKO_SPEC_MIN_ACCEPT`)
- **Wrong defaults** - context 32,768; one slot; the model loads at the first request (`lazy_load` false prevents this) and unloads after 300 s without requests (`resident` true prevents this). The engine limits itself to 13,500 MiB on every sm_120 card of 12 GiB or more and puts the remaining experts in host memory: `--vram-budget` raises the limit, above 14,250 MiB only with `ZAKO_ALLOW_OVERCAP_VRAM=1`. Without `kv` in `pool.json` the KV format follows the context, BF16 to 65,536 and INT8 above: `"kv": "int8"`, control `"kv": "bf16"`. An answer without streaming ends after 120 s: `--upstream-timeout-secs 3600`. Requests with a user identity can be refused after 30 s of waiting or below a prefix hit rate of 0.30: `--session-queue-timeout-ms 3600000 --prefix-hit-rate-min 0`. Thinking ends at 65,536 tokens: `ZAKO_THINKING_TOKEN_BUDGET=0`. The prefix cache is on: `ZAKO_PREFIX_CACHE=0`. The n-gram table is read from the SSD when at most about 33.3 GiB of host memory is free: free more memory, or set `BW_PLE_ON_DEMAND=0`, which works only above about 25.5 GiB. A Q5_1 table is always read from the SSD: no flag found
- **Proof** - context: `max_seq` in `models` of the worker's `/health` and in the start line `Ready! max_seq=`; slots: `max_slots` in `models` of `/health`; running requests: `active_requests` there; placement: start line `Experts resident: n/n`, both numbers equal; drafting: `spec_accept=` in the worker's request line
- **Levers** - one agent: drafter. Many agents: `max_slots` below and above 8. `ZAKO_BATCH_CUDAGRAPH=1` for many agents
- **Quality** - Q4_K_M or Q5_K_M weights: the quality set decides. Prefill in FP8: control `ZAKO_CORE_FP8_PREFILL=0`
- **Published** - RTX 5070 Ti with experts partly in host memory (`zako-lamq14`), power not stated: 32.1 tok/s at 1, 57.1 at 4, 75.3 at 8. No sm_120 speed of `zako-core` was found

### Phylotic

- **Documented, not run here** - every flag, read at `main` 8d902c0. All published runs used Windows 11
- **Build** - `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=120a`, then `cmake --build build -j`, with CUDA 13.0 and CMake 3.24
- **Model file** - the published packs come from models with refusals removed. Make your own. Qwen 4: `phylotic convert --hf-dir <folder> --out <file>.jane`, which leaves out the n-gram table; pack the table with `python tools/pack_ple_df11.py --input <safetensors with the table> --output <file>.bin --optc <file>.jane`. Nano: `python tools/pack_nemochonk_exl3_jane.py --ckpt-dir <EXL3 folder> --out <file>.jane` from an EXL3 checkpoint with the codebook `mul1` (`--dry-run` checks it), and the drafter with `python tools/pack_nemochonk_dflash2.py --ckpt-dir <DFlash2 folder> --out <file>.jane`
- **Support check** - add `--check-request` to the launch
- **Muse Glimmer 1.5** - supported, preset `muse-glimmer`. Published package `saddestmartian/Muse-Glimmer-1.5-30B-NVFP4-VAL` (sha 6aaf0e7, 12-24, built from stock `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, Apache-2.0): `muse-glimmer-1.5-30b-nvfp4.jane` 15,673,296,896 B, `muse-glimmer-1.5-30b-nvfp4-dflash2.jane` 1,870,394,880 B, `tokenizer.json` 28,129,897 B. RTX PRO 6000 96 GB: `--max-ctx 1064960` (`K8V8` lossless)
- **One agent, Muse Glimmer** - `env $P6 phylotic-server --model-preset muse-glimmer --models-dir <dir> --kv-mode nvfp4 --max-ctx 1048576 --kv-cache-dir ./kv-cache --port 8099`
- **Published, Muse Glimmer** - RTX 5090 32 GB (Windows 11, CUDA 13.2), power not stated, stock NVFP4-g16, Tree-DFlash2 + SAM K=63: 543.1 tok/s at 1K K8V8; 475.1 at 64K NVFP4-g16; 332.5 at 256K; 220.7 mean / 261.6 max at 1M; 99.7 plain T=1; 1,626 to 2,513 SAM K=63; c=8 825.7 E2E / 890.9 steady; c=64 6,253.2 steady (short) and 2,442.3 E2E (64K); 1M context in 22.57 GiB with `--kv-mode nvfp4`; quality 128/154 (83.1%) on its own 154-item ledger at 128K, T=0.6
- **One agent** - `env $P6 ./build/phylotic-server --model $MODEL --drafter $DRAFT --max-ctx 1048576 --max-slots 1 --kv-mode k8v8 --no-sam --port 8099`
- **Qwen 4 adds** - `--ple-df11 <file>.bin` in both launches. Without it the engine uses zeros for the n-gram table, and no warning was found
- **Many agents** - `--max-slots $N --queue-timeout 3600`, at most 64 slots, with `OPTC_BATCH_SPEC=1` in the environment. `--max-ctx` is the limit of one request. All slots share one KV pool, sized from the free VRAM to at most slots × `--max-ctx`. Qwen 4 starts with fewer slots when memory is short
- **Wrong defaults** - context 16,384 on Qwen 4 with `--model` (524,288 with `--model-preset qwen4`) and 65,536 on Nano; without `OPTC_BATCH_SPEC=1` Nano drafts for one active request only and Qwen 4 for up to 3, with it both draft for up to 8 and never above 8; `--preset 1m` selects 4-bit KV; temperature 0.7; waiting requests end after 300 s; suffix drafting makes repeated text faster (`--no-sam` turns it off). Two rules end the thinking: `--answer-room 0 --thinking-loop-tokens 0`. Snapshots of earlier prompts are kept: `OPTC_NEMOCHONK_PREFIX_SNAP_MAX_MB=0`, `OPTC_QWEN4_COW_GDN_MAX_MB=0`
- **Proof** - `GET /v1/telemetry`: context `max_ctx`, slots `effective_max_slots` and `active_slots`, KV `kv_mode`, drafting `batch_spec_accepted`, card memory `vram_used_mib`; `draft_n_accepted` in `timings`. Above one slot the start line `Continuous Batching: ON (max_slots=.., kv_pages=.. [.. tok], ... kv_mode=<n>` gives the granted slots and the pool. On Qwen 4 the `kv_mode` label also reads `K8V8 Lossless` with `--kv-mode bf16`: use the number in the start line. N-gram table of Qwen 4: start line `Attached Host-RAM PLE`; it is in host memory by design. Expert placement: no such output found
- **Levers** - one agent: drafter, then `--sam`. Many agents: slots, then `--kv-mode`
- **Quality** - control: `--kv-mode bf16`, on Nano with `OPTC_NANO_FP8_DSA=0`, because the index keys of the attention are FP8 by default. `--prefill-idx-group` is 2, and only 1 is exact
- **Published** - RTX 5090, power not stated: Qwen 4 643.0 tok/s on its quality set, 416.6 without drafting; Nano 550.1 and 424.6 with a 2.12-bit pack
- **Failures** - HTTP 429: the queue is full, raise `--max-queue`. HTTP 503: a request waited too long, raise `--queue-timeout`

### Lumenfold

- **Documented, not run here** - every flag, from the README at `main` 3e38b82
- **Build** - `cmake -S csrc -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLUMENFOLD_CUDA_ARCHS=120a`, then `cmake --build build --target sinfer-serve sinfer_shared -j8`, with CUDA 13.0
- **Model file** - `PYTHONPATH=. python3 -m lumenfold.serve.convert.qwen4exp.checkpoint --model <NVFP4 folder> --dflash-model $DRAFT --out <file>.lumenfold`
- **Support check** - the model matrix of the README; of the four models Qwen 4 and GLM. GLM has its own converter, `python3 -m lumenfold.serve.convert.glm5_next.convert --gguf <first shard> --frontend <folder> --out <file>.lumenfold`, drafts with `--spec mtp --draft-tokens <1 to 5>` without `--spec-adaptive`, and needs `--host-moe-layers N|auto|all` when the file is larger than the card
- **Muse Glimmer 1.5** - flagship family `muse_glimmer`. Convert: `PYTHONPATH=. python3 -m lumenfold.serve.convert.muse_glimmer.convert --model <Muse-Glimmer-1.5-30B-NVFP4 dir> --dflash-model <NVFP4-assistant dir> --out <file>.lumenfold`; expects ModelOpt `MIXED_PRECISION` (NVFP4 MLPs plus W4A16_NVFP4 attention and head); source safetensors 17,401,429,896 + 1,870,223,840 B; no published `.lumenfold` found; exact output size not published
- **One agent, Muse Glimmer** - `env $P6 ./build/lumenfold-engine <file>.lumenfold --host 127.0.0.1 --port 5094 --control-port 5095 --no-ablation --max-model-len 1048576 --max-num-seqs auto --kv-cache-dtype nvfp4 --kv-capacity auto --elastic-kv --kv-admission ondemand --spec dflash --draft-tokens 15 --spec-adaptive --max-pending-requests 128 --pending-timeout-ms 3600000`
- **Published, Muse Glimmer** - RTX 5090 32 GiB (sm_120a), power not stated, NVFP4, DFlash-2: conv T=0 low 316.8 tok/s (164 prompt / 512 output); conv T=0.6 276.4; Agent_28K_T1.0 266.0; prose 218.3; structured JSON 893.6; verbatim copy 1,124.9; 1K 303.7, 8K 271.0, 32K 228.8, 64K 199.6, 172K 209.8; B=2/4/8 1,578.5 / 2,406.8 / 4,808.8; 135K needle PASS; 6/6 bit-exact
- **WSL2** - requires Linux/WSL2; under WSL2 oversized host or media budgets can hit Windows page-locked limits

```bash
env $P6 ./build/lumenfold-engine $MODEL --host 127.0.0.1 --port 5094 --control-port 5095 --no-ablation \
  --max-model-len 1048576 --max-num-seqs auto --kv-cache-dtype fp8 --kv-capacity auto --elastic-kv \
  --kv-admission ondemand --spec dflash --draft-tokens 7 --spec-adaptive --max-pending-requests 128 \
  --pending-timeout-ms 3600000
```

- **Many agents** - the same launch: `--max-num-seqs auto` gives up to 128 slots. Each request can use the full context, and all share one KV pool
- **Wrong defaults** - no drafting without `--spec`; a file that removes refusals is applied when the pack contains one (`--no-ablation` turns it off); a request that is not admitted within 30 s ends (`--pending-timeout-ms`). Repeated prompt parts are reused: `--no-prefix-reuse`. `--spec mtp` on GLM drafts for one active request: `--spec-max-lanes all`
- **Proof** - `max_model_len`, `max_num_seqs`, `active_lanes` and `queued_requests` in `/v1/control/telemetry` on port 5095; drafting: `speculative=` in the log line `[req N] done`, or `drafted_tokens` and `accepted_tokens` with `--request-log-jsonl <file>`. Expert placement: no such output found
- **Levers** - one agent: `--draft-tokens`. Many agents: `--kv-cache-dtype nvfp4`. DFlash drafts at most 7 tokens up to 32 requests, 3 up to 64 and none above: `--spec-max-lanes`, `LUMENFOLD_DFLASH_MAX_SPEC_TOKENS`
- **Quality** - NVFP4 weights: the quality set decides. The default `--moe-route auto` changes the precision of the experts under load: BF16 activations below 64 columns per round, 4-bit activations from 64 columns, for example 8 requests with 8 columns each. Run the quality set at the winning level too. Control: `--moe-route w4a16` with `LUMENFOLD_QWEN4_PREFILL_A16=1 LUMENFOLD_QWEN4_DECODE_W8A8=0`, slower in wide rounds; `--moe-route marlin` uses BF16 activations at every width. Dense layers stored in 8 bits are computed in 4 bits on this card; `LUMENFOLD_QWEN4_PREFILL_A16=1` turns this off. Prompt attention uses FP8 queries and keys: `LUMENFOLD_PROMPT_ATTENTION_FP8_QK=0` gives BF16. KV control: `--kv-cache-dtype bf16`
- **Published** - Qwen 4, RTX 5090, power not stated: 464.9 tok/s conversation, 390.2 prose, 1,023.3 JSON; in total 1,351.6 at 16, 1,923.5 at 32 and 2,159.7 at 64. No speed above 114,447 tokens of context

### Gravel

- **Documented, not run here** - every option, from the README and `docs/spec/settings.md`. This is `acvcmaster/gravel`; `reterret/gravel-engine` is another project
- **Build** - `cargo build --release` with `nvcc` on the path. Model file: `acvcmaster/Qwen4-35B-A3B-Gravel`, 44.4 GiB with the drafter
- **Support check** - `./target/release/gravel doctor --pack $MODEL`; only Qwen 4
- **One agent** - `env $P6 ./target/release/gravel serve --pack $MODEL --gpu 0 --context 262144 --slots 1 --drafter dflash2 --gpu-experts 100% --ngram-table ram`
- **Context** - the option accepts at most 262,144: record a fallback result
- **Many agents** - `--slots $N` without `--drafter`, at most 8: record the limit. Drafting works only with one slot. Each slot has its own KV, 21.1 KB per token
- **Wrong defaults** - context 32,768; one slot; no drafting; the n-gram table is read from the SSD. `--snapshots` keeps earlier prompts: set it to 0. Omitted request fields get effort high, temperature 1, `top_p` 0.95 and `top_k` 20: send them
- **Proof** - `gravel doctor --settings` prints every setting and its source; a setting that cannot be met stops the start. `GET /metrics`: drafting `gravel_draft_accepted_tokens_total`, placement `gravel_tier_allocation_experts` and `gravel_expert_hits_total`, slots `gravel_slots_total`, context `gravel_kv_cells_total`
- **Levers** - one agent: `--drafter dflash2` against `mtp` → `--dense int8`. Many agents: slots
- **Quality** - the effect of `--dense int8` is not measured by the publisher; control: `--dense bf16`
- **Published** - RTX 5070 with overclocked memory, experts partly in host memory, `--dense int8`, DFlash2: 162 tok/s prose, 171 code, 321 structured. No value for many agents

### Refresh the register

About 30 minutes. No single source lists every engine: do every step.

1. **Model card** - its section on running the model, and the model tree for formats that only one engine reads
2. **Catalogues** - https://better-engines.online/api/engines, https://better-engines.online/hardware/rtx-pro-6000-blackwell-max-q, https://llamaperf.com/gpu/rtx-pro-6000-blackwell, https://llamaperf.com/engine
3. **GitHub topics** - `llm-inference`, `inference-engine`, `blackwell`, sorted by last update; for each topic open the first two pages of each language filter: C++, Rust, Python, Cuda. The pages change every day: a row does not go because its engine is no longer on them
4. **Search** - `<model> inference engine RTX PRO 6000 tok/s`, then `<engine> <model> GitHub` for each unknown name
5. **Every TEST and WATCH engine** - `releases.atom`, `commits.atom` and README; search for `sm_120`, `WSL`, `llama.cpp` and the model; check the WATCH event. Steps 2 to 4 do not return these engines, so open their pages directly:
   - **TEST** - https://github.com/the-kaitchup/kaiLLM, https://github.com/kvcache-ai/ktransformers, https://github.com/PcificLtd/perence
   - **WATCH** - https://github.com/ztxz16/fastllm, https://github.com/hadrian-labs/aether, https://github.com/modular/modular (MAX), https://github.com/InternLM/lmdeploy, https://github.com/microsoft/onnxruntime-genai, https://github.com/mgorshkov/tinycoder-inference, https://github.com/igorls/ninfer, https://github.com/itsthecsguy/loopy, https://github.com/Marco-Lu2508/fLLM, https://github.com/Rccrd12/mantissa, https://github.com/kacper-daftcode/vLLM-Moet, https://github.com/shykrox/sm120-engine, https://github.com/yasakani-dev/yasakani, https://github.com/selimsengil/ssdamn, https://github.com/siriwiz/wizza-engine, https://github.com/legendarylolo318-cloud/Icarus-engine, https://github.com/CanadaApollo6/M3TiS
   - **SKIP** - https://unsloth.ai/docs/desktop, https://github.com/peonist-ai/halogen-flash-server, https://github.com/AlienTekOrigin/Pyroclast, https://github.com/DeeStiz/quench, https://github.com/YusenZhang0601/tllm, https://github.com/narwhal-inference/Narwhal, https://github.com/openvinotoolkit/openvino.genai, https://github.com/ductruongvu23/qwen-blackwell-engine, https://github.com/labastov/basalt-avx, https://github.com/Hexue3/hot-context, https://github.com/Jaykumar122/winInfer, https://github.com/shantanugoel/tenyak, https://github.com/Nevern1y/Basalt-Ampere-Next, https://github.com/FahadAlAlawi/Basalt-RTX40, https://github.com/JakeATX/llamAmpere, https://github.com/sangharshadhyeta/Strata-HotRod, https://github.com/kiriforge/strata-hrx-loom, https://github.com/SergiioB/xe-serve, https://github.com/nxtlvlyt/b-line, https://github.com/josehr983/asymarc-nano, https://github.com/urakozz/intel-arc-inference-server, https://github.com/G0ldd1/ruby-gfx906, https://github.com/SnowLLM/SnowLLM, https://github.com/Bullobis/hybrid-engine, https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
6. **Verdict** - open the repository before a verdict, then take the first line that applies:
   - **No row** - it runs none of the four models, or it is neither an engine nor a serving program by the row rule of the engine table. Search the README of every repository from steps 2 to 4 for `NemoChonk`, `Mistral 5 Nano`, `Qwen4`, `Qwen 4`, `DeepSeek-V4.1` and `GLM-5.3-Flash`, then read each hit: a comparison table also names models. `qwen4exp` alone is no proof, because Qwen3.8-Flash-Next uses the same architecture name. For a program with a row that names no model, open its model list or source; a serving program without a model list runs the models of the engines that it uses. Remove a WATCH row that runs none of the four
   - **SKIP** - a serving program, a copy of another engine without a real change, an inactive engine (no commit for three months; Star Colonel, 2026-12-25), or an engine written only for hardware or an operating system that this workstation does not have. A missing sm_120 build alone is WATCH
   - **TEST** - own compute kernels, Linux without Docker, sm_120, at least one of Mistral 5 Nano, Qwen 4 35B-A3B, DeepSeek V4.1 Flash or GLM-5.3-Flash, a published speed on one Blackwell card (sm_120), and a written launch section in this register (Star Colonel, 2026-12-25)
   - **WATCH** - one of these is missing or unproven; name the event that changes it
7. **Update** - version, date, changed flags, new failures. After a run, move its flags to **Run here**

## Verify

A result counts only when every row has one line of evidence beside the CSV. The engine section names the line.

| Property | Pass |
|---|---|
| Version and build | engine version or commit, build revision |
| Context | the server reports the requested number |
| Slots | the server runs at least the tested number of requests; none waits or is preempted |
| Placement | every expert on the card, or the planned host share |
| CUDA graphs | on, or off because the load ladder needed it (recorded) |
| Drafting | acceptance above 0, or drafting off on purpose |
| KV format | the planned format |
| Precision | no approximate setting is on |
| Warm state | round 1 is close to rounds 2 and 3 |

Without a log line use an indirect check: VRAM before and after loading for placement, a near-1M prompt for context, level 2 against level 1 for slots, level 1 with drafting on against off for drafting.

## Traps

- **GPU booking library** - `/etc/ld.so.preload` loads `libgpubooking.so` into every process. The version before 2026-12-20 returned a private libcuda handle from `dlopen`, and CuTe-DSL kernels stopped in `cuda_dialect_init_library_once` with `cudaErrorUnknown` (999), seen on vLLM. Since the booking library of 2026-12-20 (`/usr/local/lib/gpubooking/libgpubooking.so`) vLLM 0.35.0rc1.dev648 serves the Qwen 4 FP8 build with the booking check active, 0 `cudaErrorUnknown` (2026-12-23). SGLang and TensorRT-LLM: not tested. Book the GPU through the hub and start without a forwarder; never bypass the booking check, never edit the preload file. If the error returns, report it to the hub owner
- **Without CuTe-DSL** - the helper folder `no-cutedsl-cuda-quant` of the [Nano recipe](../models/mistral-5-nano.md) makes vLLM use kernels without CuTe-DSL. The Nano speeds of 2026-12-24 were measured with it, because error 999 was expected from the earlier records; no Nano log contains the error. Three later starts ran without the folder and with `b12x`: 2026-12-24 23:56 with 12 slots, and two on 2026-12-25 with 16 slots. The logs name `B12xMxfp8LinearKernel` and have no error 999; a prompt of 1,034,999 tokens and 60 of 60 questions were answered correctly. This is no proof for every CuTe-DSL kernel. The preload file named the booking library of 2026-12-20 on that day; the vLLM logs do not list loaded libraries. The folder does not change or bypass the booking library
- **Forwarder** - not to be used again. The Qwen 4 measurements of December 2026 ran with an `LD_PRELOAD` library that exports only `dlopen` and bypasses the booking check (E01-H13). The booking library of 2026-12-20 makes it unnecessary for that vLLM version
- **Docker** - the socket proxy refuses `--gpus all` with `HostConfig field is not allowed: DeviceRequests`, and device passthrough, privileged mode, host path mounts and other runtimes by name. Pulling images works
- **Without Docker GPU access** - install natively. Two other routes: an exported image run through its own `ld-linux-x86-64.so.2` with `PYTHONNOUSERSITE=1` and the host driver libraries first (vLLM started, then failed with error 999 under the booking library before 2026-12-20; no repeat with the newer library is recorded), or a Linux Docker daemon with the NVIDIA runtime
- **Two cards** - WSL2 has no transfer between cards. A second card adds memory; it adds speed only when it takes experts out of host memory
- **Prefix cache damage** - driver 596.72 returned damaged cache state on vLLM (DEF-ENV-11): after a driver change compare one long answer with the cache on and off

## Sources

- Facts of 2026-12-24 with every URL: `tmp/workflows/engine-methodology-1224/facts/` and `tmp/workflows/engine-complete-1224/`
- Row rule of 2026-12-25: the sweeps of 2026-12-24 and 2026-12-25 covered 556 repositories from the engine API, the catalogue pages and the GitHub topic pages. The README files were searched by script for the names of the four models, and about 100 were read. The lists of the removed rows and of the repositories without a row were not kept
- Local readings: the recipes of [Qwen 4](../models/qwen4-35b-a3b.md), [DeepSeek 1017](../models/deepseek-v41-flash-1017.md), [DeepSeek 1214](../models/deepseek-v41-flash-1214.md), [GLM-5.3-Flash](../models/glm-53-flash.md) and [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md)
