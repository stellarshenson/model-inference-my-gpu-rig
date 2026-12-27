# Muse Glimmer 1.5 30B - stage 8 vLLM NVFP4 load record

Date: 2026-12-27. Campaign: `<campaign>/`. Build: `models/meta-models--Muse-Glimmer-1.5-30B-NVFP4` (17.430 GB) + `models/meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant` (1.870 GB). Engine: vLLM `0.36.0rc1.dev801+g3f73d2829`, `.venv-mistral`, RTX PRO 6000 index 1 (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`), port 8110. Launch: the multiagent winner setup of `tuning-multi.md` with the NVFP4 checkpoint and NVFP4 assistant (`--kv-cache-dtype nvfp4_swa_fp8`, `VLLM_KV_CACHE_LAYOUT=BLNHC`, `--max-num-seqs 32`, DFlash2 `num_speculative_tokens` 15, `--enable-prefix-caching`, `--max-model-len 1048576`). Driver: `quants-vllm-nvfp4.sh full full`; log `logs/muse-glimmer-vllm-nvfp4-quants-full.log`; proof `results/quants/vllm-nvfp4-proof-full.txt`.

## Load attempts

| Attempt | Context | Flags / fix | Outcome | Exact evidence or error |
|---:|---:|---|---|---|
| 1 | 1,048,576 | Tuned multiagent winner setup, NVFP4 checkpoint + NVFP4 assistant | loaded and served | `Resolved architecture: MuseGlimmerForConditionalGeneration`; `Resolved architecture: DFlash2DraftModel`; `Using max model len 1048576`; `Model loading took 18.46 GiB memory and 17.975743 seconds`; `Using BLNHC KV cache layout.`; `Expanded kv-cache recipe to cache_dtype=nvfp4, sliding_window_cache_dtype=fp8`; `Available KV cache memory: 73.34 GiB`; `GPU KV cache size: 16,712,696 tokens, Maximum concurrency for 1,048,576 tokens per request: 15.94x`; `Graph capturing finished in 16 secs, took 1.00 GiB`; `Worker startup took 303.7s: load model 15.9s, JIT warmup 0.0s, FlashInfer autotune 28.6s, CUDA graphs 15.7s` |

- The first attempt loaded at the maximum context 1,048,576; no load ladder, fallback context, KV change, or DFlash2-off diagnostic was needed.
- The NVFP4 load failure of issue 77942 on the 0.36.0 release did not appear on this nightly (`0.36.0rc1.dev801+g3f73d2829`).
- Ready 2026-12-27T07:23:30Z after 327.169 s from launch 2026-12-27T07:18:03Z; `nvidia-smi -i 1` at ready 90,772 MiB used, 62.50 C, 315 MHz; after probes 90,774 MiB used, 69.70 C; after measurements 92,910 MiB used, 83.10 C.
- Both probes answered (`What is 2+2?` -> `4`, finish stop, 1.74 s; `What is 1234*2?` -> `1234 x 2 = **2468**`, finish stop, 1.33 s); discarded 512-token warm-up ran 512 completion tokens, finish length, 2.73 s.
- Placement: `Free memory on device (93.68/95.57 GiB) on startup`; consumed 18.94 GiB (weights + non-torch), peak activation 3.29 GiB, CUDAGraph 1.00 GiB; no `--cpu-offload-gb`; dense model. Kernels: 155 `HummingNvFp4LinearKernel`, 104 `FlashInferCutlassNvFp4LinearKernel`, vision 150 `FlashInferCutlassMxfp8LinearKernel`; attention 13 layers `FLASHINFER [kv_cache=nvfp4]`, 39 layers `FLASHINFER [kv_cache=fp8]`; drafter 22 `HummingNvFp4LinearKernel`, attention 5 layers `FLASHINFER [kv_cache=fp8]`.
- Warnings as in the BF16 screen and tuning: `FlashInfer's precompiled kernels are missing or do not match flashinfer-python 0.7.7`; `Auto-initialization of reasoning token IDs failed`; `Draft model DFlash2Qwen3ForCausalLM does not support external multimodal embeddings`; `Raising encoder_cache_size from 8192 to 76800 tokens so one video item fits`; `[Flashinfer]: Error querying CC state: Not Supported`; `Using FlashInfer for draft model non-causal attention`. No CUDA error 999, illegal memory access, out-of-memory error, or failed request.
- Server stopped: SIGTERM 2026-12-27T07:35:55Z, exited 07:35:57Z; port 8110 closed; `nvidia-smi -i 1` 0 MiB used; `src/scripts/gpu_holders.sh` only the pre-existing `btop-web`.

DONE
