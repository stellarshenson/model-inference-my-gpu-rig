# vLLM Muse Glimmer 1.5 30B - load ladder log

Engine: vLLM 0.36.0rc1.dev801+g3f73d2829 (.venv-mistral). Card: RTX PRO 6000 (nvidia-smi index 1), port 8110.
Start of screen: 2026-12-26T18:38:50Z, host load 7.18 / 16.91 / 17.08, nvidia-smi -i 1 memory.used 0 MiB, port 8110 closed, hub holders empty, hard booking 260 on PRO 6000 to 2026-12-31T13:01:36Z.

Environment note: the block of docs/recipes/shared/toolchain-env.md was exported first, and `~/.cache/pyinc` exists, but `~/.cache/conda/envs/cudabuild/bin` does not exist on this host (no nvcc, no gcc there; only lib, targets, share remain). The vLLM start for `.venv-mistral` recorded in docs/recipes/models/mistral-5-nano.md Setup 4 uses `CUDA_HOME=/usr/local/cuda CC=gcc CXX=g++`, `CPATH=$HOME/.cache/pyinc:$CUDA_HOME/include`, `LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs`, `PATH=$PWD/.venv-mistral/bin:$CUDA_HOME/bin:$PATH`; that exact block was used (nvcc 13.5.79, gcc 13.3.0, torch 2.14.0+cu130). `VLLM_WSL2_ENABLE_PIN_MEMORY=1` and `VLLM_ENGINE_READY_TIMEOUT_S=3600` exported.

## Attempt 0 (launch command quoting error, not an engine failure)

- Time: 2026-12-26T18:39:26Z
- Context: 1,048,576; flags: `--max-model-len 1048576 --max-num-seqs 1 --generation-config auto --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --speculative-config '{"method":"dflash","model":".../models/meta-models--Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15}' --host 127.0.0.1 --port 8110 --enable-prefix-caching`
- Outcome: start refused; port never opened; process exited before model load.
- Exact error text:
  `vllm serve: error: argument --speculative-config/-sc: Value method:dflash cannot be converted to <function loads at 0x7bd290cd7ec0>.`
- Cause: the inline `bash -c` string lost the single quotes around the JSON (`{"method":"dflash",...}` arrived as bare `{method:dflash,...}`). Relaunched with quotes preserved (attempt 1). Also printed: `FlashInfer kernels are disabled: flashinfer-cubin is not installed and nvcc (CUDA_HOME, CUDA_PATH, PATH or /usr/local/cuda) or ninja (PATH) is missing.` because attempt 0 still had CUDA_HOME at the empty cudabuild env.

## Attempt 1 (one-agent launch, context 1,048,576) - LOADED

- Time: launched 2026-12-26T18:40:05Z; ready 2026-12-26T18:52:51Z (766 s to first HTTP 200 on /v1/models).
- Command: `.venv-mistral/bin/vllm serve models/meta-models--Muse-Glimmer-1.5-30B --served-model-name muse-glimmer-1.5-30b --max-model-len 1048576 --max-num-seqs 1 --generation-config auto --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --speculative-config '{"method":"dflash","model":".../models/meta-models--Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15}' --host 127.0.0.1 --port 8110 --enable-prefix-caching` with the environment of Mistral Setup 4 + `VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_ENGINE_READY_TIMEOUT_S=3600`. Log: `logs/muse-glimmer-vllm-one.log`.
- Outcome: loaded at context 1,048,576. `Resolved architecture: MuseGlimmerForConditionalGeneration` (drafter `DFlash2DraftModel`), `Using max model len 1048576`, `Model loading took 61.36 GiB memory and 27.544952 seconds`, `Using LBNHC KV cache layout.`, `GPU KV cache size: 1,935,248 tokens, Maximum concurrency for 1,048,576 tokens per request: 1.85x`, `Graph capturing finished in 2 secs, took 0.16 GiB`, `Application startup complete.`
- Startup time: 766 s total; `Worker startup took 714.2s: load model 25.5s, JIT warmup 0.1s, FlashInfer autotune 3.2s, CUDA graphs 1.8s`; the rest was the first-use FlashInfer `topk` JIT compile (643 s: `flashinfer.jit: Building JIT module topk; this can take several minutes on first use` from 18:42:05Z to 18:52:27Z, compiling for `sm_120f`). This is the first vLLM start on this host since the cache was rebuilt; later starts reuse the module.
- VRAM: PRO 6000 90,566 MiB used / 6,873 MiB free after ready (nvidia-smi -i 1). Host load at start 7.18 / 16.91 / 17.08; at ready 11.30 / 11.29 / 13.31.
- KV format: `--kv-cache-dtype auto` -> log names `kv_cache_dtype=auto`, `dtype=torch.bfloat16` (BF16 KV). `--generation-config auto` loads the checkpoint `generation_config.json` (temperature 1.0, top_p 0.95, top_k 64) as request defaults; bench and quality requests send temperature 0, which vLLM treats as greedy (`top_p` forced 1.0).
- No error at 1,048,576 with BF16 KV, so no load-ladder tuning was needed. Subsequent fallback contexts were not tried.
- Stop: SIGTERM at 20:10:54Z (load 12.57 / 11.00 / 11.54); process exited in 6 s, port 8110 closed, `gpu_holders.sh` only lists pre-existing btop-web, nvidia-smi -i 1 0 MiB used.
## Attempt 2 (many-agents launch, context 1,048,576, --max-num-seqs 32) - LOADED

- Time: launched 2026-12-26T19:11:06Z; ready 2026-12-26T19:13:03Z (117 s; FlashInfer `topk` module already compiled in the cache from attempt 1).
- Command: same as attempt 1 with `--max-num-seqs 32` in place of `--max-num-seqs 1`; log `logs/muse-glimmer-vllm-many.log`.
- Outcome: loaded at context 1,048,576 with 32 slots and one shared KV pool. `Resolved architecture: MuseGlimmerForConditionalGeneration` (drafter `DFlash2DraftModel`), `Using max model len 1048576`, `Model loading took 61.36 GiB memory and 18.551134 seconds`, `Using LBNHC KV cache layout.`, `Available KV cache memory: 30.42 GiB`, `GPU KV cache size: 1,874,475 tokens, Maximum concurrency for 1,048,576 tokens per request: 1.79x`, `Graph capturing finished in 12 secs, took 0.96 GiB`, `Worker startup took 87.7s: load model 16.4s, JIT warmup 0.0s, FlashInfer autotune 2.0s, CUDA graphs 11.6s`. `non-default args` shows `'max_num_seqs': 32`.
- Shared pool: 32 concurrent requests ran with `Running: 32 reqs`, 0 preemptions (`vllm:num_preemptions_total` 0.0); slots were not halved. The 1.79x figure is the full-context (1,048,576 tokens per request) capacity; the 32 ladder requests are short and share the pool.
- VRAM: PRO 6000 90,698 MiB used / 6,741 MiB free after ready. Host load at start 12.89 / 11.15 / 11.58; at stop 10.63 / 10.64 / 11.30.
- No collision with issue 75912 (DFlash2 warm-up illegal memory access) at `--max-num-seqs 1` or `32`.
- Stop: SIGTERM at 20:14:36Z; exited in 6 s; port 8110 closed; `gpu_holders.sh` only lists pre-existing btop-web; nvidia-smi -i 1 0 MiB used.
