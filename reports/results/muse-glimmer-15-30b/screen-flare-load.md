# Flare (Hyperflare) Muse Glimmer 1.5 30B - load ladder log

Engine: Flare 0.7.11 (`vendor/flare-0.7.11/flare/flare`), WSL2 helper `vendor/flare-0.7.11/flare-va-guard.so`. Card: RTX PRO 6000 (nvidia-smi index 1, 300 W), port 8112. Build: EXL3 6.0 bpw `models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw` + QAT NVFP4 assistant, exported by `ignition` from `vendor/hyperflare-recipes-e9ca40c4`, core at `models/Muse-Glimmer-1.5-30B-EXL3-6.0bpw-flare-core`.

Start of screen and preparation: 2026-12-26T19:36:50Z, host load 14.82 / 13.17 / 11.41, `nvidia-smi -i 1` 0 MiB used, port 8112 closed, `gpu_holders.sh` only pre-existing btop-web (444), booking 260 hard on the PRO 6000 to 2026-12-31T13:01:36Z.

## Preparation (GPU job on the PRO 6000)

### Clone and `uv sync`

- Clone: `git clone --branch feat/muse-glimmer-1p5-exl3-unified https://github.com/aktor-lab/hyperflare-recipes.git vendor/hyperflare-recipes-e9ca40c4`, then `git checkout --detach e9ca40c454a276d729d84a7e2e9efbc5c46a74b1`; HEAD = `e9ca40c454a276d729d84a7e2e9efbc5c46a74b1` (2026-12-21). Log `logs/muse-glimmer-build-flare-clone.log`; 55M; created.md line added.
- `env -u VIRTUAL_ENV uv sync` (first run): failed building `flare-heliopause` (Rust/maturin):
  `turbojpeg-sys`: `ModuleNotFoundError: No module named 'cmake'` (the only `cmake` on PATH was the broken shim `/home/lab/.local/bin/cmake`; real cmake 4.5.1 is `.venv-serve/bin/cmake`).
- Retry with `PATH=$PWD/.venv-serve/bin:$PATH`: failed in `openssl-sys v0.9.117`: `Could not find directory of OpenSSL installation, and this -sys crate cannot proceed without this knowledge.` (OpenSSL 3.6.5 headers and libs are in `/opt/conda`; no system `libssl-dev` and no `pkg-config`).
- Retry with `OPENSSL_DIR=/opt/conda`: failed in `flare-helios` and `flare-selene` build scripts: `Could not find \`protoc\`. If \`protoc\` is installed, try setting the \`PROTOC\` environment variable ...` (protoc 3.13.0 is at `.venv-serve/lib/python3.12/site-packages/torch/bin/protoc`).
- Working command (final run, 19:40:50Z to 19:42:53Z, exit 0, log `logs/muse-glimmer-build-flare-sync.log`):
  `cd vendor/hyperflare-recipes-e9ca40c4 && env -u VIRTUAL_ENV OPENSSL_DIR=/opt/conda PROTOC=/home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/lib/python3.12/site-packages/torch/bin/protoc PATH="/home/lab/workspace/learning/projects/gpu-benchmark/.venv-serve/bin:$PATH" uv sync`
- Resolved and installed: 105 packages, `torch==2.14.1+cu132`, `torchvision==0.29.1+cu132`, `transformers==5.23.0`, `triton==3.8.0`, `flashinfer-python==0.7.3` from `local-inference-lab/flashinfer` main `94cd1e3c`, `ignition` and `flare-heliopause` from `NVIDIA/hyperflare-inference` main `4264e26a59b5caa3ae2aa060593dd0df33880ec1` (the recipe branch's companion pin is `fa06ae29d`; `pyproject.toml` tracks `main`). `du -sh vendor/hyperflare-recipes-e9ca40c4` 7.5G; created.md line added via `flock`.
- Assistant copied: `cp -a models/meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw/assistant` at 19:41:23Z, 1.8G.

### `ignition export` attempts

Acquire-plan 3.6 command:
`env -u VIRTUAL_ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 uv run ignition export /home/lab/workspace/learning/projects/gpu-benchmark/models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw --gpus 0 --mtp-draft-tokens 15 --no-mtp-adaptive-verification --speculative-graph-budget 16 --kv-cache-dtype fp8 --max-concurrency 16 --context 1048576`
Log: `logs/muse-glimmer-build-flare-exl3-6.0bpw.log`.

| Attempt | Time (UTC) | Context / flags | Outcome | Exact error text |
|---|---|---|---|---|
| 0 | ~19:44:50Z | acquire-plan command as written, includes `--context 1048576` | refused at argument parsing (EXIT=2), port/GPU not touched | `ignition export: error: unrecognized arguments: --context 1048576` |
| 1 | 19:45:14Z | same minus `--context` (recipe context 262,144) | failed in Load weights (EXIT=5) | `error: preparation failed: RuntimeError: b12x.loader native build failed:` / `/usr/bin/ld: cannot find -lcuda: No such file or directory` / `collect2: error: ld returned 1 exit status` |
| 2 | 19:45:45Z | attempt 1 + `CUDA_HOME=/usr/local/cuda LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs CPATH=/usr/local/cuda/include` | failed in Load weights (1.2 s, EXIT=5) | `error: preparation failed: RuntimeError: io_uring bounce support is unavailable: install liburing development headers and pkg-config` |
| 3 | 19:46:45Z | attempt 2 + `ulimit -l 8192` (RLIMIT_MEMLOCK < 16 MiB selects the recipe's own `_SafetensorsWeightSession` mmap fallback; the host has `liburing.so.2` but no `liburing.h` and no `pkg-config`) | weights loaded (13.4 s), graph catalog 131.4 s, kernel tuning 231.6 s; failed in Compile model forwards 0/34 (EXIT=5) | `error: preparation failed: RuntimeError: failed to prepare compiled forward prefill2048` |
| 4 | 19:54:14Z | attempt 3 + `--verbose` | failed in Compile model forwards 0/34 (EXIT=5); trace shows cause | `torch._dynamo.exc.UserError: Could not extract specialized integer from data-dependent expression u32 (unhinted: u32).  (Size-like symbols: u32)` / `Caused by: _write_op( # flashinfer/experimental/b12x/attention/paged_kv_write/api.py:120 in run ... api.py:134 in _resolve_fake_plan)` / `RuntimeError: failed to prepare compiled forward prefill4096` / `error: preparation failed: RuntimeError: failed to prepare compiled forward prefill4096` |
| 5 | 19:57:06Z | attempt 3 + `--no-compile` (skips compiled forwards; flashinfer main `94cd1e3c` of 12-26 introduced the paged_kv_write fake-op guards) | failed in Warm serving graphs 14/52 (EXIT=5) | `error: preparation failed: ValueError: mutable buffers k_cache and v_cache must not overlap` (also from the 12-25/26 flashinfer #770 overlap guard; the recipe's k_cache and v_cache are non-overlapping regions of one shared backing allocation) |
| flashinfer pin | 19:59:17Z | `uv pip install --python .venv/bin/python --no-deps --reinstall "flashinfer-python @ git+https://github.com/local-inference-lab/flashinfer.git@98971d932b0a7ef866b14dd0277a17af4f9cac2b"` (last main commit before the 12-25 13:52 hardening batch that contains #770) | exit 0, 1m00s; installed `flashinfer-python 0.7.3 @ 98971d932b0a` | - |
| 6 | 20:01:09Z | attempt 3 + `uv run --no-sync` with flashinfer `98971d932b0a` (compiled forwards on) | **succeeded** at 20:13:45Z (12 m 37 s, EXIT=0) | `Exported cache entry: /home/lab/.cache/flare/cores/models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw/gb202-tp1-202612262013` |

Attempt 6 working command:
`cd vendor/hyperflare-recipes-e9ca40c4 && ulimit -l 8192; env -u VIRTUAL_ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDA_HOME=/usr/local/cuda LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs CPATH=/usr/local/cuda/include uv run --no-sync ignition export /home/lab/workspace/learning/projects/gpu-benchmark/models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw --gpus 0 --mtp-draft-tokens 15 --no-mtp-adaptive-verification --speculative-graph-budget 16 --kv-cache-dtype fp8 --max-concurrency 16`

Attempt 6 phases: Load weights 5.2 s, Load NVFP4 draft weights 1.0 s, Allocate model state 1.1 s, Construct graph catalog 77.3 s, Prepare and tune kernels 84.7 s, Compile model forwards 34/34 286.9 s, Warm compiled forwards 34/34 151.4 s, Warm serving graphs 52/52, Prepare serving graphs 43.3 s, Export native core 67.5 s; 52 graphs, 2918 kernels in 2469 modules (78.85 MiB cubin data); rank 0 23.72 GiB; `Verify and publish rank 0 data: 24505821280 source bytes verified`.

### `ignition convert` and placement under `models/`

- Command: `cd vendor/hyperflare-recipes-e9ca40c4 && env -u VIRTUAL_ENV uv run --no-sync ignition convert /home/lab/.cache/flare/cores/models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw/gb202-tp1-202612262013 --output /home/lab/workspace/learning/projects/gpu-benchmark/models/Muse-Glimmer-1.5-30B-EXL3-6.0bpw-flare-core`
- Outcome: refused (EXIT=2) at 20:13:48Z, exact error: `error: core is already in directory form`
- Working alternative: `cp -a /home/lab/.cache/flare/cores/models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw/gb202-tp1-202612262013 models/Muse-Glimmer-1.5-30B-EXL3-6.0bpw-flare-core` at 20:13:54Z, 23G. `flare inspect` verifies the copy: context 262,144 tokens, prefill chunk 4,096, concurrency 16, deployment `gb202-tp1`, speculation widths 1 and 16, publisher `local-development` (development key fingerprint `68631a6d7b7d06e7380c461b48107d5df6290055ee0ecfb0bf9577fb787aaf37`), sampling defaults temperature 1.0, top_p 0.95, top_k 64, min_p 0.0, all request ranges "fixed".

### Context result (1,048,576 refused at export)

- `--context 1048576` is not an option of `ignition export` in the resolved `ignition` (`4264e26a`; it was not present at `fa06ae29` either: no commit of `NVIDIA/hyperflare-inference` defines `--context`; the companion README's `--context` flag does not exist in this CLI). The recipe `hyperflare_recipes/recipes/muse_glimmer/recipe.py` of `e9ca40c4` declares `context=262144` and `bootstrap.py` accepts 128 to 1,048,576 from the recipe's declared context; no recipe parameter group or config key changes it.
- `flare run 0.7.11` has no context flag either; the core fixes the context. `flare inspect` and `/v1/models` report `max_model_len` 262,144.
- Load ladder consequence: the core offers only context 262,144. Contexts 1,048,576, 786,432, 655,360 and 524,288 are not selectable by this export and were not tried; 262,144 (the fourth fallback context of the plan) loaded on the first start. 131,072 was not tried (262,144 is larger and loaded). This is a fallback-context result.

## One-agent launch at context 262,144 - LOADED

- Gate check: 2026-12-26T20:14:55Z, host load 7.35 / 9.95 / 11.79, `nvidia-smi -i 1` 0 MiB used, port 8112 closed, `gpu_holders.sh` only pre-existing btop-web. Booking 260 hard on the PRO 6000.
- Command (log `logs/muse-glimmer-flare-one.log`):
  `env -i HOME=$FLARE/home PATH=/usr/bin:/bin LANG=C.UTF-8 LD_PRELOAD=$FLARE/flare-va-guard.so CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_MAX_CONNECTIONS=32 $FLARE/flare/flare run $MODEL --publisher-keys /home/lab/.config/flare/development-publisher.json --dangerously-approve-key 68631a6d7b7d06e7380c461b48107d5df6290055ee0ecfb0bf9577fb787aaf37 --dangerously-accept-publisher local-development --verify-weights --deployment gb202-tp1 --gpus 0 --max-concurrency 1 --scheduler-policy interactive --kv-cache-limit memory --kv-cache-extend off --no-advertise --host 127.0.0.1 --port 8112`
  with `FLARE=/home/lab/workspace/learning/projects/gpu-benchmark/vendor/flare-0.7.11`, `MODEL=/home/lab/workspace/learning/projects/gpu-benchmark/models/Muse-Glimmer-1.5-30B-EXL3-6.0bpw-flare-core`.
- Flag note: `flare run 0.7.11` has no `--kv-cache-dtype` option (`flare run --help`); KV format is fixed at export (`ignition export --kv-cache-dtype fp8`). The prompt's `--kv-cache-dtype fp8` was satisfied at export and is recorded in the core; the run command omits it.
- Outcome: **loaded**. Launched 20:14:55Z, first `/health` `{"status":"ok"}` at 20:15:25Z = **30 s** (log `Startup complete. 29.2s`). Port 8112 listening (pid 1607899).
- Load lines: `Signing key accepted for local-development.`; `Initialize GPU. GPU 0 · SM120 1.0s`; `Allocate model memory. 23.7 GiB GPU · 0.0 GiB host 0.5s`; `Load weights. 22.8 GiB 2.3s`; `Prepare kernels. 1412 kernels ... 0.6s`; `Prepare execution. concurrency 1 · 14 graphs uploaded 0.3s`; `Plan cache. per GPU: 23.72 GiB loaded · 70.11 GiB cache budget · 88256 KV pages · 1195 shared snapshot slots 0.0s`; `Allocate cache. 70.1 GiB · 11296768 KV tokens · 1195 shared snapshot slots · limited by memory 18.0s`; `Read model configuration. aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw`; `Start server. http://127.0.0.1:8112 1.3s`.
- VRAM after ready (`nvidia-smi -i 1`): 96,590 MiB used / 97,887 MiB total (Flare takes the free memory for its KV pool; 300 W limit, 70.64 W idle). Host load at start 7.35 / 9.95 / 11.79.
- No error.

## Re-export for 32 slots (attempt 7)

- The attempt 6 core was exported with `--max-concurrency 16` (acquire-plan command; README RTX PRO 6000 auto profile). `flare run --max-concurrency 32` on that core was refused (see many-agents attempt 1): `Error: runtime concurrency must be 1 through the captured maximum 16`. Flare's engine limit is 32 (register).
- Attempt 7 (20:27:26Z to 20:38:38Z, EXIT=0): the attempt 6 working command with `--max-concurrency 32` in place of 16; `Exported cache entry: /home/lab/.cache/flare/cores/models/aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw/gb202-tp1-202612262038`. Phases: Load weights 5.9 s, Load NVFP4 draft weights 0.7 s, Allocate model state 1.2 s, Construct graph catalog 73.1 s, Prepare and tune kernels 60.8 s, Compile model forwards 36/36 274.1 s, Warm compiled forwards 36/36 111.7 s, Warm serving graphs 57/57, Prepare serving graphs 45.1 s, Export native core 64.5 s; 57 graphs, 2980 kernels in 2556 modules. `flare inspect`: context 262,144 tokens, prefill chunk 4,096, concurrency 32 requests, deployment `gb202-tp1`, speculation widths 1 and 16.
- Placement: old core (max concurrency 16) moved to trash with `trash-put`; 32-concurrency core copied with `cp -a .../gb202-tp1-202612262038 models/Muse-Glimmer-1.5-30B-EXL3-6.0bpw-flare-core` (23G). The cache entry `gb202-tp1-202612262013` (16 concurrency) remains under `~/.cache/flare/cores/`. One-agent sequence (probes, warm-up, ladder, quality, codegen) ran on the 16-concurrency core; many-agents sequence ran on the 32-concurrency core. Both have the same weights, context, fp8 KV, sampling and flags; only the captured concurrency ceiling differs. Consistency check: many launch level 1 (same 32-core) warm rounds 472.5 and 471.6 tok/s vs 473.5 and 472.7 on the 16-core one-agent ladder.

## Many-agents launch at context 262,144 - LOADED (attempt 2, 32 slots)

- Attempt 1 (refused): 2026-12-26T20:26:51Z, gate passed (host load 14.62 / 9.70 / 10.32, `nvidia-smi -i 1` 0 MiB, port 8112 closed, holders btop-web only), command as in attempt 2 below on the 16-concurrency core. Port never opened; process exited immediately. Exact error: `Error: runtime concurrency must be 1 through the captured maximum 16` (log `logs/muse-glimmer-flare-many.log`).
- Attempt 2 gate check: 2026-12-26T20:39:08Z, host load 10.29 / 13.20 / 12.51, `nvidia-smi -i 1` 0 MiB used, port 8112 closed, `gpu_holders.sh` only pre-existing btop-web.
- Command (log `logs/muse-glimmer-flare-many.log`):
  `env -i HOME=$FLARE/home PATH=/usr/bin:/bin LANG=C.UTF-8 LD_PRELOAD=$FLARE/flare-va-guard.so CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_MAX_CONNECTIONS=32 $FLARE/flare/flare run $MODEL --publisher-keys /home/lab/.config/flare/development-publisher.json --dangerously-approve-key 68631a6d7b7d06e7380c461b48107d5df6290055ee0ecfb0bf9577fb787aaf37 --dangerously-accept-publisher local-development --verify-weights --deployment gb202-tp1 --gpus 0 --max-concurrency 32 --scheduler-policy throughput --kv-cache-limit memory --kv-cache-extend off --no-advertise --host 127.0.0.1 --port 8112`
- Outcome: **loaded** at context 262,144 with 32 slots and one shared KV pool. Launched 20:39:08Z, first `/health` `{"status":"ok"}` at 20:39:39Z = **31 s** (log `Startup complete. 30.0s`). Port 8112 listening (pid 1680751).
- Load lines: `Verify core. 3 signatures`; `Verify stored data. 22.9 GiB 3.0s`; `Initialize GPU. GPU 0 · SM120 0.9s`; `Allocate model memory. 24.2 GiB GPU · 0.0 GiB host 0.4s`; `Load weights. 22.8 GiB 2.2s`; `Prepare kernels. 2980 kernels ... 0.8s`; `Prepare execution. concurrency 32 · 57 graphs uploaded 0.7s`; `Plan cache. per GPU: 24.27 GiB loaded · 69.54 GiB cache budget · 85248 KV pages · 1154 shared snapshot slots 0.0s`; `Allocate cache. 69.5 GiB · 10911744 KV tokens · 1154 shared snapshot slots · limited by memory 17.5s`; `Read model configuration. aktor-lab--Muse-Glimmer-1.5-30B-EXL3-6.0bpw`; `Start server. http://127.0.0.1:8112 1.2s`.
- `/v1/models`: `flare.max_concurrency` 32, `max_model_len` 262144.
- Shared pool: 69.5 GiB, 10,911,744 KV tokens, 1154 shared snapshot slots (32 x 262,144 = 8,388,608 tokens, so 32 full contexts fit). Slots sampled every 0.15 s during a levels 8, 16, 32 x 1 run: `flare_active_requests` reached 32 (sample counts active 8: 20, 16: 34, 32: 67), `flare_pending_requests` 0 in all 129 active>0 samples, `flare_preemptions_total` 0, `flare_host_kv_pages` 0 (samples in `results/.flare-slot-samples.log`, log `logs/muse-glimmer-flare-many-slotcheck.log`).
- VRAM after ready: 96,588 MiB used / 97,887 MiB total (300 W limit, 71.02 W idle). Host load at start 10.29 / 13.20 / 12.51; at stop 8.04 / 11.07 / 11.81.
- Stop: SIGTERM at 20:41:58Z (log `Shut down server. 17.2s`), process exited 18 s later at 20:42:16Z; port 8112 closed; `nvidia-smi -i 1` 0 MiB used; `gpu_holders.sh` only pre-existing btop-web.
- No error during serving; 0 of 189 ladder requests failed; 0 of 56 slot-check requests failed.

## Load ladder summary (contexts)

| Context | Flags | Outcome | Exact error |
|---:|---|---|---|
| 1,048,576 | acquire-plan export with `--context 1048576` | refused at export (not offered by core) | `ignition export: error: unrecognized arguments: --context 1048576` |
| 786,432 | not selectable (core fixes 262,144; no `--context` flag in ignition 4264e26a or flare run 0.7.11) | not tried | - |
| 655,360 | not selectable | not tried | - |
| 524,288 | not selectable | not tried | - |
| 262,144 | export with recipe context 262,144 (attempt 6 / attempt 7); one-agent and 32-slot many-agents launches | **loaded** (30 s / 31 s); one shared pool | - |
| 131,072 | not tried (262,144 loaded) | - | - |
