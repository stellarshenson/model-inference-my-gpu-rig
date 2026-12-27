# Basalt Muse Glimmer 1.5 30B - load ladder log

Engine: Basalt 0.11.0 (commit 14a54d7236), binary `vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64/bin/basalt`. Build: `models/Muse-Glimmer-1.5-30B-MXFP8.basalt`, 32,362,396,252 B (30.14 GiB; MXFP8 8-bit pack converted from Meta BF16 in stage 5, includes DFlash-2 drafter 1.74 GiB and vision tower 1.62 GiB). Card: RTX PRO 6000 Blackwell Max-Q Workstation Edition (nvidia-smi index 1, 300 W), port 8111. `CUDA_VISIBLE_DEVICES` unset for Basalt (`--gpu` uses nvidia-smi numbers).

Gate check: 2026-12-26T19:16:37Z (20:16 local), host load 7.12 / 9.33 / 10.74, port 8111 closed, `nvidia-smi -i 1` memory.used 0 MiB / 97,438 MiB free of 97,887, `src/scripts/gpu_holders.sh` only pre-existing `btop-web` (pid 444), no other GPU experiment. Hard booking 260 on the PRO 6000 to 2026-12-31T13:01:36Z.

## Attempt 0 (one-agent launch with `--draft-vocab none`) - REFUSED

- Time: 2026-12-26T19:17:04Z. Host load 7.71 / 9.25 / 10.67. Card 1 0 MiB used.
- Context: 1,048,576; flags: `--alias muse-glimmer-1.5-30b --gpu 1 --host 127.0.0.1 --port 8111 --max-context 1048576 --kv int8 --max-running 1 --spec 16 --answer-room 0 --thinking-loop-tokens 0 --draft-vocab none --vision dynamic`
- Outcome: start refused; port never opened; server exited before loading the model.
- Exact error text:
  `[server] error: model 'muse-glimmer-1.5-30b': /home/lab/workspace/learning/projects/gpu-benchmark/models/Muse-Glimmer-1.5-30B-MXFP8.basalt: unknown argument: --draft-vocab (requested --kv int8)`
  `[server] error: no model passed its checks: /home/lab/workspace/learning/projects/gpu-benchmark/models/Muse-Glimmer-1.5-30B-MXFP8.basalt: unknown argument: --draft-vocab (requested --kv int8)`
  `[server] stopped`
- Cause: in the installed 0.11.0 flag table (`vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64/data/flags.toml`), `draft-vocab.flag = {value = "FILE", ..., models = ["inkling2", "mistral5", "qwen4exp"], ...}`; Muse Glimmer 1.5 is not in that list. This is a flag refusal, not the WSL2 `verify: mapped staging allocation failed` error. Only `--draft-vocab none` was dropped (attempt 1).

## Attempt 1 (one-agent launch, context 1,048,576) - LOADED

- Time: launched 2026-12-26T19:17:25Z; engine log first line 20:17:27 local (19:17:27Z); loaded 20:17:32 local (19:17:32Z); first `/health` with `"loaded": true` at 19:17:33Z. Ready seconds: 8 s. Host load at launch 7.35 / 9.05 / 10.57.
- Command: `vendor/basalt-0.11.0/basalt-v0.11.0-linux-x64/bin/basalt serve models/Muse-Glimmer-1.5-30B-MXFP8.basalt --alias muse-glimmer-1.5-30b --gpu 1 --host 127.0.0.1 --port 8111 --max-context 1048576 --kv int8 --max-running 1 --spec 16 --answer-room 0 --thinking-loop-tokens 0 --vision dynamic`. Log: `logs/muse-glimmer-basalt-one.log`.
- Outcome: loaded at context 1,048,576 with `--kv int8` on the first valid attempt. No WSL2 `verify: mapped staging allocation failed` error.
- Proof lines:
  - `[server] muse-glimmer-1.5-30b  ctx=1048576 kv=int8 max-running=1 verify-window=16 temp=1.0 top_p=0.95 top_k=64 vision=gpu1`
  - `[server] engine log: /home/lab/.cache/basalt/253367c351410452/engine.log`
  - `[server] placed   cuda1 28.5GiB 1.2s`; `[server] loaded   28.5GiB 1.7s  cuda1=28.5GiB`; `[server] slots    slots 1 × up to 1048576 ctx, others queue`; `[server] weights  loaded, ctx=1048576 images=on`
  - Engine log: `weights: 28.49 GiB of MXFP8 on the card (projections, embedding and head); context 1048576 x 1 sessions, int8 KV`; `drafter: DFlash 2, 5 layers, blocks of 16, 1.74 GiB on the card as the release stores it`; `image encoder: 1.62 GiB staged in page-locked RAM (its kernels' 66 MiB inside the card's spare)...`; `VRAM reserve: 1024 MiB (the model's default)`; `KV pool: 62.49 GiB for the running slots' logits (106 MiB each at least), rings and cells, 9487892 positions in all (6.9 KiB each)`; `checkpoint pool: 9 checkpoints of 41.4 MiB and one for a save, 414 MiB page-locked`; `64906 MiB of VRAM free with everything loaded`.
  - `/metrics`: `batch_slots_asked` 1 = `batch_slots_granted` 1; `kv` int8; `quant` MXFP8; `context` 1048576; `host_weight_bytes` 0; `host_embedding_bytes` 0; `gpu_weight_bytes` 30594199552.
- VRAM after ready (`nvidia-smi -i 1`): 31,854 MiB used / 65,585 MiB free of 97,887 MiB; power 21.03 W.
- KV format used: `int8` (signed 8-bit codes + fp16 scale per 64 channels; 272 bytes per position and layer; 39 window rings in fp16). Supported formats reported by `/v1/models`: fp16, fp8, int8, nvfp4 (default fp16).
- Because 1,048,576 loaded on attempt 1, no memory tuning and no fallback context (786432, 655360, 524288, 262144, 131072) were tried.
- Stop: SIGTERM 2026-12-26T19:29:52Z; `[server] stopping (Ctrl+C again to force)` / `[server] stopped`; processes exited in under 5 s; port 8111 closed; `nvidia-smi -i 1` 0 MiB used; `gpu_holders.sh` only pre-existing btop-web; host load 9.30 / 9.62 / 9.99.

## Attempt 2 (many-agents launch, context 1,048,576, `--max-running 32`) - LOADED

- Time: launched 2026-12-26T19:30:02Z; engine log first line 20:30:20 local (19:30:20Z); loaded 20:30:28 local (19:30:28Z); first `/health` with `"loaded": true` at ~19:30:29Z. Ready seconds: 27 s. Host load at launch 9.44 / 9.64 / 9.99.
- Command: same as attempt 1 with `--max-running 32` in place of `--max-running 1`. Log: `logs/muse-glimmer-basalt-many.log`.
- Outcome: loaded at context 1,048,576 with 32 slots from one shared KV pool (`--kv-pool` default `on`). Slots were not halved; no fallback context was needed.
- Proof lines:
  - `[server] muse-glimmer-1.5-30b  ctx=1048576 kv=int8 max-running=32 verify-window=16 temp=1.0 top_p=0.95 top_k=64 vision=gpu1`
  - `[server] placed   cuda1 28.5GiB 1.1s`; `[server] loaded   28.5GiB 3.6s  cuda1=28.5GiB`; `[server] slots    slots 32 × up to 1048576 ctx, others queue`; `[server] weights  loaded, ctx=1048576 images=on`
  - Engine log: `weights: 28.49 GiB of MXFP8 on the card (projections, embedding and head); context 1048576 x 32 sessions, int8 KV`; `KV pool: 61.97 GiB for the running slots' logits (106 MiB each at least), rings and cells, 9408419 positions in all (6.9 KiB each)`; `checkpoint pool: 97 checkpoints of 41.4 MiB and one for a save, 4061 MiB page-locked`; `64038 MiB of VRAM free with everything loaded`.
  - `/metrics`: `batch_slots_asked` 32 = `batch_slots_granted` 32; `batch_slots` 32; `kv` int8; `quant` MXFP8; `context` 1048576; `host_weight_bytes` 0; `host_embedding_bytes` 0.
- VRAM after ready (`nvidia-smi -i 1`): 32,636 MiB used / 64,803 MiB free of 97,887 MiB; `/metrics` hardware gpus[1] mem_used 34,220,503,040 B.
- Stop: SIGTERM 2026-12-26T19:34:44Z; `[server] stopping (Ctrl+C again to force)` / `[server] stopped`; processes exited in under 5 s; port 8111 closed; `nvidia-smi -i 1` 0 MiB used; `gpu_holders.sh` only pre-existing btop-web; host load 16.39 / 12.42 / 10.95.

## Notes

- Both starts logged `[server] video off, no FFmpeg libraries found (tried libavformat.so.63, libavformat.so.62, libavformat.so.61, libavformat.so.60)`; images are on (`--vision dynamic`), video off. Text-only measurements were made.
- Both starts logged `[server] warning: max tokens reached while thinking, no answer (set reasoning_budget_tokens, or start with --reasoning-budget-tokens)` on 512-token requests; this is the effort-high thinking consuming the 512-token cap (as with vLLM BF16, 509 reasoning tokens of 512).
- Every server start wrote to the same engine log `/home/lab/.cache/basalt/253367c351410452/engine.log`; the second start's lines begin at local 20:30:20.
