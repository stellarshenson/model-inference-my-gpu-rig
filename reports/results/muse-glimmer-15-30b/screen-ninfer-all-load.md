# NInfer-all Muse Glimmer 1.5 30B - load ladder log

Engine: NInfer-all `2026-12-26.16+f52abfe` (nvcc 13.4.92, sm 75 80 86 89 120a), binary `vendor/ninfer-all-2026-12-26.16/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b/ninfer-serve`. Build: `models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer`, 19,305,465,860 B (text + vision + DFlash2). Card: RTX PRO 6000 Blackwell Max-Q Workstation Edition (nvidia-smi index 1, 300 W), `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`, port 8113.

Gate check: 2026-12-26T20:44:26Z (21:44 local), host load 8.68 / 10.14 / 11.35, port 8113 free, `nvidia-smi -i 1` memory.used 0 MiB of 97,887 MiB, `src/scripts/gpu_holders.sh` only pre-existing `btop-web` (pid 444), no other GPU experiment. Hard booking 260 on the PRO 6000 to 2026-12-31T13:01:36Z.

## Attempt 1 (one-agent launch, context 1,048,576) - LOADED

- Time: launched 2026-12-26T20:45:03Z (host load 9.07 / 10.07 / 11.28, card 1 0 MiB used); first `/health` `{"status":"ok"}` at 20:45:15.5Z. Ready seconds: 12 s (log `engine ready | Muse Glimmer 1.5 30B NVFP4 | total 11.2s | weights 16.1 GiB | CUDA sync auto | driver WSL2 (WDDM)`; `listening on http://127.0.0.1:8113` at 21:45:15.541 local). Log: `logs/muse-glimmer-ninfer-one.log`, request log `logs/muse-glimmer-ninfer-one-requests.jsonl`.
- Command:
  `env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 vendor/ninfer-all-2026-12-26.16/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b/ninfer-serve models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer --model-id muse-glimmer-1.5-30b --host 127.0.0.1 --port 8113 --max-context 1048576 --max-concurrency 1 --kv-dtype fp16 --spec dflash2 --draft-tokens 7 --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0 --request-log-jsonl logs/muse-glimmer-ninfer-one-requests.jsonl`
- Context: 1,048,576; flags: `--max-concurrency 1 --kv-dtype fp16 --spec dflash2 --draft-tokens 7 --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0`.
- Outcome: loaded at context 1,048,576 on the first attempt. No memory tuning and no fallback context (786432, 655360, 524288, 262144, 131072) were tried.
- Proof lines:
  - `engine | Muse Glimmer: 1 sequence(s), prompt chunks of 2048 tokens, F16 KV 13481 MiB, workspace 4587 MiB`
  - `engine | Muse Glimmer: DFlash2 drafter, up to 7 drafts a round; weights 1784 MiB, ring, features and workspace 275 MiB`
  - `engine | Muse Glimmer drafts with its drafter and context lookup (--lookup-ngram); n-gram copy proposals (--ngram-draft-tokens) are not available for it`
  - `engine ready | Muse Glimmer 1.5 30B NVFP4 | total 11.2s | weights 16.1 GiB | CUDA sync auto | driver WSL2 (WDDM)`
  - `capacity | KV 1,048,576 tokens, fp16, explicit | pages 0/0 | runtime 17.9 GiB | free 59.5 GiB`
  - `context cache | host images 8.00 GiB, shared pages | disk tier off | prefix cache file off | slots 1`
  - `CUDA graphs ready | 149 ms`; `weights ready | 16.3 GiB | 2.2s | 7.50 GiB/s`; `warmup complete | 272 ms`
  - Request log start record: artifact architecture `MuseGlimmerForCausalLM`, bytes_read 17,572,097,100, size_bytes 19,305,465,860, peak_staging_bytes 67,108,864, pinned_weight_bytes 206,897,152; memory weights 17,336,948,736 B, sequence capacity 14,136,213,504 B, workspace 5,098,541,828 B, runtime reservation 19,234,755,332 B, available after startup 63,900,221,440 B; engine `max_context 1048576, max_concurrency 1, kv_cache fp16, kv_capacity 1048576, speculative_backend dflash2, speculative_draft_window 7, lookup_ngram 0, ngram_draft_window 15, cuda_graph true, prefix_reuse true, embedding_residency device, vision false, fast_prefill false, nvfp4_w4a16 false`; server `thinking_answer_reserve 0, default_reasoning_effort null`; environment `compute_capability 12.0, cuda_driver 13.5, cuda_runtime 13.4, gpu RTX PRO 6000 Blackwell Max-Q Workstation Edition, total_device_memory_bytes 102,613,385,216`.
  - `/v1/models`: `id muse-glimmer-1.5-30b`, `context_length 1048576`, `max_model_len 1048576`, `meta.n_ctx 1048576`, `meta.n_ctx_train 1048576`, `status.args` list equals the command; `/props` `total_slots 1`, `default_generation_settings.n_ctx 1048576`, `params temperature 1.0, top_p 0.95, top_k 64, min_p 0.0`, `speculative true`; `/slots` one slot `n_ctx 1048576, speculative true`.
- VRAM after ready (`nvidia-smi -i 1`): 35,736 MiB used / 61,703 MiB free of 97,887 MiB; power 21.47 W, limit 300 W.
- Stop: SIGTERM 2026-12-26T20:56:57Z (host load 10.10 / 8.28 / 9.43); log `stopping | running and queued requests are cancelled` / `server stopped`; process exited 4 s later 20:57:00Z; port 8113 closed; `nvidia-smi -i 1` 0 MiB used; `gpu_holders.sh` only pre-existing btop-web.

## Planning checks before the many-agents launch (no server started)

- `--max-concurrency 32 --spec dflash2 --draft-tokens 7 --kv-page-budget 53924 --memory-plan` (and `--max-concurrency 9 --spec dflash2`): refused before any plan:
  `ninfer-serve: a block drafter runs at most 8 requests at once. Use --max-concurrency 8 or less, --spec mtp or --spec none`
- `--max-concurrency 8 --spec dflash2 --draft-tokens 4 --kv-page-budget 53924 --memory-plan`: plan only, exit 0:
  `engine | Muse Glimmer: 8 sequence(s), prompt chunks of 2048 tokens, F16 KV 55225 MiB, workspace 4652 MiB`; `engine | Muse Glimmer: DFlash2 drafter, up to 4 drafts a round; weights 1784 MiB, ring, features and workspace 835 MiB`; `device 0 | weights 16.1 GiB | state 53.9 GiB | workspace 5.36 GiB`; `capacity | KV 1,048,832 tokens, fp16, explicit | pages 26,962/26,962 | runtime 59.3 GiB | free 69.9 GiB`; `context cache ... slots 8`.
- `--max-concurrency 32 --spec none --kv-page-budget 53924 --memory-plan`: plan only, exit 0:
  `engine | Muse Glimmer: 32 sequence(s), prompt chunks of 2048 tokens, F16 KV 59076 MiB, workspace 4636 MiB`; `device 0 | weights 14.6 GiB | state 57.7 GiB | workspace 4.53 GiB`; `capacity | KV 1,048,832 tokens, fp16, explicit | pages 26,962/26,962 | runtime 62.2 GiB | free 68.6 GiB`; `context cache ... slots 32`.

## Attempt 2 (many-agents launch 1: 32 slots with dflash2, shared pool) - REFUSED

- Time: 2026-12-26T20:58:50Z (host load 9.50 / 8.77 / 9.48, port 8113 closed, card 1 0 MiB used).
- Context: 1,048,576; flags: `--max-concurrency 32 --kv-dtype fp16 --spec dflash2 --draft-tokens 7 --kv-page-budget 53924 --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0`.
- Outcome: start refused before loading; port never opened; process exited at once.
- Exact error text:
  `ninfer-serve: a block drafter runs at most 8 requests at once. Use --max-concurrency 8 or less, --spec mtp or --spec none`
  followed by the usage text. Log: `logs/muse-glimmer-ninfer-many.log`.
- Cause: a block drafter (DFlash2) runs at most 8 requests at once in this build; the engine maximum at 32 slots is with `--spec none` (or `--spec mtp`). To keep 32 slots for the many-agents ladder, only `--spec dflash2 --draft-tokens 7` was replaced by `--spec none` (attempt 3).

## Attempt 3 (many-agents launch 2: 32 slots, `--spec none`, shared KV pool) - LOADED

- Time: launched 2026-12-26T20:59:01Z (host load 8.82 / 8.65 / 9.43, card 1 0 MiB used); first `/health` `{"status":"ok"}` at 20:59:21.7Z. Ready seconds: 20 s (log `engine ready | Muse Glimmer 1.5 30B NVFP4 | total 19.4s | weights 14.6 GiB | CUDA sync auto | driver WSL2 (WDDM)`; `listening on http://127.0.0.1:8113` at 21:59:21.756 local). Log: `logs/muse-glimmer-ninfer-many.log`, request log `logs/muse-glimmer-ninfer-many-requests.jsonl`.
- Command:
  `env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 vendor/ninfer-all-2026-12-26.16/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b/ninfer-serve models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer --model-id muse-glimmer-1.5-30b --host 127.0.0.1 --port 8113 --max-context 1048576 --max-concurrency 32 --kv-dtype fp16 --spec none --kv-page-budget 53924 --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0 --request-log-jsonl logs/muse-glimmer-ninfer-many-requests.jsonl`
- Context: 1,048,576; flags: `--max-concurrency 32 --kv-dtype fp16 --spec none --kv-page-budget 53924 --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0`.
- Outcome: loaded at context 1,048,576 with 32 slots from one shared KV pool (`--kv-page-budget 53924`). Slots were not halved; no fallback context was needed. Pool capacity is 1,048,832 tokens (26,962 pages of 2 MiB; ~53.9 KiB per token of pool payload, 4.0x the 13.5 KiB per token of the explicit single-sequence cache), enough for one full 1,048,576-token context and for the 32 short ladder requests. Pool pages allocate lazily: 26,420 MiB used at ready (52 pages, 1,976 tokens after warmup), 29,338 MiB used at stop after the ladder (1,872 pages occupied, 36,576 tokens, host_kv_bytes 1,912,602,624).
- Proof lines:
  - `engine | Muse Glimmer: 32 sequence(s), prompt chunks of 2048 tokens, F16 KV 59076 MiB, workspace 4636 MiB`
  - `engine ready | Muse Glimmer 1.5 30B NVFP4 | total 19.4s | weights 14.6 GiB | CUDA sync auto | driver WSL2 (WDDM)`
  - `capacity | KV 1,048,832 tokens, fp16, explicit | pages 26,962/26,962 | runtime 62.2 GiB | free 68.6 GiB`
  - `context cache | host images 8.00 GiB, shared pages | disk tier off | prefix cache file off | slots 32`
  - `weights ready | 14.6 GiB | 2.1s | 7.12 GiB/s`; `CUDA graphs ready | 354 ms`; `warmup complete | 264 ms`
  - `/v1/models`: `context_length 1048576`, `max_model_len 1048576`, `status.args` list equals the command; `/props` `total_slots 32`, `n_ctx 1048576`, `speculative false`, sampling defaults `temperature 1.0, top_p 0.95, top_k 64, min_p 0.0`; `/slots` 32 slots, all `n_ctx 1048576`; `/stats` capacity `max_context 1048576, max_concurrency 32, max_pending_requests 64, max_admitted_requests 96, kv_capacity_pages 26962, kv_capacity_tokens 1048832, kv_page_tokens 38, device_state_slots 40`; requests after ladder `peak_admitted 32`; occupancy `device_main_kv_pages 1872, device_main_kv_tokens 36576, host_kv_bytes 1912602624`.
  - Request log start record: memory weights capacity 15,673,628,932 B, sequence capacity 61,945,675,776 B, workspace 4,861,288,704 B, runtime reservation 66,806,964,480 B, available after weights 85,119,205,376 B, available after startup 73,698,115,584 B; engine `max_context 1048576, max_concurrency 32, kv_cache fp16, kv_capacity 1048832, speculative_backend none, speculative_draft_window 0, lookup_ngram 0, lookup_draft_window 0, cuda_graph true, prefix_reuse true, embedding_residency device, vision false, fast_prefill false, nvfp4_w4a16 false`; server `thinking_answer_reserve 0, default_reasoning_effort null`.
  - Request log concurrency: max requests in flight = 1, 2, 4, 8, 16, 32 at levels 1, 2, 4, 8, 16, 32; `/stats` `peak_admitted 32`; `/metrics` `requests_deferred 0`, `ninfer:requests_failed_total 0`, `ninfer:kv_lease_cut_requests_total 0`, `ninfer:context_cache_exhausted_requests_total 0`.
  - Drafting: `--spec none` (off); `/props speculative false`, `/slots speculative false`.
- VRAM after ready (`nvidia-smi -i 1`, 21:59:26 local): 26,420 MiB used / 71,019 MiB free of 97,887 MiB; power 48.58 W, limit 300 W.
- Stop: SIGTERM 2026-12-26T21:02:51Z (host load 10.53 / 9.90 / 9.77); log `stopping | running and queued requests are cancelled` / `server stopped`; process exited 7 s later 21:02:57Z; port 8113 closed; `nvidia-smi -i 1` 0 MiB used; `gpu_holders.sh` only pre-existing btop-web.

## Notes

- `--kv-dtype fp16` is the Muse Glimmer F16 KV value in `ninfer-serve --help` (the help lists fp16 for Flash-Next, Gemma 4, Flint and Muse Glimmer; `bf16` is the generic default). `/v1/models` and the request log report `fp16` / `kv_cache fp16`.
- Vision is off by default (`vision false` in the request log; `/v1/models` `modalities.vision false`). The build holds the vision tower; images and video are not measured per the brief.
- One-agent launch: `--spec dflash2 --draft-tokens 7` is explicit, so `--lookup-ngram` stayed at its help default 0 (request log `lookup_ngram 0, lookup_draft_window 0`; `ngram_drafted_tokens 0` in all 255 requests). The start log prints `Muse Glimmer drafts with its drafter and context lookup (--lookup-ngram); n-gram copy proposals (--ngram-draft-tokens) are not available for it`. `--lookup-ngram 8` was not passed; the register names it as a flag and the README describes a context lookup of 8 beside DFlash2 when drafting automatically. Stage 7 lever.
- Many-agents launch: dflash2 is refused above 8 slots; an 8-slot dflash2 launch (4 drafts, shared pool 53,924 MiB) passed `--memory-plan` but was not served in this stage. Stage 7 lever (drafting on/off, slot number).
- No errors, warnings, out-of-memory, `cudaErrorUnknown`, or failed requests in either loaded server. No `host CUDA address collision`; no booking-library error.
