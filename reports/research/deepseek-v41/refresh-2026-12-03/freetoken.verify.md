# freetoken.md verification - 2026-12-03

Re-fetched the three most load-bearing sources on 2026-12-03: PR #603, issue #744, and the HF API for `deepseek-ai/DeepSeek-V4.1-Flash-1017` (model, revision and safetensors-index endpoints). Also re-fetched PRs #742, #890, #920, #952, #967, #974 and #460, the releases API, `docs/models.md`, `docs/cli.md`, and the source tree at `bd210ed115744c02e7d4f96d61b1e4b8b34278c1`.

## CONFIRMED

- Support verdict. PR #603 `feat(deepseek-v41): support text and vision serving` is merged at 2026-10-07T07:15:12Z (merge commit `127c8566`). Issue #744 (2026-10-19) serves the 1017 checkpoint with FreeToken nightly `0.1.3+g8f49e0af9` on one RTX 3090 24 GB, 2x EPYC 7742, 1 TB DDR4-2666, hybrid: 22-24 tok/s fast, 10.6-13 tok/s with a foreign thread on a CPU-MoE pool core; `FREETOKEN_CPU_MOE_SPIN=0` slower in both modes, `FREETOKEN_CPU_MOE_FLAG_SYNC=0` always slow; CPU-affinity fencing fixed it.
- PR #603 numbers. 40.52/40.68 tok/s, RTX PRO 6000 Blackwell Server Edition 96 GiB, 249 GiB RAM, AIME25 problems 0-2, batch 1, CUDA graph, 128 output tokens.
- Sizes and dates. HF API: created 2026-10-17T02:40:38Z, 84 files, 48 shards, 510,296,708,312 B = 475.25 GiB; current main `08c8657f` (2026-11-10); Engram shards 101,535,150,936 B and 101,537,926,640 B, 189.13 GiB together; 12 Engram tensors, `layers.1.*` in shard 47 and `layers.14.*` in shard 48. The config at 1bae0e is byte-identical to the pre-1017 repo and matches the local archive (sha256 `8be45ce0...`); `inference/config.json` is present.
- Exact run path. `bd210ed` is main head and the first commit with `ft bench serve` (parent `4378f744` and v0.2.3 lack it). The SHA, the `.[accel]` extra, the `dsv4.1-flash` bench preset, `--gpu` as an nvidia-smi index, and every `ft serve` and `ft bench serve` flag in the path exist at that commit; the ready line is in `server/api_server.py:1109`.
- PR #742. Merged 2026-10-20 (commit `c5b5b72`): Qwen3-30B-A3B, 20 locked layers, 78.0 vs 53.7 tok/s with `--moe-locked-fetch 0`; Flash-Next IQ3_XXS on a 32 GiB cap, 89.0 (10 locked) vs 90.0 all pinned.
- Other PRs and releases. #890 merged 2026-11-14; #920 merged 2026-11-19; #866 merged 2026-11-06; #916 merged 2026-11-20; #952 open (created 2026-11-25; TP=1-only raise at `models/deepseek_v41/weight.py:216-217`); #967 open (created 2026-11-30; RTX 5090 22.3/37.4/46.4 to 22.3/42.2/50.7); #460 open (ArqAlice fork, updated 2026-10-09). Releases v0.2.0 2026-10-21, v0.2.1 2026-10-26, v0.2.2 2026-11-09, v0.2.3 2026-11-23.
- Source facts. Defaults `max_running_req=4`, `kv_reserve_tokens=8192`, `max_extend_tokens=8192`, `decode_log_interval=40`, `moe_locked_max_fetch=8`; `cuda_graph_max_bs=None` resolves to `max_running_req`; strategy `auto` resolves to `offload`; the pin budget is 0.4 x `SC_PHYS_PAGES` under a `microsoft` kernel, `FREETOKEN_PIN_BUDGET_GB` overrides; the probe pins middle-out and gives back `FREETOKEN_PIN_PROBE_MARGIN_GB` (3 GiB under WDDM); `ds_fp4` is a CPU-executor format; the Engram row is 264 B and 48 rows are 12,672 B; staging is one graph buffer set plus two eager buffers.
- Third-party and rig numbers. lcz.me post dated 2026-10-16T09:00:19Z: 25.7 tok/s single stream, engine 23 tok/s at C=1 and about 100 at C=16, client aggregate 53.5 tok/s, GPU0 utilization 0% at C=1. PRO 6000 is index 1 with 64 MiB used; driver 616.92; nvcc 13.2; 503 GiB RAM gives 201.3 GiB; 1.1 TB free; the NAS archive has 48 shards with the same config hash. The NVFP4 variant is 399.52 GiB, 48 shards, created 2026-10-30, group_size 16, modelopt producer, and is not in the known-good table.

## CORRECTED

- "Revision `1bae0e1088993b9b82de08f59de5be5a34e42170` is the initial commit" - it is the "Release DeepSeek-V4.1-Flash-1017" commit (2026-10-17T05:46:55Z). The initial commit is `50aa60c7c756` at 2026-10-17T02:40:38Z.
- "`--max-extend-tokens`" - no such CLI flag. The flag is `--max-prefill-length`, alias `--max-extend-length`; `max_extend_tokens` is the dest (default 8192).
- "locked layers fetch nothing" without a `ft bench bw` profile - at `bd210ed`, `fetch_plan` returns `(1, 0.0)` for a locked layer with no row and the kernel uses the fixed cap of 1, so the layer fetches at most one expert per step; the source warning says "they fetch at most 1 expert per step".
- "with all 40 layers pinned (PR #603)" - PR #603 states only "V4.1-Flash, hybrid (4188 expert slots, 5572 KV pages)" on a 96 GiB card with 249 GiB RAM; it does not state all-layer pinning. The banks total 40 x 384 x 18.80 MB = 268.95 GiB, more than that host's 249 GiB, so all-bank pinning cannot run there. The 40.52/40.68 numbers are confirmed.

## REFUTED

- None. The support verdict, run-path commands, checkpoint sizes and dated events stand. The corrections above are detail errors that do not change the verdict.

Local state on 2026-12-03: `/home/lab/models/DeepSeek-V4.1-Flash-1017` does not exist; the 48 shards are in `/mnt/nas-shared/models/deepseek-ai--DeepSeek-V4.1-Flash-1017`.

<!-- complete -->
