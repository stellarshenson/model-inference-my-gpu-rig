# GLM-5.3-Flash - check of shortlist entry 3 (llama.cpp master + unsloth UD-Q3_K_XL)

Research step 04, dated 2026-10-16. This is an adversarial check of shortlist entry 3 in `03-fit-analysis.md`: llama.cpp `master` after 2026-10-07 serving `unsloth/GLM-5.3-Flash-GGUF` UD-Q3_K_XL as a layer split over the RTX PRO 6000 Max-Q (nvidia-smi index 1) and the RTX PRO 5000 72GB (index 2). The check re-read the cited pull requests and issues, read the llama.cpp `master` source (head `23f7aab`, committed 2026-10-16 20:00 +02:00), read the UD-Q3_K_XL and one comparison file header by HTTP range request, and ran one 30-second VRAM read measurement on each card. No engine was built or started and no weights were downloaded.

Number labels: **measured** (by whom, on which hardware), **claimed** (stated by a source without a published method), **estimate** (derived here; the arithmetic is in `logs/glm-53-flash-verify-rank3/verify-arith.log`). Web sources are V1-V15 and local sources are L1-L10; both lists are at the end. All web sources were read on 2026-10-16. Paths are relative to `/home/lab/workspace/learning/projects/gpu-benchmark`.

## Verdict

**Weakened.** The code path, the checkpoint and the layer placement are supported at source level, and the decode estimate holds within 1%. One claim is refuted: llama.cpp `master` caches 21.5 KB per token at f16, not 11-12 KB, so 262,144 tokens at f16 do not fit the stated 4.2 GiB. Four of the six claims are not confirmed by any measurement on sm_120 or on this card pair.

- Engine and checkpoint: `master` names the architecture `glm5-next` and the k-pool tensors `indexer_compressor_gate` / `indexer_compressor_ape`, and the UD-Q3_K_XL header read today carries exactly these names [V10 `llama-arch.cpp` lines 161, 766-767; L5]. Only shard 1 (9.4 MB of metadata) changed on 2026-10-05; shards 2-4 date from 2026-08-27 [V11]. Two users ran unsloth's sibling file UD-IQ3_XXS on `master`: on 2x RTX 5090 (sm_120) with every routed expert on the CPU, and on 5x MI50 (HIP) fully on the GPUs [V3; V2]. No `master` run with GPU-resident experts on sm_120 has been published, and the #28282 retest on `master` kept the experts on the CPU [V3]
- KV cache: each DSA layer stores the 512-value latent plus a 384-value indexer row (key, gate and pooled key, 3 × 128) per token [V10 `llama-memory-hybrid-idx.cpp` line 58, `llama-hparams.h` line 312; L5]. That is 19,712 B per token for the 11 trunk layers and 1,792 B for the MTP draft context, 21,504 B at f16. 262,144 tokens need 5.25 GiB plus 0.43 GiB of recurrent state, against 4.2 GiB available. At f16 the 90% rule holds up to about 186,000 tokens; with a q8_0 cache 262,144 tokens fit (2.79 GiB) and the limit is about 350,000 (estimate)
- Decode: the output head of this file is the Q6_K `output.weight` (520 MB), not the Q8_0 embedding (674 MB) that step 03 counted, so a token reads 12.546 GB, not 12.700 GB. The corrected estimate is 53.9 tok/s (45.5-66.1) against 53.3 (45.0-65.3). A fully resident llama.cpp GLM run on 6x RTX 3090 back-solves to e = 0.475-0.498 of published bandwidth; carried to this pair it gives 49.4-61.8 tok/s without MTP (estimate). Neither figure is measured on sm_120
- VRAM read rates measured today on idle cards: PRO 6000 1,603 GB/s (89.5% of published), PRO 5000 1,218 GB/s (90.6%). Their ratio, 1.317, matches the published 1.333 that the split arithmetic uses [L3]
- MTP: PR #29928 is merged (`b9acf13`, 2026-10-07) and ran on a five-GPU layer split under HIP with +57% (measured by amaze28, 5x MI50). No CUDA multi-GPU measurement exists. The draft adds memory that the placement does not count: an MTP KV context, recurrent rollback rows and a second compute buffer
- Anthropic endpoint: `master` serves `/v1/messages` and `/v1/messages/count_tokens`, streams thinking blocks with an empty signature, and needs `--jinja` for tools [V10 README lines 1626-1690, `server-task.cpp` lines 739-744]. The converter ignores Claude Code's `output_config.effort`; the GLM template then falls back to `max` [V10 `server-chat.cpp` lines 348-620; L8]. Nobody has run it with the r12 launcher

The central estimate, 53.9 tok/s, keeps entry 3 at rank 3 behind ExLlamaV3 (64.1) and Maya (59.4). The KV correction applies to every llama.cpp `master` row in `03-fit-analysis.md`, and the head correction applies to the two unsloth rows (UD-Q3_K_XL, UD-IQ4_XS).

## Corrected entry

| Item | Entry in `03-fit-analysis.md` | Corrected | Label | Source |
|---|---|---|---|---|
| Engine | `master` after 2026-10-07 (PR #27773 + #29928) | same; PR #27773 merged as `649dcb1` on 2026-09-30, PR #29928 as `b9acf13` on 2026-10-07; head at the time of this check `23f7aab` | read | V7, V8, V9 |
| Local builds | `vendor/llama.cpp` `4fc4ec5` predates support | also `tmp/qwen38/llama.cpp` `b81c99b` (2026-09-02, the E30-H109 build) predates PR #27773; neither tree contains `glm5next` or `glm5-next` code | read | L7 |
| Checkpoint | UD-Q3_K_XL, 137.39 GiB, shards updated 2026-10-05 | 147,535,922,080 B (137.40 GiB) at revision `a38483c8`; only shard 1 changed on 2026-10-05, shards 2-4 date from 2026-08-27 | read | V11, V12 |
| Weights in VRAM | 137.4 GiB | 136.77 GiB: llama.cpp keeps `token_embd` (0.63 GiB) in host memory | header arithmetic | L5 |
| Layer placement | `-ts 59/41`: 80.6 + 56.8 GiB | layers 0-27 on the PRO 6000 = 79.86 GiB (7 DSA layers); layers 28-45 and the head on the PRO 5000 = 56.91 GiB (4 DSA layers and the MTP layer); the `-ts` value that produces this boundary must be read from the load log | header arithmetic | L5 |
| Bytes per token | 3.733 + 8.966 = 12.700 GB | 3.733 + 8.813 = 12.546 GB (head is Q6_K) | header arithmetic | L5; L9 |
| KV per token, f16 | about 11.3-12 KB | 19,712 B (trunk) + 1,792 B (MTP draft context) = 21,504 B | source reading | V10 |
| KV per token, q8_0 | not stated | 10,472 + 952 = 11,424 B | source reading | V10 |
| Recurrent state | not counted | 145.6 MiB per row (34 KDA layers, F32); rows = slots × (1 + draft n_max): 0.43 GiB at `-np 1` with n_max 2, 2.27 GiB at the server defaults (4 slots, n_max 3) | source reading | V10 `llama-memory-recurrent.cpp` line 101, `common.h` lines 329, 401-407, `server.cpp` lines 168-171 |
| 262,144 tokens | fit in the 4.2 GiB left at f16 | f16: 5.25 + 0.43 GiB; both cards exceed 90% (90.2% / 90.9%). q8_0: 2.79 + 0.43 GiB; 88.7% / 89.5% | estimate | L4 |
| Context limit under 90% fill | about 370K tokens at f16 | about 186,000 at f16, about 350,000 at q8_0 (the PRO 5000 binds) | estimate, with 3 GiB compute buffer per card | L4 |
| Compute buffer at `-ub 512` | 3 GiB per card | unmeasured; the k-pool part scales with `-ub` × context (#29950, worst-case reserve still in `master`): at most 1.17 GiB at 262,144 tokens, at most 4.67 GiB at 1,048,576 tokens or at `-ub 2048` with 262,144; the MTP draft context reserves a second buffer | estimate | V4; V10 `llama-memory-hybrid-idx.cpp` line 487 |
| Decode, pair | 53.3 (45.0-65.3) | 53.9 (45.5-66.1) | estimate | L4 |
| Decode, 25.72 GiB held | 34.1; 23.5 GiB of experts on the CPU | 34.7 (28.6-44.2); 22.8 GiB on the CPU | estimate | L4 |
| Decode, PRO 6000 alone | 24.8 (20.0-32.5); 55.4 GiB on the CPU | 25.1 (20.3-32.9); 54.7 GiB on the CPU | estimate | L4 |
| Server flags | not stated | `-ngl 99 -sm layer -ts <boundary 28> -fa on -c 262144 -np 1 -ub 512 -ctk q8_0 --spec-type draft-mtp --spec-draft-n-max 2 --jinja --reasoning-effort max`; untested | flags exist in the README | V10 README lines 53, 177, 235, 262, 274 |

`-np 1` matters: the default of 4 slots multiplies the recurrent state and the k-pool reserve by 4. MLA layers allocate no V tensor, so `-ctv` has no effect for this architecture [V10 `llama-kv-cache.cpp` lines 231-234].

## Claims checked

| Claim | Finding | Status | Source |
|---|---|---|---|
| A `master` build for sm_120 loads the 2026-10-05 unsloth shards and gives correct output with GPU-resident experts | Names and architecture string match (header read today). UD-IQ3_XXS from the same upload loaded on `master` twice: paulp83, 2x RTX 5090, all routed experts on the CPU, 32K and 190K prefills at `-ub 2048` "completed, then decoded 16 tokens" (output correctness not stated); amaze28, 5x MI50 HIP, fully on GPU, MTP acceptance 0.66-0.75 at n-max 1-2, which implies a working trunk. The PR #27773 author states logits match transformers on a small random model. No report on CUDA with GPU-resident experts | Not confirmed | V1, V2, V3, V12 |
| 137.4 GiB plus 3 GiB compute buffers per card at `-ub 512` stays under 90% on both cards | Weights in VRAM are 136.77 GiB; with 3 GiB compute and 1 GiB cache per card the fill is 88.5% / 88.9% as stated. The 3 GiB is not measured; at 262,144 tokens the cache does not fit 1 GiB per card at f16 (see the KV row) | Holds as arithmetic; compute buffer not confirmed | L4, L5, V4 |
| Decode efficiency is at least 0.365 without MTP | No GLM run on sm_120. NenadSteric measured 37.25 tok/s (llama-bench, `-sm layer`, 6x RTX 3090 at 200 W, no MTP) with avar6's Q2_K-Q3_K 3.20 bpw file; that file reads 12.521 GB per token (header read here), so e = 0.498 at depth 0 and 0.475 at depth 32,768 on Ampere | Not confirmed; the cross-check supports it | V2, V13, L4 |
| `--spec-type draft-mtp` adds a gain on this pair | amaze28: 11.7 → 18.41 tok/s at n-max 2 (+57%), 17.87 at n-max 1, 15.70 at n-max 3, 5x MI50, `-ctk q8_0`, measured. ServeurpersoCom: "doubles decode at short context (97% acceptance) and gives +52% at 32k", hardware not stated, claimed. unsloth guide: 58.6 → 86.5 tok/s at n=2 with a 4,096-token prompt, hardware not stated, claimed | Not confirmed for CUDA or this pair | V2, V14 |
| KV per token about 11-12 KB at f16, so 262,144 tokens fit in 4.2 GiB | 21,504 B per token at f16; 5.25 GiB plus 0.43 GiB of recurrent state at 262,144 tokens | Refuted | V10, L4 |
| llama-server's Anthropic endpoint works with the r12 launcher | Endpoint, streaming, thinking blocks (empty signature, as Strata in r12) and token counting exist in `master`. `thinking.type: "adaptive"` and `output_config.effort` are not converted; the GLM template defaults to `max` for an absent or unknown effort, so no request fails on effort. No model-name check was found in the server. Not run | Not confirmed | V10, L6, L8 |

Blockers named in the entry:

| Blocker | Finding | Source |
|---|---|---|
| Local clone predates GLM support | Confirmed for `vendor/llama.cpp` (`4fc4ec5`, 2026-07-01) and also for `tmp/qwen38/llama.cpp` (`b81c99b`, 2026-09-02) | L7 |
| #28282, illegal memory access at `-ub 2048` on sm_120 | Open. Reported on PR #27754 HEAD `949f7ef` (closed unmerged), RTX 5090 + 2x RTX PRO 5000 Blackwell, CUDA 13.0; also reproduced on 2x RTX 3090 and with Q3_K/Q4_K-only weights. The reporter's repro attributes it to "h*ub*n_kv crosses 2^31"; if that holds, `-ub 512` only moves the threshold to a 4 times longer context. The `master` retest at `-ub 2048` with a 190K prompt passed, with experts on the CPU | V3 |
| #29950, compute buffer growth at large `-ub` | Open, no linked fix. `master` still reserves the worst-case k-pool size at context creation (`llama-memory-hybrid-idx.cpp` lines 483-492). unsloth carries a bound in its fork (unslothai/llama.cpp#243, open) | V1, V4, V10 |
| Context above about 370K tokens at f16 pushes experts to the CPU | The threshold is about 186,000 tokens at f16 with MTP and `-np 1` | L4 |
| KLD 0.160 from an unpublished unsloth protocol | Confirmed: mean KLD 0.159697, KLD 99.9% 4.0281, top-1 86.25%, 147.54 GB; the guide gives no dataset, context or reference | V14 |

## Corrections to the decode arithmetic

Same method as step 03: time = bytes per card / (published bandwidth × e) + 0.15 ms hand-off, e = 0.365 (low) and 0.532 (high), CPU experts at 50 / 86 GB/s. Only the bytes and the split change.

| Case | Step 03 | This check | Change |
|---|---|---|---|
| Bytes per token | 12.700 GB | 12.546 GB | −1.2% |
| Split PRO 6000 / PRO 5000 | 0.587 / 0.413 | 0.584 / 0.416 (layer boundary 28) | |
| Full-bandwidth time | 8.062 ms | 7.972 ms | |
| Pair, low / high / central | 45.0 / 65.3 / 53.3 | 45.5 / 66.1 / 53.9 | +1.1% |
| 25.72 GiB held | 28.1 / 43.5 / 34.1 | 28.6 / 44.2 / 34.7 | +1.8% |
| PRO 6000 alone | 20.0 / 32.5 / 24.8 | 20.3 / 32.9 / 25.1 | +1.2% |
| 262,144 tokens at f16 with 0.8 GiB of experts moved to the CPU to stay at 90% | not considered | about 0.024 GB per token from the CPU, under 2% slower | estimate |

VRAM read rate, measured by this check on 2026-10-16 23:29 with both cards idle (0 MiB and 856 MiB used): `export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<1|2>; timeout 110 /opt/conda/bin/python3 logs/glm-53-flash-verify-rank3/scripts/vram_read_bw.py "<RTX PRO 6000|RTX PRO 5000>"`, 20 repetitions each, median in GB/s [L3].

| Card | Sum over 4 GiB f32 | amax | fp16 GEMV, 2 GiB weight | Copy (read + write) | Share of published (sum) |
|---|---:|---:|---:|---:|---:|
| PRO 6000 Max-Q | 1,603.4 | 1,617.8 | 1,607.6 | 1,453.3 | 89.5% |
| PRO 5000 72GB | 1,217.8 | 1,218.2 | 1,192.9 | 1,096.1 | 90.6% |

- The rig survey's PRO 6000 copy figure, 1,092.58 GB/s, was taken under an unidentified 43-46% load [L1]; on the idle card the same kind of copy measured 1,453.3 GB/s
- The two cards reach the same share of their published bandwidth, so applying one e to both published figures is consistent with the measurement

Efficiency cross-check (estimate), from the only fully resident llama.cpp GLM decode measurement found:

| Depth | Measured tok/s (NenadSteric, 6x RTX 3090, 200 W, PR #29928 build, no MTP) | Bytes per token (avar6 header) | e at 936 GB/s published |
|---:|---:|---:|---:|
| 0 | 37.25 | 12.521 GB | 0.498 |
| 8,192 | 36.14 | 12.521 GB | 0.483 |
| 32,768 | 35.50 | 12.521 GB | 0.475 |

- If the 3090 run was bandwidth-bound at η = 0.5 of published bandwidth with no fixed time, the pair gives 61.8 tok/s; if it reached η = 0.8 and spent the remaining 10.1 ms per token on fixed costs, and the same 10.1 ms recur here, the pair gives 49.4 tok/s (e equivalent 0.394). Both lie above the low value of 45.5
- The 3090 run used Q2_K/Q3_K experts on sm_86 with five card hand-offs per token; this entry uses IQ3_XXS/IQ4_XS experts on sm_120 under WSL2, and the IQ kernels were not measured here
- Claude Code sends 63,000-73,000 input tokens per request on this host [L6 r12]. Decode was measured only to depth 32,768; Sciguy429 reported a fall from about 9 to about 6 tok/s by 128K on the PR branch with CPU experts on a 4090 [V1]

## Other findings against the entry

- Server defaults break the memory budget: `-np` defaults to 4 slots with a unified cache, which multiplies the recurrent state (0.57 → 2.27 GiB at the default draft n_max 3) and the k-pool reserve by 4 [V10 `server.cpp` lines 168-171, `llama-memory-hybrid-idx.cpp` line 487]. The launch must pass `-np 1`
- The default draft length is 3; amaze28's best result and unsloth's table both peak at n = 2 [V2; V14; V10 `common.h` line 329]
- The MTP draft context has its own cache, its own recurrent bookkeeping and its own compute buffer (`--spec-draft-n-ubatch`, default equal to `-ub`), none of which is in the 4 GiB per card [V10 `llama-model.cpp` lines 2865-2905, README line 264]
- Vision and MTP cannot be combined today: with `--mmproj` and `--spec-type draft-mtp` every image request fails (#30204, open; amaze28 reproduced it on HIP) [V2; V6]
- A q8_0 cache also quantizes the indexer rows that select the top 2,048 tokens. q8_0 ran with MTP on 5x MI50 and q4_0 ran for 4 hours to 218K tokens on Turing [V2; V5]; its effect on quality is not measured
- llama-server keeps up to 32 context checkpoints per slot in host RAM [V10 README line 166]. On the PR branch a checkpoint grew to about 1.6 GB at 90K tokens (Sciguy429) [V1]; on `master` the checkpoint size at long context is not reported. Host RAM above the 147.5 GB file is therefore unmeasured
- unsloth's guide still builds unsloth's fork (`unslothai/llama.cpp`, branch `glm5next/upstream`) [V14]; the entry targets upstream `master`, which lacks the fork's indexer buffer bound
- A web search for llama.cpp GLM-5.3-Flash numbers on an RTX PRO 6000 found none [V15]

## Open checks that decide the entry

1. Build `master` for sm_120 with r9 and load UD-Q3_K_XL on the pair with `-np 1 -ub 512 -c 262144 -ctk q8_0`; read the per-device model, cache and compute buffer sizes from the load log (decides the 90% claim)
2. Greedy decode of a fixed prompt on the pair against a CPU-only run of the same file, or `llama-perplexity` on a short corpus (decides correctness with GPU-resident experts on sm_120)
3. `llama-bench -sm layer -fa 1 -p 0 -n 128 -d 0,32768,131072` without MTP, then llama-server with `--spec-type draft-mtp --spec-draft-n-max 2` (decides e ≥ 0.365 and the MTP gain)
4. One r12 launcher session against llama-server with `--jinja --reasoning-effort max` (decides the Anthropic claim)

All four need the 147.5 GB download and the Star Colonel's confirmation of the PRO 5000 for GLM.

## Sources

Web sources, all read on 2026-10-16 (saved copies under `logs/glm-53-flash-verify-rank3/`):

- V1. llama.cpp PR #27773 "add GLM-5.3-Flash (GLM5-Next) support" - https://github.com/ggml-org/llama.cpp/pull/27773 (`pull-27773.html`): architecture description, "indexer cache stores key | gate per token", "No new backend ops", Sciguy429's speed and checkpoint-size report, the squashed commit list
- V2. llama.cpp PR #29928 "feat: add GLM5Next MTP, optimize" - https://github.com/ggml-org/llama.cpp/pull/29928 (`pull-29928.html`): NenadSteric's 6x RTX 3090 table, ServeurpersoCom's MTP statements, amaze28's 5x MI50 results and the image-request abort
- V3. llama.cpp issue #28282 - https://github.com/ggml-org/llama.cpp/issues/28282 (`issues-28282.html`), open
- V4. llama.cpp issue #29950 - https://github.com/ggml-org/llama.cpp/issues/29950 (`issues-29950.html`), open
- V5. llama.cpp issue #28144 - https://github.com/ggml-org/llama.cpp/issues/28144 (`issues-28144.html`): homeofe's upstream b11516 run, Turing, q4_0 cache, 218K tokens
- V6. llama.cpp issue list for "GLM-5.3-Flash", sorted by update - https://github.com/ggml-org/llama.cpp/issues?q=is%3Aissue%20GLM-5.3-Flash%20sort%3Aupdated-desc (`issues-search-glm.html`): #30204, #30093, #28282, #29950, #28144 open; #28106 closed
- V7. Commit `649dcb1` (PR #27773), committed 2026-09-30 - https://github.com/ggml-org/llama.cpp/commit/649dcb1036fd47d01a83b56c5e35913e65c277ba
- V8. Commit `b9acf13` (PR #29928), committed 2026-10-07 - https://github.com/ggml-org/llama.cpp/commit/b9acf13
- V9. llama.cpp `master` commit list - https://github.com/ggml-org/llama.cpp/commits/master: head `23f7aab`, 2026-10-16 20:00 +02:00
- V10. llama.cpp `master` source, fetched with `curl -sL https://raw.githubusercontent.com/ggml-org/llama.cpp/master/<path>` minutes after V9 (the raw endpoint does not state the commit): `src/models/glm5-next.cpp`, `src/llama-memory-hybrid-idx.cpp`, `src/llama-hparams.h`, `src/llama-hparams.cpp`, `src/llama-model.cpp`, `src/llama-kv-cache.cpp`, `src/llama-memory-recurrent.cpp`, `src/llama-arch.cpp`, `src/llama-context.cpp`, `common/common.h`, `common/common.cpp`, `tools/server/README.md`, `tools/server/server.cpp`, `tools/server/server-chat.cpp`, `tools/server/server-task.cpp`, `tools/server/server-context.cpp` (saved in `src/`)
- V11. Hugging Face API for `unsloth/GLM-5.3-Flash-GGUF`: `https://huggingface.co/api/models/unsloth/GLM-5.3-Flash-GGUF?blobs=true`, `.../commits/main` and `POST .../paths-info/a38483c8cd5df544f53d70fb281afe97369d5ab6` with `expand=true` (saved in `repos/`)
- V12. UD-Q3_K_XL headers, four shards, revision `a38483c8`, read by HTTP range request: `python3 -I logs/glm-53-flash-verify-rank3/scripts/gguf_names.py unsloth/GLM-5.3-Flash-GGUF a38483c8cd5df544f53d70fb281afe97369d5ab6 UD-Q3_K_XL/GLM-5.3-Flash-UD-Q3_K_XL-0000{1,2,3,4}-of-00004.gguf` → `headers/unsloth_UD-Q3_K_XL.txt`
- V13. avar6 Q2_K-Q3_K-3.20bpw headers, revision `7083b208`, same script → `headers/avar6_Q2_K-Q3_K-3.20bpw.txt`; repository API `https://huggingface.co/api/models/avar6/GLM-5.3-Flash-BF16-gguf?blobs=true`
- V14. unsloth GLM-5.3-Flash guide - https://unsloth.ai/docs/models/glm-5.3-flash (KLD table, fork build, MTP table)
- V15. Web search "GLM-5.3-Flash llama.cpp RTX PRO 6000 Blackwell tok/s UD-Q3_K_XL": results covered SGLang and vLLM only, for example https://deploy.helix.ml/blog/glm53-flash-on-rtx-pro-6000-part-1

Local sources:

- L1. `reports/research/deepseek-v41/01-rig-survey.md` - VRAM totals, survey copy rates and the 18:46 background load
- L2. `reports/research/glm-53-flash/03-fit-analysis.md` - the entry under check
- L3. `logs/glm-53-flash-verify-rank3/vram-read-bw.log` - VRAM read measurement, command above; script `logs/glm-53-flash-verify-rank3/scripts/vram_read_bw.py`
- L4. `python3 -I logs/glm-53-flash-verify-rank3/scripts/verify_arith.py | tee logs/glm-53-flash-verify-rank3/verify-arith.log` - every estimate in this check
- L5. `logs/glm-53-flash-verify-rank3/header-arith.log` - `per_token.py` and `layer_split.py` over the V12 and V13 dumps (bytes per token, per-layer bytes, layer boundaries)
- L6. `docs/recipes/r12-claude-code-local-model.md` lines 5, 40-54 (request shape, effort, 63,000-73,000 input tokens); `r7-dual-card-capacity.md` and `docs/experiments/quantized-inference-experiments.md` E23-H77 (llama.cpp layer split under WSL2 on this host); `r9-llamacpp-build-recipe.md` lines 58-72 (sm_120 build)
- L7. `git -C vendor/llama.cpp log -1 --format='%h %cd' --date=short` → `4fc4ec5 2026-07-01`; `git -C tmp/qwen38/llama.cpp log -1 --format='%h %cd %s' --date=iso` → `b81c99b 2026-09-02`; `grep -rl -i -E "glm5.?next" vendor/llama.cpp/src tmp/qwen38/llama.cpp/src | wc -l` → 0
- L8. `logs/glm-53-flash-facts/chat_template.jinja` line 2: an effort other than `low` or `high` becomes `max`
- L9. `logs/glm-53-flash-fit/fit_estimate.py` lines 60-64: the output head is taken as the largest non-F32 `embed_head` tensor, which for the unsloth files is the Q8_0 `token_embd`
- L10. `nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu,pstate --format=csv` before the measurement: PRO 6000 0 MiB, PRO 5000 856 MiB, both at P8; no process listed by `--query-compute-apps`
<!-- complete -->
