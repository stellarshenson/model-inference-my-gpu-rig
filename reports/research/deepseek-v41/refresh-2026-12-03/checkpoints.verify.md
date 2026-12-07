# checkpoints.md verification - 2026-12-03

Verdict: CORRECTED. The support verdict, the exact commands, the checkpoint sizes and the 1017 release dates reproduce from the sources. Two cited issue states are refuted, one throughput figure is misattributed, and three details need the right values.

Sources re-fetched on 2026-12-03: the HF API `unsloth/DeepSeek-V4.1-Flash-1017-GGUF?blobs=true` with its commit history and `engram/README.md`; the HF API, commit history and raw `config.json` of `deepseek-ai/DeepSeek-V4.1-Flash-1017` and `deepseek-ai/DeepSeek-V4.1-Flash`; llama.cpp PRs #31086, #31185, #33316 and #33510, releases b11870, b12233 and v1.1.0, and the llama-server README; the vLLM and SGLang pull requests and issues; Unsloth's docs page; the shi3z and hanxiao run notes; the local NAS archive and the host hardware. Tensor types were re-read from the first 7 MB of all nine UD-Q4_K_XL shards.

## CONFIRMED

- Support verdict. UD-Q4_K_XL totals 500.71 GB / 466.32 GiB with the native MXFP8 table, 459.23 GB / 427.70 GiB with the Q6_K table and 408.55 GB / 380.49 GiB with IQ4_NL; UD-Q8_K_XL totals 508.38 / 473.46, 466.90 / 434.84 and 416.21 / 387.63. All fit 503.2 GiB. Every figure reproduces byte-exactly from the live HF blob metadata. The host measures 503.21 GiB MemTotal, and GPU 1 is an RTX PRO 6000 Blackwell Max-Q, 97,887 MiB = 102.59 GB, exactly the report's 102.6 GB / 95.6 GiB.
- Tensor types. All nine UD-Q4_K_XL shards: 288.778 GB MXFP4 (type 39) experts, 202.758 GB MXFP8 (type 43) Engram and 9.166 GB dense (8.692 GB Q8_0, type 8, plus 0.474 GB F32, type 0). No 2-bit tensor in any shard; the dense tensors are Q8_0 or higher.
- Exact commands. The pin `dfcee0ec8d6b874c6663eca0fc55d90ab32534c8` is the live HEAD of the Unsloth repo; the Q6_K table exists at 161.28 GB; `--exclude "UD-Q4_K_XL/*-00008-of-00009.gguf"` matches the slot that Unsloth's `engram/README.md` names for UD-Q4_K_XL, and that README documents the same `--ple` load with the table shard absent. Every flag in the server line is documented in the llama-server README, and `--ple` is documented as the alias of `--shard` for extra GGUF shards. The README also confirms that b12233 and newer read MXFP8 tables as F8_E4M3 and produce wrong output without an error, as the report says.
- llama.cpp dates. PR #31086 merged 2026-10-25T01:43Z, release b11870 published 2026-10-25T02:15Z. PR #31185 merged 2026-11-09T18:41Z, release b12233 published 2026-11-09T19:15Z. PR #33316 open with last commit 2026-11-29T19:08Z. PR #33510 merged 2026-12-02. Release v1.1.0 published 2026-11-26.
- Official 1017. Created 2026-10-17T02:40Z; weights commit `1bae0e10` 2026-10-17T05:46Z; main `08c8657f` 2026-11-10 is `Add chat template (#11)`; 48 shards, 510,311,062,017 B = 510.31 GB / 475.26 GiB; shards 47+48 = 203,073,077,576 B. The live `config.json` carries `engram_layer_ids [1, 14]`, `engram_n_heads 8`, `engram_head_dim 256`, `engram_max_ngram_size 4` and `engram_num_embeddings [384006168, 384016682]` under `text_config`.
- The 09-10 release. Commit `314113f8` dated 2026-10-16; 48 shards; 510.31 GB / 475.27 GiB.
- NAS archive. `du -sb` returns 510,311,074,523 B, exactly the report's measured value; the two Engram shards are 101,535,150,936 and 101,537,926,640 B.
- Quality numbers. The Unsloth docs table matches every KLD and top-1 pair in the report, including 9.00e-3 / 4.46e-3 with 98.2% / 98.5% for UD-Q4_K_XL and 4.76e-3 / 2.81e-3 with 98.5% / 98.7% for UD-Q8_K_XL, and the benchmark row AIME25 97.08 / GPQA-D 90.47 / LCB v6 85.90 / average 87.68. The four Engram table sizes 110.60, 135.17, 161.28 and 202.76 GB match.
- Measured anchors. shi3z: 37.20 +/- 1.23 tok/s at `-ncmoe 9`, 95.2 GB VRAM, Ryzen 9 9950X, 123 GiB RAM. hanxiao: 76.0 tok/s at `--n-cpu-moe 12` on a GCE RTX PRO 6000 with 180 GiB RAM.
- Bug evidence. Issue #32367 (open, 2026-11-16) reports UD-IQ1_M garbage with op offload and a fix with `--no-op-offload`, and states about 88 tok/s prefill on 2.6k tokens. Issue #31385 (open, 2026-10-29) reports the UD-Q4_K_XL error `invalid ggml type 43`; a 2026-11-17 comment reports the same file returning gibberish on 8x RTX PRO 6000.
- Scope counts. HF search `DeepSeek-V4.1-Flash` returns 918 repos; `filter=awq` returns 0; `filter=gptq` returns 18. ggml-org publishes only Q2_K and Q2_K_S. Downloads: Unsloth 1,177,963, ISTA 2,696,248, NVIDIA NVFP4 83,077, LibertAIDAI 701. All match. ggml-org read 8,252 at 11:46 and 8,579 at 12:12; that is counter drift within the day.

## CORRECTED

- Unsloth revision date. The table pairs revision `dfcee0ec` with "revised 2026-10-29". That revision is the 2026-11-15 commit `Document swapping the Engram table with llama.cpp --ple (#17)`, and the repo `lastModified` is 2026-11-15T03:47Z. Right value: the quant files were last changed on 2026-10-29 (`Better quants update`); the pinned revision dates 2026-11-15.
- UD-Q4_K_XL dense mix. "Q8_0 and lower-bit mix" is wrong. Shard 9 holds 8.692 GB Q8_0 plus 0.474 GB F32, all at or above Q8_0.
- Decode estimate dense input. The measured dense payload is 9.166 GB, not 9.03 GB per-layer plus a separate 0.70 GB output head, which totals 9.73 GB. With 9.166 GB the UD-Q4 central is about 14.5 tok/s (10.5-23.7), not 14.4; UD-Q8 at 13.0 is unchanged because its 16.0 GB is an estimate, not a header measurement.
- diffbot throughput. The card claims 277-289 output tok/s on the CPU runtime and 224.1 tok/s GPU-only, not "105-110 tok/s on 2x RTX PRO 6000". The 105-110 tok/s figure is Nateemerson's claim for its pack. Right value for the diffbot row and shortlist item 4: 277-289 tok/s, with 214.8-223.2 tok/s decode at 46K.

## REFUTED

- "vLLM issues #56837 and #56892 ... are open on 2026-12-03." Issue #56892 was closed as completed on 2026-11-30. Right value: #56837 open, #56892 closed. The conclusion that stock vLLM fails on sm_120 still rests on the open #56837, the missing SM120 sparse-MLA kernel for topk 1152.
- "SGLang issue #31578 (SM120 sparse prefill) is open." It was auto-closed for inactivity on 2026-09-21 and has not been open since. Right value: closed 2026-09-21. The report's claim that stock SGLang fails on sm_120 for V4.1 has no live source, and open question 7 must drop #31578 from the open set.
- The refuted items are engine-status lines, not the checkpoint support verdict. The support verdict, the exact commands and the checkpoint sizes stand; NVFP4 remains blocked by open vLLM #56837.

<!-- complete -->
