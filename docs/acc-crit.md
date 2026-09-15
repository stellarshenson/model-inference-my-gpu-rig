# Acceptance Criteria

**Canonical Acceptance Criteria Document**

Acceptance criteria for the gpu-benchmark project.

## Authors

- `@kj` Konrad Jelen

## Serving `SERVE`

The inference engine, its endpoint and the model it serves

- [x] `ACC-SERVE-1` **Qwen3.8-Flash-Next served over an OpenAI-compatible endpoint** - CRITICAL; a local endpoint answers /v1/chat/completions with Qwen3.8-Flash-Next and returns a finite, non-empty completion
  - evidence: 2026-09-13 POST /v1/chat/completions on 127.0.0.1:8011, model qwen38-flash-next, returned content 'ready' with finish_reason stop and 28 completion tokens
  - test: curl the endpoint with a one-line prompt and assert a non-empty choices[0].message.content
  - test-tags: FUNCTIONAL, MANUAL
  - mechanism: 2026-09-02T08:04:00Z @kj vLLM nightly 0.28.1rc1.dev284+gc00091e02 patched with PR 54129 is the only vLLM that can do this - main registers Qwen4Exp but ships no PLE offload, and without offload the checkpoint exceeds the card; SGLang main has no qwen4_exp model file at all, so it is not a candidate
  - log: 2026-09-02T08:04:00Z @kj added
  - log: 2026-09-13T10:34:13Z @kj closed
- [ ] `ACC-SERVE-2` **Weights are 4-bit quantized** - HIGH; the served checkpoint is a 4-bit quantization of Qwen3.8-Flash-Next, not fp8 or bf16
  - test: read the served model's quantization config and assert a 4-bit scheme (NVFP4 or a Q4-class GGUF)
  - test-tags: FUNCTIONAL
  - mechanism: 2026-09-02T08:04:18Z @kj the bf16 release is 335 GiB against 119.5 GiB of total VRAM, so 4-bit is the capacity enabler rather than a speed choice; the per-layer-embedding table is the exception and may sit at FP8, since PR 53899 states NVFP4 PLE is not supported for offload
  - log: 2026-09-02T08:04:18Z @kj added

## Context window `CTX`

The usable context length and how it is reached

- [ ] `ACC-CTX-3` **Native 262,144-token context without RoPE scaling** - HIGH; the endpoint accepts a 262,144-token request and no YaRN or other RoPE scaling is configured
  - test: start the server with the native window and assert max_model_len is 262144 and rope_type is not yarn
  - test-tags: FUNCTIONAL
  - mechanism: 2026-09-02T08:04:18Z @kj the model card warns that all open-source frameworks implement static YaRN, so a scaling factor set for long contexts degrades shorter ones; the user chose the stock window, so scaling stays off
  - log: 2026-09-02T08:04:18Z @kj added

## Capacity `CAP`

How the model is made to fit the available VRAM

- [x] `ACC-CAP-4` **Model fits without disturbing the Ada card's foreign workload** - CRITICAL; the deployment runs on the Blackwell cards only; GPU index 2 (RTX 5000 Ada) is never allocated
  - evidence: serve_vllm.sh pins CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1; the model runs on P6 alone at 89,782 MiB and GPU index 2 read 889 MiB while serving, the same 889 MiB it held before launch
  - test: read nvidia-smi and torch mem_get_info on index 2 before and after startup and assert no change attributable to this process
  - test-tags: MANUAL
  - mechanism: 2026-09-02T08:04:18Z @kj index 2 carries a foreign workload that must not be touched, and it is sm_89 so it has no FP4 tensor cores and cannot run an NVFP4 checkpoint anyway; vLLM also refuses to mix compute capabilities across ranks
  - log: 2026-09-02T08:04:18Z @kj added
  - log: 2026-09-13T10:34:13Z @kj closed

## Performance `PERF`

Throughput and latency for the intended single-user workload

- [ ] `ACC-PERF-5` **Single-stream decode stays in the reported band** - MEDIUM; batch-1 decode reaches at least 60 tok/s at the native window with the embedding table off-card
  - test: run a single-stream generation of 128 tokens and report tok/s, comparing against the fully-resident case where it fits
  - test-tags: FUNCTIONAL
  - mechanism: 2026-09-02T08:05:21Z @kj the per-layer-embedding table is an embedding lookup, so offloading it costs tens of KB per token rather than whole expert matrices, and third-party runs on this same card measured 87.3 tok/s mmapped against ~87 resident; only 6B of 125B parameters are active per token
  - log: 2026-09-02T08:05:21Z @kj added
- [ ] `ACC-PERF-6` **Server is tuned for one user, not for throughput** - MEDIUM; prefix caching is on and concurrency limits are set for a single stream rather than for aggregate throughput
  - test: inspect the launch flags and assert prefix caching enabled and a low max concurrent sequence count
  - test-tags: MANUAL
  - mechanism: 2026-09-02T08:05:21Z @kj the campaign's law is that batching is the first-order throughput lever and irrelevant to one user, while prefix caching gives 4.26x wall-clock and 12.5x lower time-to-first-token on shared prefixes; MTP speculative decoding is the natural single-user lever but is reported to fail startup at the full 262,144 window
  - log: 2026-09-02T08:05:21Z @kj added

