# R11 - Qwen3.8-Flash-Next on one 96 GB card (FreeToken, every expert in the GPU cache, table read from disk, 262k context)

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence round E30 (H110, H111, H112) in the [experiments log](../experiments/quantized-inference-experiments.md).

The Star Colonel's recommended serving option for Qwen3.8-Flash-Next. FreeToken supports the model upstream, so no engine patch is needed: its offload strategy holds all 24,576 routed experts in the GPU cache, reads the 47.7 GiB n-gram embedding table from the checkpoint files, and decodes at 87.2 tok/s bs=1 without speculative decoding. That is 8.7% below vLLM with MTP 3 ([`r10`](r10-qwen38-flash-next-vllm.md), 95.5 tok/s in the same session), with a KV cache for 363,712 tokens (1.39 full-window requests, 1.24x r10).

```bash
# FreeToken nightly: wheels built from commit e0886ccfb, installed into a python 3.12 venv
BASE=https://github.com/FlashML-org/FreeToken/releases/download/nightly
uv venv .venv --python 3.12
UV_TORCH_BACKEND=cu130 VIRTUAL_ENV=$PWD/.venv uv pip install \
  "freetoken[accel] @ $BASE/freetoken-0.1.2%2Bge0886ccfb-cp312-cp312-linux_x86_64.whl" \
  "freetoken_kernel_cache @ $BASE/freetoken_kernel_cache-0.1.2%2Bcu130.ge0886ccfb-py3-none-linux_x86_64.whl"

# serve on P6 (selected by UUID) with the r0 env exported for the JIT kernels
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1
ft serve --model ~/.cache/huggingface/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4/snapshots/<revision> \
  --gpu GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5 --host 0.0.0.0 --port 8011 --served-model-name qwen38-flash-next \
  --moe-strategy offload --moe-cache-auto --kv-reserve-tokens 262144 --ple-backend disk \
  --max-seq-len-override 262144 --max-running-requests 4 --cache-type radix --enable-special-token-ckpt
```

The tested launcher is `tmp/freetoken/serve_ft.sh`; the install log is `logs/e30-freetoken-install.log`.

- **Why it is the recommendation** - Qwen3.8 support is merged upstream (FreeToken PRs #257 and #311), where r10 depends on an unmerged vLLM PR applied to a nightly; the KV cache holds 1.24x as many tokens; bs=1 decode is 8.7% lower than r10 because FreeToken has no speculative decoding for this model yet
- **Strategy flag** - `--moe-strategy fused` is refused for NVFP4 experts ("nvfp4 experts require --moe-strategy offload or cpu"); with `offload` and `--moe-cache-auto` the cache resolved to 24,576 slots = all 48 x 512 experts at 2,772,480 B each, so decode fetches no expert over PCIe
- **Footprint** - 63.3 GiB of expert banks also held in host RAM (no pinned-memory error under WSL2 on this 503 GB host); KV cache 8.59 GiB = 363,712 tokens; 24 recurrent-state slots; 9.26 GiB VRAM free after CUDA graph capture for batch sizes 1, 2 and 4
- **Startup** - 121 s from launch to serving with a warm page cache (weights 22 s, expert banks 53 s, KV sizing and CUDA graphs 23 s); the first request after startup took 114 s, with its prefill starting about 112 s after it was sent; later requests show first token in 1.2-2.1 s
- **Speed, bs=1** - decode 88.1 / 87.2 / 75.5 tok/s over three 4,096-token forced outputs at temperature 0 (median 87.2), first token 1.23-2.08 s for an 83-token prompt; the third run fell to 72.1 tok/s over its last 1,024 tokens when the card reached 91 C with the thermal slowdown active ([`DEF-ENV-12`](../defects.md)); vLLM r10 with MTP 3, measured immediately before on the same card: 95.4 / 96.5 / 95.5 tok/s, first token 0.23-0.28 s
- **Tool calling and reasoning** - `--tool-call-parser auto` selects `qwen3_coder` and `--reasoning-parser auto` selects `qwen3` for this model; a one-tool probe returned a structured `bash` call with finish_reason `tool_calls`; the chat template accepts reasoning effort `low`, `medium` and `xhigh` (default `xhigh`)
- **Sampling** - `--sampling-defaults model` (the default) fills temperature 1.0, top_k 20 and top_p 0.95 from the checkpoint; requests honour `ignore_eos` and ignore `min_tokens`
- **Agent benchmark** - the E30 DeepSeek Harness goal-round trial passed on this server with reward 1 and all five static checks (E30-H112): 94 steps and 110 tool calls in 1,283 s, context up to 118,727 tokens, 98.4% of the 7.67 M prompt tokens served from the radix cache, no reply hit `max_tokens`; the same trial on vLLM r10 with MTP 3 scored 0 and ended in a 65,536-token runaway reply; one trial per engine, so the pass does not separate the engine from sampling variance, and the model still misread file-state guard errors as sandbox denials before checking the files on disk
- **Decode by context length** - from the server log during that trial: median 86.2 tok/s below 50,000 tokens of context, 48.2 at 50,000-100,000 and 57.4 above 100,000, with the card at 89 C mean and the thermal slowdown active in 57 of 90 samples
- **Monitoring** - `/metrics` returns 404; readiness is `/health` (`status` loading, then ok), counters are `/v1/stats` or `ft ctl --base-url http://127.0.0.1:8011 stats`, cache geometry is `ft ctl --base-url http://127.0.0.1:8011 cache`
- **Free card required** - launch only with P6 empty, as for r10; the measured start had 93.87 GiB free
- **Nightly pin** - the nightly release is a rolling tag; if the pinned wheels are no longer published, build from source at commit e0886ccfb
- **Not measured** - outputs past 4,096 tokens, prefill of long prompts, `--ple-backend pinned`, concurrency above 1

## Upstream status

Checked on 2026-09-15; none of these was tested here.

- **Speculative decoding** - not implemented for Qwen3.8-Flash-Next: `models/qwen4_exp/weight.py` drops the checkpoint's `mtp.*` head at load; issue #421 asks for it and has no maintainer reply
- **Related speculative work** - DSpark draft/verify for DeepSeek-V4 in the unmerged #70 series; DFlash PR #258 covers Qwen3.6-35B-A3B only
- **WSL2 pinned memory** - PR #233 (probe the real WSL pin budget instead of assuming 40% of RAM) is open
- **Design paper** - [`../../references/papers/[paper digest] FreeToken.md`](../../references/papers/%5Bpaper%20digest%5D%20FreeToken.md) (arXiv 2608.16157); its benchmarks predate Qwen3.8 support
