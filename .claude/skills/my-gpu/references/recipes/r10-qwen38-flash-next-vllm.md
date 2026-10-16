# R10 - Qwen3.8-Flash-Next on one 96 GB card (vLLM, embedding table off the card, MTP, 262k context)

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); evidence round E30 (H107, H108, H109 vLLM arm) in the [experiments log](../experiments/quantized-inference-experiments.md).

A 180B hybrid MoE (125B language model with 6B active, 51B n-gram per-layer-embedding table, 4B MTP head) serves at the full 262,144-token window on the RTX PRO 6000 alone, because the 47.68 GiB embedding table stays off the card: vLLM 0.31.0 keeps it in pinned host RAM (merged PR 54371, current command below); the E30 measurements used the unmerged PR 54129, which read it from NVMe. Speculative decoding with the checkpoint's own MTP head (3 draft tokens) raises bs=1 decode from 66.5 to 89.3 tok/s.

The Star Colonel's recommended option for this model is [`r11`](r11-qwen38-flash-next-freetoken.md) (FreeToken, no engine patch, 8.7% lower bs=1 decode than this recipe with MTP 3).

## Current command - vLLM 0.31.0, embedding table in host RAM (2026-10-16)

PR 54129 was closed unmerged on 2026-09-26. vLLM 0.31.0 (released 2026-10-05) instead carries merged PR 54371, which keeps the 47.68 GiB embedding table in pinned host RAM and lets the GPU read rows through UVA. No patch is needed. The launcher is `tmp/qwen38/serve_vllm_v031.sh`, installed by `tmp/qwen38/install_vllm_v031.sh` (`uv pip install "vllm==0.31.0" --torch-backend=auto`).

```bash
# prerequisites: the r0 env (conda CUDA 13.2); checkpoint in ~/.cache/huggingface/hub (listed in NVME_PINNED)
export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
vllm serve RadixArk/Qwen3.8-Flash-Next-NVFP4 --revision 7b719225242aacd3dbd3f9407468c2ee9a9d2594 \
  --port 8011 --served-model-name qwen38-flash-next \
  --tensor-parallel-size 1 --max-model-len 262144 --gpu-memory-utilization 0.95 --max-num-seqs 4 \
  --enable-prefix-caching --no-enable-flashinfer-autotune --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"revision":"7b719225242aacd3dbd3f9407468c2ee9a9d2594"}' \
  --engram-config '{"cpu_offload": true}'
```

Claude Code on this server - the launcher from the general recipe [`r12`](r12-claude-code-local-model.md), kept in the my-gpu skill; this block rebuilds it. The aliases carry the served name `qwen38-flash-next`, because vLLM rejects any other name (claude strips `[1m]`); 229,376 = the 262,144-token context minus 32,768 output tokens; `xhigh` is the highest effort the chat template accepts (`max` and `high` raise "Unexpected reasoning effort"). The script defaults to Strata ([`r13`](r13-qwen38-flash-next-strata.md)), so run it with `QWEN38_BASE_URL=http://127.0.0.1:8011` for this server.

```bash
cat > ~/.claude/skills/my-gpu/scripts/claude-qwen38.sh <<'EOF'
#!/bin/sh
# claude-qwen38 - runs Claude Code against Qwen3.8-Flash-Next served on this workstation; arguments pass through
# Strata on 8012 (r13) by default; QWEN38_BASE_URL=http://127.0.0.1:8011 selects vLLM (r10)
unset ANTHROPIC_API_KEY CLAUDE_CODE_OAUTH_TOKEN

export ANTHROPIC_AUTH_TOKEN='local'
export ANTHROPIC_BASE_URL="${QWEN38_BASE_URL:-http://127.0.0.1:8012}"
export ANTHROPIC_MODEL='qwen38-flash-next[1m]'
export ANTHROPIC_DEFAULT_OPUS_MODEL='qwen38-flash-next[1m]'
export ANTHROPIC_DEFAULT_SONNET_MODEL='qwen38-flash-next[1m]'
export ANTHROPIC_DEFAULT_HAIKU_MODEL='qwen38-flash-next[1m]'
export CLAUDE_CODE_SUBAGENT_MODEL='qwen38-flash-next[1m]'
export CLAUDE_CODE_AUTO_COMPACT_WINDOW='229376'
export CLAUDE_CODE_EFFORT_LEVEL='xhigh'

exec claude "$@"
EOF
chmod 755 ~/.claude/skills/my-gpu/scripts/claude-qwen38.sh
QWEN38_BASE_URL=http://127.0.0.1:8011 ~/.claude/skills/my-gpu/scripts/claude-qwen38.sh -p "<task>"
```

- **Footprint** - 79.45 GiB weights on the card, KV cache 8.64 GiB = 298,985 tokens (1.14 full-window requests), 92,174 MiB used at ready; embedding table pinned in host RAM, engine process resident set 70.9 GB
- **Speed, one smoke run** - bs=1 decode 101.59 tok/s over a 2,048-token streamed output, first token 0.32 s; the whole output stayed inside the reasoning block and MTP mean acceptance length fell to 1.76-1.85 on it (2.44-3.03 on short requests), so this is one run, not a benchmark
- **Startup** - 884 s to `/health` 200 on the first start: weight load 349 s, FlashInfer fused-MoE JIT about 6 min, a sampling JIT about 75 s
- **`--revision` is mandatory offline** - a download by commit hash writes no `refs/main`, so `HF_HUB_OFFLINE=1` without `--revision` stops with `LocalEntryNotFoundError`; the MTP draft config does not inherit the target revision, hence `revision` inside `--speculative-config`
- **`--engram-config`** - `cpu_offload` already defaults to true when the model has PLE layers on CUDA; under WSL2 it requires `VLLM_WSL2_ENABLE_PIN_MEMORY=1` ("Engram CPU offload requires UVA support"); `VLLM_PLE_MMAP*` and `VLLM_PLE_CPU_OFFLOAD` do not exist in 0.31.0
- **Anthropic Messages API** - `POST /v1/messages` and `/v1/messages/count_tokens` are on by default; reasoning returns as `thinking` blocks, tool calls as `tool_use` blocks
- **Claude Code** - with an earlier plain launcher (no `[1m]`, compact or effort settings) Claude Code 2.1.301 completed a 6-turn task (write `fib.py` and tests, run them) in 22.9 s with every request answered 200; the launcher above has not yet run against vLLM
- **Not measured on 0.31.0** - agent benchmark trials, outputs past 2,048 tokens, prefill rates

## Previous command - nightly with PR 54129 (E30 measurements)

```bash
# prerequisites: the r0 env (conda CUDA 13.0) and vLLM nightly 0.28.1rc1.dev284 with PR 54129 applied
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
export VLLM_PLE_MMAP=1 VLLM_PLE_MMAP_READAHEAD=8192
vllm serve RadixArk/Qwen3.8-Flash-Next-NVFP4 --port 8011 --served-model-name qwen38-flash-next \
  --tensor-parallel-size 1 --max-model-len 262144 --gpu-memory-utilization 0.95 --max-num-seqs 4 \
  --enable-prefix-caching --no-enable-flashinfer-autotune --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

The tested launcher is `tmp/qwen38/serve_vllm.sh`, started with `GPU_UTIL=0.95 SPEC_CONFIG='{"method":"mtp","num_speculative_tokens":3}'`.

- **Footprint with MTP** - 79.43 GiB weights resident, 47.68 GiB embedding table on NVMe, KV cache 8.5 GiB = 293,317 tokens = 1.12 full-window requests
- **Memory setting** - MTP needs `--gpu-memory-utilization 0.95`; at 0.93 startup stops with "7.57 GiB KV cache is needed, which is larger than the available KV cache memory (6.58 GiB)"
- **Speed, bs=1, MTP** - decode 89.3 / 86.8 / 91.1 tok/s over 1,024 / 4,096 / 4,096-token outputs (median 89.3, 1.34x no MTP), first token 0.23-0.25 s; mean acceptance length 2.32-2.72 tokens per step, acceptance by draft position 0.66-0.79 / 0.43-0.57 / 0.23-0.41; measured with temperature 0 and a forced output length
- **Without MTP** - 74.35 GiB weights and KV for 488,743 tokens (1.86 full-window requests) at 0.93; decode 66.5 tok/s at short context on an idle card, first token 0.2 s; a 16,384-token output averages 47.5 tok/s (about 46 from token 5,120 on)
- **Prefill** - a 9,170-token prompt prefills in 7.97 s cold and 2.20 s with the prefix cached (without MTP)
- **Startup** - weight load 94-102 s from a warm page cache; engine init 459 s on the first start, including a ~6 min FlashInfer fused-MoE JIT cached under `~/.cache/flashinfer`, and 35 s on later starts
- **Sampling** - keep the checkpoint's `generation_config.json` defaults (temperature 1.0, top_p 0.95, top_k 20); two greedy (temperature 0) runs of a long code task never left the reasoning block (8,027 and 16,384 tokens, no answer)
- **Free card required** - the load needs ~90 GiB; under WSL2 another process's VRAM is evicted rather than refused, and the engine then fails its staging check at 0.0 GiB free (load took 1,142 s on a shared card) - launch only when `nvidia-smi -i 1` reads under 1 GiB used
- **One card only** - pipeline parallelism raises NotImplementedError whenever `ple_layer_ids` is set (`config.py:879`), so the model cannot be split across the PRO 6000 and PRO 4000
- **Check the patch** - GNU patch once rejected 4 hunks of PR 54129 without stopping; the table is then allocated densely in VRAM and the load fails with a 95.37 GiB OOM
- **Tool calling** - the chat template emits `<tool_call><function=…>`; `qwen3_xml` is the parser the vLLM recipe page for this model uses, and `qwen3_coder` selects the same parser class in this nightly; exercised in the E30 agent benchmark, where an earlier trial received 53 responses carrying 78 tool calls and the recorded trial 60 responses, all parsed into structured `tool_calls`; 4 of the 60 carried arguments the harness could not use (no `commands` key once, `commands` as a string that is not valid JSON twice, a call to a nonexistent `write_file` tool once)
- **Agent benchmark, one trial** - Meta-Harness on the E30 task ([spec](../experiments/e30-agentic-codegen-benchmark-spec.md)), 2026-09-13: reward 0 at the 60-turn limit after 514 s of the 2,700 s agent timeout; 60 requests, 1,597,263 prompt tokens (86% from the prefix cache), 31,493 generated; decode 75.8 tok/s and prefill 6,587 tok/s under the growing agent context; the agent wrote 4 configuration files and no source, and both turns that wrote `src/index.ts` were among the 4 with unusable arguments
- **Agent benchmark, second sample** - 2026-09-13 23:41, same server, agent given a `write_file` tool and no turn limit: reward 1 (5 of 5 checks, build ok) at the 14,400 s timeout after 212 turns, but a Galata screenshot shows the extension does not work in use (its widget has no `id`, so the shell refuses to add it); 211 requests, 12,761,750 prompt tokens (94% cached), 1,005,994 generated, prefill 5,305 tok/s, decode 75-100 tok/s per request from the server log. 97 replies carried no tool call because the thinking block degenerated into repeated tokens, mostly past 58k tokens of context, and 18 replies that never stopped took 195 of the 238 request-minutes (no `max_tokens` in the harness; the 900 s client timeout retried each up to five times). From 2026-09-14 the benchmark sends `max_tokens` 65,536 and `presence_penalty` 1.0 with every request; the chat template's reasoning effort is `xhigh` by default, the highest it accepts
- **Host driver 616.92 or later** - on driver 596.72 a prefix-cache hit on a cached recurrent (Mamba) state returned garbage from the first token for some prompt shapes: the 21,445-token, 4-tool agent request gave a bad cache fill 12 of 15 times (MTP acceptance under 0.10), fresh prefills were always clean, and every E30 agent trial on that driver ended in a reasoning loop with no tool call ([`DEF-ENV-11`](../defects.md), replay in `notebooks/03-kj-e30-degeneration-replay.ipynb`); after the upgrade to 616.92 the same server command gave 0 bad fills in 18 and bs=1 MTP decode 98.2 / 84.2 / 71.0 tok/s (median 84.2, the third run with the card at 86 C), the same class as on 596.72
- **Agent benchmark, third sample (driver 616.92)** - 2026-09-14 21:47, DeepSeek Harness headless: reward 0 (3 of 5 checks, build failed on two uncompiled type errors, no CSS written) after 44 coherent steps and 381 s; 45 requests, 1,895,395 prompt tokens (89% cached), 26,797 generated, decode 85.3 tok/s, prefill 6,478 tok/s; the run ended with a reply at 62k tokens of context that lost track of its tool results and carried no tool call (MTP acceptance 18-29% on that reply against 50-63% before), not with repetition
- **Agent benchmark, fourth sample (driver 616.92)** - 2026-09-14 21:56, Meta-Harness with `write_file`: a correct extension (command, launcher item, three `@keyframes` rules, reduced-motion rule) built with exit 0 by step 144 of 228 and 40 minutes, then no reward, because the agent never confirmed the harness's two-step `task_complete` and a Ctrl-D at step 227 exited the shell before the verifier ran; 228 requests, 15,313,660 prompt tokens (95% cached), 225,253 generated, decode 52.5 tok/s, prefill 5,146 tok/s; past 99k tokens of context 62 replies carried no tool call and MTP acceptance fell to 0.34-0.40
- **Agent benchmark, fifth sample (driver 616.92, goal rounds)** - 2026-09-15 09:28, DeepSeek Harness with goal rounds (patched headless runner that waits for `dsh-goal-round-driver`, `create_goal` instruction appended by the launcher): the continuation worked (round 1 started the second turn 1 ended), but round 1 wrote nothing, decided its tool results were fabricated and ended in a 65,536-token `...` runaway that stopped the goal driver on `max-tokens`; reward 0 on the unchanged template (build ok, no CSS), 2,163 s, 21 requests, 1,711,095 prompt tokens (87% cached), 161,334 generated, decode 86.5 tok/s measured with the card throttled at 91 C and inflated by the runaway at MTP acceptance 1.00
- **Not measured** - MTP on outputs past 4,096 tokens, MTP with 1 or 2 draft tokens, and MTP acceptance at the checkpoint's sampling temperature

## Upstream status

Checked on 2026-09-13; none of these was tested here.

- **PR 54129** (embedding table read from NVMe) - still open, so the recipe depends on applying it to the nightly
- **Official checkpoint** - `nvidia/Qwen3.8-Flash-Next-NVFP4` keeps attention weights in BF16; its model card serves with 1 MTP draft token
- **vLLM recipe page** (updated 2026-09-10) - uses `qwen3_xml`; reports MTP slower than no MTP on 4x H100
- **Embedding table in host RAM** - a primitive-ai NVFP4 build reports 74.4 tok/s single-stream and ~570 ms first token on an RTX PRO 6000 with `VLLM_PLE_CPU_OFFLOAD=1` and `VLLM_PLE_OFFLOAD_READY_TIMEOUT=1800`, using about 100 GB of host RAM; the flag does not exist in nightly 0.28.1rc1.dev284 (E30-H108)
- **DGX Spark** - MTP with 3 draft tokens reported at 36.8-45.8 tok/s
- **Open vLLM PRs that may change this recipe** - 56577 (FP8 MTP head), 55557 (FP8 KV cache on the Qwen Sparse Attention layers), 56273 (packed NVFP4 embedding table), 56240 (FlashInfer PrimTS kernels for Qwen Sparse Attention)
- **SGLang** - PR 39126 (embedding table read from a file) is merged
- **llama.cpp** - issue 28734 reports qwen4exp decode slowing linearly with context length
