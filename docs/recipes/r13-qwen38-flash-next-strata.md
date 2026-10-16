# R13 - Qwen3.8-Flash-Next on one 96 GB card with Strata, serving Claude Code (262k context)

From the campaign SOTA design ([`../quantized-inference-sota.md`](../quantized-inference-sota.md)); measured 2026-10-16 (round E33, not yet registered in the [experiments log](../experiments/quantized-inference-experiments.md)); raw data in `reports/results/e33/`.

[Strata](https://github.com/Niko1221/Strata) (MIT, v0.1.44.1, commit `296b59d2`) is an engine built for this one model on top of llama.cpp/ggml. It serves a 3.5-bit GGUF (ISTA-DASLab GSQ-RCO IQ3_S) with the model's own MTP head as a 4-token draft. On the RTX PRO 6000 every one of the 24,576 routed experts fits in VRAM, and single-user decode runs at about 180 tok/s at the full 262,144-token window - about twice vLLM with NVFP4 weights on the same card ([`r10`](r10-qwen38-flash-next-vllm.md)). It answers the OpenAI and the Anthropic Messages API, so Claude Code runs on it directly ([`r12`](r12-claude-code-local-model.md)).

```bash
# install once: clones, compiles the engine for sm_120 against /usr/local/cuda (13.2), downloads 83.6 GB + 5.2 GB MTP tensors
git clone https://github.com/Niko1221/Strata.git tmp/strata && cd tmp/strata
./setup.sh --yes --family qwen --model IQ3_S --gpu 1 --port 8012 --context 262144 \
  --data-dir /home/lab/.cache/strata-data --no-start
# serve: the generated script pins CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 on the engine
nohup setsid bash -c './run-iq3_s.sh 2>&1 | tee ../../logs/e33-strata-serve.log' >/dev/null 2>&1 &
until curl -sf http://127.0.0.1:8012/health | grep -q '"loaded": true'; do sleep 10; done
# Claude Code on it, interactive or headless: the launcher from the my-gpu skill (r12)
~/.claude/skills/my-gpu/scripts/claude-qwen38.sh
~/.claude/skills/my-gpu/scripts/claude-qwen38.sh -p "<task>" --permission-mode bypassPermissions --max-turns 30
```

The engine arguments setup writes into `tmp/strata/strata-iq3_s.json`:

```text
strata --pack iq3_s --native Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
  --ple-gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf --expert-profile data/expert-profile.bin
  --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp <data>/mtp/rt --max-context 262144 --kv int8
```

The Claude Code launcher, built by the general recipe [`r12`](r12-claude-code-local-model.md) and kept in the my-gpu skill; this block rebuilds it. Strata ignores the model name; the served name `qwen38-flash-next` keeps the same script valid for vLLM ([`r10`](r10-qwen38-flash-next-vllm.md), `QWEN38_BASE_URL=http://127.0.0.1:8011`); 229,376 = the 262,144-token context minus 32,768 output tokens; `xhigh` is the highest effort the Qwen3.8 chat template accepts.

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
```

- **Speed, `bench.sh` (3 runs per test, medians, temperature 0, thinking off)** - short chat decode 187.1 tok/s (166.3-250.0), first token 0.20 s; fresh 4K prompt read 4,700 tok/s, first token 0.87 s; fresh 16K prompt read 5,871.5 tok/s, first token 2.75 s; agent session (system prompt, 4 tools, 5 growing turns) decode 180.9 tok/s, first token 0.86 s per turn, 68.6% of prompt tokens from the conversation cache; whole suite 42 s
- **Speed, streamed answers** - 2,048-token prose with reasoning off 178.5 and 183.4 tok/s, first token 0.38 s cold and 0.04 s with the prompt cached; with default reasoning 177.5 tok/s over 8,192 tokens, first answer token after 17.1 s of thinking; MTP drafts accepted 1,043 of 1,864 (56%) on the prose run
- **Footprint** - 58,456 MiB on the card: experts 46.84 GiB (24,576 of 24,576 slots, none served from RAM or CPU), MTP draft 1,098 MiB, KV cache int8 for 262,144 tokens; 27.7 GB of VRAM still free; engine resident set 52-53 GB of host RAM with the expert arena pinned (`cudaHostRegister PORTABLE ok`)
- **Startup** - 155 s to `/health` reporting `loaded: true` (experts read at 1.52 GiB/s for 130 s); the engine compile took under 2 minutes; first install 71 minutes, almost all of it the download at about 23 MB/s
- **Claude Code** - with the r12 launcher values, Claude Code 2.1.301 finished the [`r12`](r12-claude-code-local-model.md) task (write `fib.py` and tests, run them, all pass) in 4 turns and 26.6 s; an earlier run with a plain launcher (no `[1m]`, effort or compact settings) took 4 turns and 40 s, in which the first request carried 73,006 prompt tokens (the user's `~/.claude` setup) and read them in 17.1 s (4,274 tok/s); the second carried 97,208 tokens and reused only 32,768 of them from the cache (13.9 s), cause not found; the third reused 97,263 of 97,304 (0.4 s)
- **Anthropic API** - `/v1/messages` returns `thinking` blocks with an empty `signature`, then text; a request with one tool returned a `tool_use` block with `stop_reason: tool_use`
- **Port 8012, not the default 8080** - Strata runs natively here, not in Docker, so it takes the next lab port after vLLM's 8011
- **No Hugging Face token** - `setup.py` downloads over one `urllib` connection with no `Authorization` header and never reads `HF_TOKEN`; a resumed download continues from its `.part` file and is checked against a pinned SHA-256
- **WSL pinning warning is wrong on this host** - setup prints "KV streaming off (the driver pins only about 1 GB of RAM)" for any WSL system; the engine then pinned its 46.84 GiB expert arena without failure; the only effect is that the KV cache stays in VRAM, which costs nothing on a 96 GB card
- **Hugepages** - the engine logs "MAP_HUGETLB unavailable (needed 23983 2 MiB pages, vm.nr_hugepages=0)" and skips transparent huge pages for the arena; loading and serving were not affected
- **Thinking budget** - a reply that hits `max_tokens` while still thinking has no answer; set `reasoning_budget_tokens` in the request or in `strata-iq3_s.json`
- **`--open`** - the generated run script opens a text-mode browser inside the server console; its control characters land in the serve log
- **One request at a time** - the default; `"parallel": N` in the config decodes N together at 10-25% lower speed per request (Strata's own figure, not measured here)
- **Not measured** - answer quality of IQ3_S against the NVFP4 checkpoint (Strata's authors state IQ3_S "matches the full model"), agent benchmark trials, long interactive Claude Code sessions, the PRO 6000 + PRO 5000 layer split that `setup.sh --check` recommends, concurrency above 1
