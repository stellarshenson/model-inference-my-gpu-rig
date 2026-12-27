# Muse Glimmer 1.5 30B - stage 10 harness settings and coding checks

Date: 2026-12-27. Campaign: `<campaign>/`. Plan: `.claude/skills/research-model/references/benchmarking-plan.md` stage 10, actions 1 to 3. Engines: NInfer-all NVFP4 draft-7 coding winner (port 8113) and vLLM 0.36.0rc1.dev801 BF16 reference (port 8110), both on PRO 6000 nvidia-smi index 1. All evidence files are under `coding/` in the campaign folder; logs are `logs/muse-glimmer-coding-*.log`.

**Ready flag: true.** Effort high, the thinking strip and tool-call parsing are verified locally on both engines. Both servers were stopped after their tests; ports 8110 and 8113 are closed and `nvidia-smi -i 1` shows 0 MiB used at 57 C, with only the pre-existing `btop-web` holder.

## 1. Controls

Each control is labelled `verified-local` (read in the installed code, help or template, or measured on the live server here). No control rests on a public claim alone.

| Control | NInfer-all NVFP4 draft-7 | vLLM BF16 reference | State | Evidence |
|---|---|---|---|---|
| Effort high | `--default-reasoning-effort high` (no `--no-thinking`); template default is xhigh, map high 256 | `--default-chat-template-kwargs '{"reasoning_effort":"high","preserve_thinking":false}'` | verified-local | Template lines 3, 6, 208-210 (`reasoning_effort` default `xhigh`, map `{'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}`, system line `Reasoning strength: <N>.`). NInfer `coding/ninfer-requests.jsonl` session 2 and 3 `server_start`: `server.default_reasoning_effort` = `high`; `coding/livecheck-ninfer.json` `apply_template.original_message_render.has_256` = true for all four requests whose bodies carry no `reasoning_effort`; rendered system excerpt below. vLLM log `non-default args` shows `'default_chat_template_kwargs': {'reasoning_effort': 'high', 'preserve_thinking': False}`; `coding/livecheck-vllm-reasoning.json` tokenize+detokenize render `has_256` = true with no `reasoning_effort` field. Token counts do not distinguish effort levels (all four levels render 159 tokens for `What is 2+2?`), so the rendered system line is the proof. |
| History (harness) | DeepSeek Harness 0.1.5-rc.1, pi-ai `openai-completions` | same | verified-local (code read; live field names) | `tmp/agent-bench/dsh/node_modules/@earendil-works/pi-ai/dist/api/openai-completions.js` lines 415-439 parse streamed reasoning from `reasoning_content`, `reasoning`, `reasoning_text` and set `thinkingSignature` to the field name; lines 971-1007 replay non-empty thinking blocks on assistant history messages only when the signature is one of those three fields (`assistantMsg[signature] = ...`); `transform-messages.js` keeps thinking blocks for the same provider, API and model. `harbor_dsh_offline.py` route declares no `reasoningEfforts`, so `model.reasoning` is false and pi-ai sends no `reasoning_effort` and uses role `system`; it also sends no sampling fields (`simple-options.js` `buildBaseOptions`, `openai-completions.js` `buildParams`). The Mistral 5 Nano relay log line confirms the harness request shape on this rig: `{"client_temperature": null, "max_tokens": 65536, "stream": true, "tools": 25, "temperature": 1.0}`. Live response fields: NInfer emits reasoning in `reasoning_content`, vLLM in `reasoning`; content carries no thinking. |
| Strip (earlier thinking removed, active tool loop kept) | `--chat-template .../coding/chat_template.preserve_thinking.jinja --no-preserve-thinking` | `--chat-template .../coding/chat_template.preserve_thinking.jinja --default-chat-template-kwargs '{"reasoning_effort":"high","preserve_thinking":false}'` | verified-local, live on both engines | Same campaign template (`sha256 cf102f6fe9809416ee74122bb592ac3372c2a1c431aba21b1650a68084dea118`) on both engines. With `preserve_thinking` absent the template renders byte-identical to the model template (`coding/livecheck-offline.json` `campaign_default_true_equals_model_template` = true in all four cases); `preserve_thinking=false` strips reasoning from assistant messages before the last user message and keeps it at or after the last user message. Live: earlier thinking request 184 tokens with and without `reasoning_content` on both engines; active tool-loop request keeps the reasoning (NInfer 780 against 750, delta 30; vLLM 779 against 749, delta 30). NInfer `server_start` `server.default_preserve_thinking` = `False`; vLLM log `non-default args` carries `preserve_thinking: False`. Decoded prompts in section 3. |
| Parser | none: built-in Muse Glimmer parser (no parser flags in `ninfer-serve --help`) | `--reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice` | verified-local | vLLM log `non-default args` shows `'enable_auto_tool_choice': True, 'reasoning_parser': 'muse_glimmer', 'tool_call_parser': 'muse_glimmer'`. Responses: NInfer `reasoning_content` plus OpenAI `tool_calls` with `finish_reason` `tool_calls` / `stop`; vLLM `reasoning` plus OpenAI `tool_calls` with `finish_reason` `tool_calls` / `stop`. NInfer request log `tool_call_count` and `tool_call_parse` fields present. All four tool-call tests pass on both engines (section 4). A startup warning on vLLM `Auto-initialization of reasoning token IDs failed` was observed; the parser still separated reasoning in every request. |
| Token limit | 65,536 per agent request: dsh route `maxTokens: 65536`, pi-ai sends `max_completion_tokens: 65536` (clamped to context minus 4096 safety tokens) | same | verified-local (code read and live cap test) | `qbench_agent.py --max-output 65536` passes `maxTokens`/`context_window` to `harbor_dsh_offline.py`; pi-ai `clampMaxTokensToContext` keeps 65,536 for prompts below the context limit and `buildParams` writes `max_completion_tokens` (compat `maxTokensField` default for a non-special base URL). Live pi-ai-shaped request with `max_completion_tokens: 64` on both engines: completion 64, finish `length` (vLLM) and `length`/request-log `output_limit` with `requested_output_tokens 64` (NInfer). |
| Thinking budget | none set: `--default-thinking-budget` omitted (`server.default_thinking_budget` = null), `--thinking-answer-reserve 0` from the tuning winner launch | none set: no `thinking_token_budget` field or server flag | verified-local | `coding/ninfer-requests.jsonl` `server_start` shows `default_thinking_budget: null`, `thinking_answer_reserve: 0`, `default_thinking: null`; request records show `thinking_budget: null`, `effective_thinking_budget: null`. Effort high is a prompt instruction (`Reasoning strength: 256.`), not a token cap; the only cap is the 65,536 output limit. `--thinking-answer-reserve 0` is kept from the tuning launch; no reserve behaviour was active in any request. |
| Sampling | temperature 1.0, top_p 0.95, top_k 64 from the loaded model; no sampling flags | same from `generation_config.json` through `--generation-config auto`; no sampling flags | verified-local | Relay `--temperature 1.0` writes temperature into every request (`openai_relay.py` lines 40-42); pi-ai sends no sampling fields. NInfer `server_start` `sampling_defaults.thinking`: temperature 1.0, top_p 0.949999988079071, top_k 64; `/props` `default_generation_settings.params` shows the same. vLLM log line: `Default vLLM sampling parameters have been overridden by the model's generation_config.json: {'temperature': 1.0, 'top_k': 64, 'top_p': 0.95}`. |

## 2. Chat template and strip control

Both engines use the same campaign-local file:

- File: `<campaign>/coding/chat_template.preserve_thinking.jinja`
- SHA-256: `cf102f6fe9809416ee74122bb592ac3372c2a1c431aba21b1650a68084dea118`
- Source: `models/meta-models--Muse-Glimmer-1.5-30B/chat_template.jinja`, SHA-256 `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`, which is also the exact template embedded in the NInfer `.ninfer` artifact (`coding/ninfer-embedded-template.jinja`, same SHA-256).

The copy changes four places and nothing else:

- Line 4: `{%- set preserve_thinking = preserve_thinking | default(true) -%}`.
- After the leading-instructions block (line 196): scan `ns.rest` and record the last `user` message index in `lnu.idx`, default -1 (no user message keeps all reasoning, matching the Qwen 4 boundary rule).
- Assistant branch: `raw_reasoning = message.get('reasoning_content') or message.get('reasoning')`; `keep_reasoning = preserve_thinking or loop.index0 > lnu.idx`; `reasoning = raw_reasoning if keep_reasoning else none`.
- The empty-assistant guard stays `elif body or not raw_reasoning`, so a stripped reasoning-only message still renders nothing, as in the stock template.

When `preserve_thinking` is false and an assistant message sits before the last user message, the whole `assistant to=self` block is omitted (the template does not emit an empty thinking block). Assistant messages after the last user message keep their `assistant to=self` block.

NInfer native flag finding: without `--chat-template`, the embedded template has no `preserve_thinking` variable, so `--preserve-thinking` and request `preserve_thinking` had no effect. On the first NInfer start (`server_start` session 1, `default_preserve_thinking: null`), the earlier-thinking fixture gave 211 tokens with reasoning against 184 without (`coding/ninfer-requests.jsonl`, session 1 requests 3 and 4), and explicit request `"preserve_thinking": false` still gave 211 (request 7). Native NInfer therefore does not implement the plan strip for Muse Glimmer; the campaign template with `--no-preserve-thinking` is required and does implement it. On the final launch `server.default_preserve_thinking` is `False`, and the strip removes earlier thinking (section 3).

vLLM `/tokenize` note: the `/tokenize` route's typed message model drops `reasoning_content` from an assistant message that has `tool_calls`, while the chat completions route keeps it (active-with-reasoning request `prompt_tokens` 779 against 749 without it). The `/tokenize` route keeps `reasoning`. Because vLLM streams reasoning in `reasoning` and pi-ai replays that same field, the vLLM decoded-prompt evidence was taken with `reasoning` (`coding/livecheck-vllm-reasoning.json`); the `reasoning_content` run is kept in `coding/livecheck-vllm.json` and shows the same request-level counts.

## 3. Live check

Requests: `max_tokens 64`, temperature 0, no `reasoning_effort`, no `top_p` or `top_k`. Fixtures: earlier thinking = system, user, assistant with reasoning plus answer `Paris.`, new user question; active tool loop = system, user asking for weather, assistant with reasoning plus `get_weather` tool call, tool result `12 C, light rain`, then generation. Request JSONs: `coding/livecheck-<engine>-<case>-request.json`; results: `coding/livecheck-ninfer.json`, `coding/livecheck-vllm-reasoning.json`, `coding/livecheck-vllm.json`.

### NInfer-all (port 8113)

| Case | prompt_tokens | /apply-template rendered tokens | `Reasoning strength: 256.` | earlier marker present | active marker present |
|---|---:|---:|---|---|---|
| earlier without thinking | 184 | 184 | yes | no | no |
| earlier with thinking | 184 | 184 | yes | no | no |
| active without thinking | 750 | 750 | yes | no | no |
| active with thinking | 780 | 780 | yes | no | yes |

- Earlier delta 0 tokens (184 against 184); active delta 30 tokens (780 against 750). Rendered prompt path: `POST /apply-template` on the server message list, then `POST /tokenize`; the rendered token count equals the request `prompt_tokens` in all four cases.
- Decoded system excerpt: `<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-27.\n\nYou are a helpful coding assistant.\n\nReasoning strength: 256.\n\nUse the appropriate recipient for each message:...`
- Decoded earlier-with-thinking prompt (`coding/livecheck-ninfer-earlier_with_thinking-request.json`): `<|start|>assistant to=user<|message|>Paris.<|eot|><|start|>user<|message|>What is 2+2?<|eot|><|start|>assistant`; the earlier marker text is absent.
- Decoded active-with-thinking prompt: `...get_weather tool.<|eot|><|start|>assistant to=self<|message|>ACTIVE-THINK-MARKER: the user asks for the weather in Warsaw, so call get_weather with city Warsaw.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>...`; the active reasoning is present.

### vLLM BF16 (port 8110)

Decoded render path: `POST /tokenize` with the same messages and tools, then `POST /detokenize`. The request and render use the `reasoning` field (`coding/livecheck-vllm-reasoning.json`).

| Case | prompt_tokens | /tokenize+detokenize rendered tokens | `Reasoning strength: 256.` | earlier marker present | active marker present |
|---|---:|---:|---|---|---|
| earlier without thinking | 184 | 184 | yes | no | no |
| earlier with thinking | 184 | 184 | yes | no | no |
| active without thinking | 749 | 749 | yes | no | no |
| active with thinking | 779 | 779 | yes | no | yes |

- Earlier delta 0 tokens (184 against 184); active delta 30 tokens (779 against 749). Rendered token counts equal the request `prompt_tokens` in all four cases.
- Control that the field was not silently dropped: the same earlier-thinking request with request `chat_template_kwargs: {"preserve_thinking": true}` gave 211 prompt tokens (against 184 with the server default false), and the `reasoning_content` request pair gave 184 against 184 for earlier and 779 against 749 for the active loop (`coding/livecheck-vllm.json`).
- Decoded system excerpt: `<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-27.\n\nYou are a helpful coding assistant.\n\nReasoning strength: 256.\n\nUse the appropriate recipient for each message:...`
- Decoded earlier-with-thinking prompt contains `assistant to=user<|message|>Paris.` and no earlier marker; decoded active-with-thinking prompt contains `<|start|>assistant to=self<|message|>ACTIVE-THINK-MARKER: the user asks for the weather in Warsaw, so call get_weather with city Warsaw.<|eom|><|start|>assistant to=get_weather`.

### Probes

Both engines, with no `reasoning_effort` field (`--effort ''` of `tune-single-http.py`), answered `What is 2+2?` with `4` and `What is 1234*2?` with `2468`, `finish_reason` `stop`; prompt_tokens 159 and 160 on both engines, equal to the high-effort offline render. Logs: `logs/muse-glimmer-coding-ninfer-checks.log`, `logs/muse-glimmer-coding-vllm-checks.log`.

## 4. Tool calls

Tests ran with the servers' default sampling (1.0, 0.95, 64), default effort high, `max_tokens 65536`, no `reasoning_effort` and no sampling fields in the requests. Requests and responses are under `coding/toolcalls/ninfer/` and `coding/toolcalls/vllm/`; summaries are `toolcalls-ninfer.json` and `toolcalls-vllm.json` (plus raw SSE in `stream-response.sse`).

| Engine | Test | finish_reason | Parser result (names, arguments, ids) | Content / stream detail |
|---|---|---|---|---|
| NInfer | one tool | `tool_calls` | `get_weather`, `{"city":"Warsaw"}`, id `call_f9a6b713f4de08f5` | content empty; prompt_tokens 673; reasoning_content 442 chars |
| NInfer | two tools in one reply | `tool_calls` | two calls: `get_weather`, `{"city":"Warsaw"}`, id `call_8cee77fd857e170c`; `get_time`, `{"city":"Tokyo"}`, id `call_0e37130542139fa2` | content `I'll check the weather in Warsaw and the current time in Tokyo for you.`; prompt_tokens 734 |
| NInfer | round with tool result | `stop` | no new call | content `The weather in Warsaw is 12 C, light rain.`; uses tool result; prompt_tokens 743 |
| NInfer | streamed call | `tool_calls` | one tool_call delta chunk: index 0, id `call_e9176cf0794cd6be`, `get_weather`, `{"city":"Warsaw"}` | 7 `reasoning_content` delta chunks, 3 `content` delta chunks, usage chunk present; prompt_tokens 673 |
| vLLM | one tool | `tool_calls` | `get_weather`, `{"city": "Warsaw"}`, id `chatcmpl-tool-93cd5e30c80b516e` | content `I'll check the current weather in Warsaw.`; prompt_tokens 672; reasoning 604 chars |
| vLLM | two tools in one reply | `tool_calls` | two calls: `get_weather`, `{"city": "Warsaw"}`, id `chatcmpl-tool-8bc8f83184dbbe8f`; `get_time`, `{"city": "Tokyo"}`, id `chatcmpl-tool-a2d75c345da8a8a9` | content `I'll check the weather in Warsaw and the current time in Tokyo in parallel.`; prompt_tokens 733 |
| vLLM | round with tool result | `stop` | no new call | content `The weather in Warsaw is **12°C with light rain**.`; uses tool result; prompt_tokens 742 |
| vLLM | streamed call | `tool_calls` | one tool_call delta chunk: index 0, id `chatcmpl-tool-9cceb16dfd65d5de`, `get_weather`, `{"city": "Warsaw"}` | 9 `reasoning` delta chunks, 8 `content` delta chunks, usage chunk present; prompt_tokens 672 |

Template line 154 says the model emits one tool call per message and several across separate assistant messages of the same turn. In test (b) both parsers returned both calls in one `message.tool_calls` array with distinct ids (and a commentary content string), so the template's one-call-per-message rule does not limit the parser or the model to one returned call. No call arrived as text in any test. In the streamed test each engine delivered the call as one `tool_calls` delta with the id, name and full arguments string, followed by `finish_reason` `tool_calls` and a usage chunk.

## 5. Launch setups

Gates before every start: port closed, `nvidia-smi -i 1 --query-gpu=memory.used` below 1024 MiB, `src/scripts/gpu_holders.sh` shows only `btop-web` (or no `/dev/dxg holders`), then cool the PRO 6000 to <= 56 C for NInfer-all and <= 50 C for vLLM. Helper scripts that implement the gates, cooling, start and stop: `coding/start-ninfer.sh`, `coding/start-vllm.sh`, `coding/stop-coding-server.sh`.

### NInfer-all coding winner (port 8113, card index 1)

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
/home/lab/workspace/learning/projects/gpu-benchmark/vendor/ninfer-all-2026-12-26.16/unpacked/ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a-f52abfe5bf7b/ninfer-serve \
  /home/lab/workspace/learning/projects/gpu-benchmark/models/WaveCut--Muse-Glimmer-1.5-30B-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --model-id muse-glimmer-1.5-30b --host 127.0.0.1 --port 8113 \
  --max-context 1048576 --max-concurrency 1 --kv-dtype fp16 --spec dflash2 --draft-tokens 7 \
  --max-pending-requests 64 --pending-timeout-ms 3600000 --thinking-answer-reserve 0 \
  --default-reasoning-effort high \
  --chat-template <campaign>/coding/chat_template.preserve_thinking.jinja \
  --no-preserve-thinking \
  --request-log-jsonl <campaign>/coding/ninfer-requests.jsonl
```

- `--request-log-jsonl` is the diagnostic request log (appends per session; it carries prompt/completion tokens, tools, preserve/effort fields and parser results). Drop it or change the path if a separate log per start is wanted.
- `--default-reasoning-effort high` and `--no-preserve-thinking` are the effort and strip controls; there are no parser flags because the Muse Glimmer parser is built in.
- Observed start: READY after 5126 ms; `capacity | KV 1,048,576 tokens, fp16, explicit`; `engine | Muse Glimmer: 1 sequence(s), prompt chunks of 2048 tokens, F16 KV 13481 MiB`; `engine | Muse Glimmer: DFlash2 drafter, up to 7 drafts a round`; nvidia-smi at ready 35,736 MiB.

### vLLM BF16 reference (port 8110, card index 1)

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export CUDA_HOME=/usr/local/cuda CC=gcc CXX=g++
export CPATH=$HOME/.cache/pyinc:/usr/local/cuda/include
export LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/cuda/lib64/stubs
export PATH=/home/lab/workspace/learning/projects/gpu-benchmark/.venv-mistral/bin:/usr/local/cuda/bin:$PATH
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_KV_CACHE_LAYOUT=BLNHC
/home/lab/workspace/learning/projects/gpu-benchmark/.venv-mistral/bin/vllm serve \
  /home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B \
  --served-model-name muse-glimmer-1.5-30b --max-model-len 1048576 \
  --generation-config auto --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --speculative-config '{"method":"dflash","model":"/home/lab/workspace/learning/projects/gpu-benchmark/models/meta-models--Muse-Glimmer-1.5-30B-assistant","num_speculative_tokens":15}' \
  --max-num-seqs 32 --enable-prefix-caching --kv-cache-dtype nvfp4_swa_fp8 \
  --chat-template <campaign>/coding/chat_template.preserve_thinking.jinja \
  --default-chat-template-kwargs '{"reasoning_effort":"high","preserve_thinking":false}' \
  --host 127.0.0.1 --port 8110
```

- The `env` block is the toolchain env block of `quants-vllm-nvfp4.sh` plus `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` and `VLLM_KV_CACHE_LAYOUT=BLNHC`.
- `--chat-template` and `--default-chat-template-kwargs` are the strip and effort controls; the three parser flags are the parser control.
- Observed start: READY after 106,820 ms; `Model loading took 61.36 GiB memory and 17.939006 seconds`; `Using BLNHC KV cache layout.`; `GPU KV cache size: 5,890,660 tokens, Maximum concurrency for 1,048,576 tokens per request: 5.62x`; `Graph capturing finished in 13 secs, took 0.97 GiB`; `Default vLLM sampling parameters have been overridden by the model's generation_config.json: {'temperature': 1.0, 'top_k': 64, 'top_p': 0.95}`; nvidia-smi at ready 90,700 MiB.

## 6. dsh run command pattern

DeepSeek Harness 0.1.5-rc.1 runs inside the task container through `src/scripts/harbor_dsh_offline.py` and the `tmp/agent-bench/dsh/dsh-0.1.5-rc.1-offline.tgz` tarball. `harbor_dsh_offline.py` writes a `vllm-local` route: api `openai-completions`, baseURL the agent URL passed by `qbench_agent.py` (forwarder address, port 8093, path `/v1`), model `muse-glimmer-1.5-30b`, `contextWindow` 262,144 and `maxTokens` 65,536, with no `reasoningEfforts` (so no `reasoning_effort` is sent; the server default high applies). The relay writes temperature 1.0 into every body; the servers supply top_p 0.95 and top_k 64. Target from the brief: task `jupyterlab-hello-anim`, 8 runs, bar 7 of 8, context 262,144, effort high.

Pattern (one build; run from the project root after the server is started with the command of section 5 and the image `hb__gpu-benchmark-jupyterlab-hello-anim:latest` exists):

```bash
#!/usr/bin/env bash
# Usage, from the project root: agent-run.sh ninfer-nvfp4|vllm-bf16
set -eu
P=/home/lab/workspace/learning/projects/gpu-benchmark
C=$P/<campaign>
BUILD=${1:?usage: agent-run.sh ninfer-nvfp4|vllm-bf16}
case "$BUILD" in
  ninfer-nvfp4) URL=http://127.0.0.1:8113 ;;
  vllm-bf16)    URL=http://127.0.0.1:8110 ;;
  *) echo "unknown build $BUILD" >&2; exit 2 ;;
esac
TOKEN=$P/tmp/agent-bench/relay.token
HOST=$(ip -4 -o addr show eth1 | awk '{split($4,a,"/"); print a[1]}')
[ -s $TOKEN ] || (umask 077; openssl rand -hex 32 > $TOKEN)
export RELAY_TOKEN; RELAY_TOKEN=$(cat $TOKEN)
mkdir -p "$C/agent-jobs" "$C/results"
trap 'kill $(jobs -p); docker rm -f hb-muse-forwarder; docker network rm hb-muse-offline' EXIT
docker network create --internal hb-muse-offline
docker run -d --name hb-muse-forwarder --entrypoint node hb__gpu-benchmark-jupyterlab-hello-anim -e \
  "const n=require('net');n.createServer(c=>{const u=n.connect(8093,'$HOST');c.on('error',()=>u.destroy());u.on('error',()=>c.destroy());c.pipe(u).pipe(c)}).listen(8093)"
docker network connect hb-muse-offline hb-muse-forwarder
FWD=$(docker inspect hb-muse-forwarder --format '{{(index .NetworkSettings.Networks "hb-muse-offline").IPAddress}}')
python3 -u src/scripts/openai_relay.py --listen "$HOST:8093" --upstream "$URL" --token-env RELAY_TOKEN --temperature 1.0 \
  --log logs/muse-glimmer-coding-relay-$BUILD.jsonl >> logs/muse-glimmer-coding-relay-$BUILD.log 2>&1 &
sleep 1
UV_OFFLINE=1 HARBOR_DOCKER_NETWORK=hb-muse-offline .venv/bin/python src/scripts/qbench_agent.py --agent dsh \
  --url "$URL" --agent-url "http://$FWD:8093" --model muse-glimmer-1.5-30b \
  --task "$P/src/scripts/codegen_task/harbor/jupyterlab-hello-anim" \
  --agent-timeout 3600 --max-output 65536 --context 262144 --temperature 1.0 --repeats 8 \
  --jobs-dir "$C/agent-jobs" --out "$C/results/agent-$BUILD.json" \
  --label "muse-glimmer-$BUILD-hello-anim"
```

- One trial runs at a time; `qbench_agent.py` writes each trial to `agent-jobs/<label>-run<i>-<timestamp>/` and updates the result JSON after each trial.
- The internal network `hb-muse-offline` has no internet; the forwarder container `hb-muse-forwarder` relays port 8093 to the relay listening on the workstation address `HOST` (eth1, currently 10.230.6.3). The trap removes the relay, forwarder and network. Names are unique to this campaign; do not remove other campaigns' `hb-*` containers or networks.
- `--task` points at the existing E30 task directory; its Dockerfile tags the existing image `hb__gpu-benchmark-jupyterlab-hello-anim:latest`, and `DockerApiEnvironment` reuses the classic builder cache on each trial.
- `UV_OFFLINE=1` keeps the screenshot step offline; screenshots are not part of the reward.
- vLLM `/metrics` exposes the `vllm:*` counters that `qbench_agent.py` reads. NInfer `/metrics` exposes `llamacpp:*` counters, so `qbench_agent.py` records 0 server requests and 0 server tokens for NInfer; read NInfer token counts from `coding/ninfer-requests.jsonl` (when `--request-log-jsonl` is kept) or from response usage.
- The harness history policy: pi-ai replays earlier thinking on assistant history messages in the field the engine streamed (`reasoning_content` for NInfer, `reasoning` for vLLM); the campaign template then strips earlier turns and keeps the active tool loop.

## 7. Gaps and limits

- Stage 10 action 4 (the 8-run agent task on both builds) was not run here; actions 1 to 3 only. The pass rate, the bar 7 of 8, transcripts and the live dsh replay under the agent loop remain for the run agents. The harness replay path was verified by reading the installed pi-ai code and by live engine requests with the fields the harness emits.
- NInfer native `--preserve-thinking` alone does not strip Muse Glimmer reasoning: the artifact template ignores the variable (earlier thinking 211 against 184 with the default start and with request `preserve_thinking: false`). The campaign template plus `--no-preserve-thinking` is mandatory for the plan strip on NInfer.
- vLLM `/tokenize` drops `reasoning_content` on an assistant message with `tool_calls` while `/v1/chat/completions` keeps it; decoded vLLM evidence therefore used `reasoning`, the field vLLM streams and pi-ai replays. The `reasoning_content` request counts are recorded in `coding/livecheck-vllm.json` and agree at the chat route (earlier 184 against 184; active 779 against 749).
- NInfer's engine tokenizer counts one more token than the HF tokenizers for the tool-schema prompt (server 674, 750, 780 against offline 673, 749, 779; rendered prompt strings are byte-identical). Use server `prompt_tokens`, `/tokenize` or `/apply-template` counts for NInfer; the token deltas (0 earlier, 30 active) are unaffected.
- NInfer `/metrics` uses `llamacpp:*` counter names, so `qbench_agent.py` reports zero server requests and tokens for NInfer. Use `coding/ninfer-requests.jsonl` or response usage for its token counts; vLLM counters work.
- No thinking budget flag is set on either engine: `--thinking-answer-reserve 0` (NInfer tuning launch, no reserve), no `--default-thinking-budget`, no `thinking_token_budget`. Effort high is the prompt instruction `Reasoning strength: 256.`; the only output cap is 65,536 tokens per request. A run whose reasoning consumed the whole 65,536-token limit would return empty content; not observed in the probes or tool-call tests (largest completion 578 tokens).
- The live-check requests used temperature 0 and `max_tokens 64` to keep prompt counting deterministic; the tool-call requests used `max_tokens 65536` with server-default sampling (1.0, 0.95, 64) and no `reasoning_effort`. The relay temperature 1.0 and the server top_p/top_k defaults are recorded in section 1.
- vLLM startup prints `Auto-initialization of reasoning token IDs failed. Please check whether your reasoning parser has implemented the reasoning_start_str and reasoning_end_str.`; the reasoning parser separated reasoning in every probe and tool-call test, and the warning is recorded in `logs/muse-glimmer-coding-vllm.log`.

DONE
