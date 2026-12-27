# Muse Glimmer 1.5 30B - stage 10 harness and coding

Date: 2026-12-27. Campaign: `<campaign>/`. Plan: `.claude/skills/research-model/references/benchmarking-plan.md` stage 10, actions 1 to 5. Task: E30 `jupyterlab-hello-anim`. Engines: NInfer-all NVFP4 draft-7 (`ninfer-nvfp4`, the stage 7 coding winner, port 8113) and vLLM 0.36.0rc1.dev801 BF16 reference (`vllm-bf16`, 59.6 GB + 5.5 GB drafter, port 8110), both on PRO 6000 nvidia-smi index 1.

**Result: 8 of 8 runs passed on NInfer-all NVFP4 draft-7 (pass rate 1.00 - bar 7 of 8 met), and 8 of 8 runs passed on the vLLM BF16 reference (pass rate 1.00 - bar met). The difference in pass rate against the BF16 reference is 0.00 (0 of 8 runs).**

- **Harness** - DeepSeek Harness 0.1.5-rc.1, headless profile with the goal-round patch, through `src/scripts/harbor_dsh_offline.py` and the offline tarball `tmp/agent-bench/dsh/dsh-0.1.5-rc.1-offline.tgz`. Result JSON `agent` field: "DeepSeek Harness 0.1.5-rc.1 headless profile with max_tokens on every request (harbor_dsh_offline.py, offline install)"
- **History policy** - pi-ai `openai-completions` route: earlier thinking is sent back on assistant history messages in the field the engine streamed, `reasoning_content` on NInfer and `reasoning` on vLLM; the route declares no `reasoningEfforts`, so no `reasoning_effort` field is sent and the server default effort high applies. Earlier thinking before the last user message is stripped by the campaign chat template `coding/chat_template.preserve_thinking.jinja` with `preserve_thinking=false` (`--no-preserve-thinking` on NInfer; `--default-chat-template-kwargs '{"reasoning_effort":"high","preserve_thinking":false}'` on vLLM), while the active tool loop keeps its thinking (coding-settings.md sections 1, 2 and 6)
- **Context** - 262,144 tokens (`contextWindow` 262144 and `maxTokens` 65536 in the `harbor_dsh_offline.py` route; `--context 262144`); server maximum context 1,048,576 tokens on both engines
- **Runs and bar** - 8 runs per engine; bar 7 of 8 runs with reward 1 (brief, Coding work); effort high; temperature 1.0; max output 65,536 tokens per request; agent timeout 3600 s
- **Host** - PRO 6000 nvidia-smi index 1, UUID `GPU-a44e514a-aa5b-2844-35f1-4be28e1921e5`, one server at a time; gates and stops recorded in `coding-runs-ninfer-nvfp4.md` and `coding-runs-vllm-bf16.md`

## Settings

All seven controls are `verified-local` (read in the installed code, help or template, or measured on the live server here); no control rests on a public claim alone, and no control is `documented-upstream` or `proposed`.

| Control | Setting on NInfer-all NVFP4 draft-7 | Setting on vLLM BF16 | State | Evidence pointer |
|---|---|---|---|---|
| Effort high | `--default-reasoning-effort high` (no `--no-thinking`; template default xhigh, map high 256) | `--default-chat-template-kwargs '{"reasoning_effort":"high","preserve_thinking":false}'` | verified-local | Template lines 3, 6, 208-210 (`reasoning_effort` default `xhigh`, map `{'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}`, system line `Reasoning strength: <N>.`); `coding/ninfer-requests.jsonl` session 2 and 3 `server_start` `server.default_reasoning_effort` = `high`; `coding/livecheck-ninfer.json` `apply_template.original_message_render.has_256` true for all four cases; `coding/livecheck-vllm-reasoning.json` `has_256` true for all four cases with no `reasoning_effort` field; rendered system excerpt `Reasoning strength: 256.`; vLLM log `non-default args` shows `'default_chat_template_kwargs': {'reasoning_effort': 'high', 'preserve_thinking': False}`. Token counts do not distinguish effort levels (all four levels render 159 tokens for `What is 2+2?`), so the rendered system line is the proof |
| History (harness) | DeepSeek Harness 0.1.5-rc.1, pi-ai `openai-completions` | same | verified-local (code read; live field names) | `tmp/agent-bench/dsh/node_modules/@earendil-works/pi-ai/dist/api/openai-completions.js` lines 415-439 parse streamed reasoning from `reasoning_content`, `reasoning`, `reasoning_text` and set `thinkingSignature` to the field name; lines 971-1007 replay non-empty thinking blocks on assistant history messages only when the signature is one of those three fields; `transform-messages.js` keeps thinking blocks for the same provider, API and model. `harbor_dsh_offline.py` route declares no `reasoningEfforts`, so `model.reasoning` is false and pi-ai sends no `reasoning_effort` and uses role `system`; it sends no sampling fields. Mistral 5 Nano relay log line confirms the harness request shape on this rig: `{"client_temperature": null, "max_tokens": 65536, "stream": true, "tools": 25, "temperature": 1.0}`. Live response fields: NInfer emits reasoning in `reasoning_content`, vLLM in `reasoning`; content carries no thinking |
| Strip (earlier thinking removed, active tool loop kept) | `--chat-template coding/chat_template.preserve_thinking.jinja --no-preserve-thinking` | `--chat-template coding/chat_template.preserve_thinking.jinja --default-chat-template-kwargs '{"reasoning_effort":"high","preserve_thinking":false}'` | verified-local, live on both engines | Campaign template SHA-256 `cf102f6fe9809416ee74122bb592ac3372c2a1c431aba21b1650a68084dea118` on both engines; model template SHA-256 `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`. With `preserve_thinking` absent the template renders byte-identical to the model template (`coding/livecheck-offline.json` `campaign_default_true_equals_model_template` = true in all four cases); `preserve_thinking=false` strips reasoning from assistant messages before the last user message and keeps it at or after the last user message. Live: earlier-thinking request 184 tokens with and without `reasoning_content` on both engines; active tool-loop request keeps the reasoning (NInfer 780 against 750, delta 30; vLLM 779 against 749, delta 30). NInfer `server_start` `server.default_preserve_thinking` = `False`; vLLM log `non-default args` carries `preserve_thinking: False`. NInfer native `--preserve-thinking` alone does not strip (earlier 211 tokens on the first start, and with request `"preserve_thinking": false`); the campaign template plus `--no-preserve-thinking` is required on NInfer |
| Parser | none: built-in Muse Glimmer parser (no parser flags in `ninfer-serve --help`) | `--reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice` | verified-local | `coding/ninfer-help.txt`; vLLM log `non-default args` shows `'enable_auto_tool_choice': True, 'reasoning_parser': 'muse_glimmer', 'tool_call_parser': 'muse_glimmer'`. Responses: NInfer `reasoning_content` plus OpenAI `tool_calls` with `finish_reason` `tool_calls` / `stop`; vLLM `reasoning` plus OpenAI `tool_calls` with `finish_reason` `tool_calls` / `stop`. NInfer request log `tool_call_count` and `tool_call_parse` fields present. All four tool-call tests pass on both engines (`coding/toolcalls/ninfer/toolcalls-ninfer.json`, `coding/toolcalls/vllm/toolcalls-vllm.json`). vLLM startup warning `Auto-initialization of reasoning token IDs failed` observed; the parser separated reasoning in every request |
| Token limit | 65,536 per agent request: dsh route `maxTokens: 65536`, pi-ai sends `max_completion_tokens: 65536` (clamped to context minus 4096 safety tokens) | same | verified-local (code read and live cap test) | `qbench_agent.py --max-output 65536` passes `maxTokens`/`context_window` to `harbor_dsh_offline.py`; pi-ai `clampMaxTokensToContext` keeps 65,536 for prompts below the context limit and `buildParams` writes `max_completion_tokens`. Live pi-ai-shaped request with `max_completion_tokens: 64` on both engines: completion 64, finish `length` (vLLM) and `length` / request-log `output_limit` with `requested_output_tokens 64` (NInfer) |
| Thinking budget | none set: `--default-thinking-budget` omitted (`server.default_thinking_budget` = null), `--thinking-answer-reserve 0` from the tuning winner launch | none set: no `thinking_token_budget` field or server flag | verified-local | `coding/ninfer-requests.jsonl` `server_start` shows `default_thinking_budget: null`, `thinking_answer_reserve: 0`, `default_thinking: null`; request records show `thinking_budget: null`, `effective_thinking_budget: null`. Effort high is a prompt instruction (`Reasoning strength: 256.`), not a token cap; the only cap is the 65,536 output limit. `--thinking-answer-reserve 0` is kept from the tuning launch; no reserve behaviour was active in any request |
| Sampling | temperature 1.0, top_p 0.95, top_k 64 from the loaded model; no sampling flags | same from `generation_config.json` through `--generation-config auto`; no sampling flags | verified-local | Relay `--temperature 1.0` writes temperature into every request (`openai_relay.py` lines 40-42); pi-ai sends no sampling fields. NInfer `server_start` `sampling_defaults.thinking`: temperature 1.0, top_p 0.949999988079071, top_k 64; `/props` `default_generation_settings.params` shows the same. vLLM log line: `Default vLLM sampling parameters have been overridden by the model's generation_config.json: {'temperature': 1.0, 'top_k': 64, 'top_p': 0.95}`. Relay logs: `client_temperature` null in all 450 NInfer and all 413 vLLM requests; temperature written 1.0 in all |

## Live check

Requests: `max_tokens 64`, temperature 0, no `reasoning_effort`, no `top_p` or `top_k`. Fixtures: earlier thinking = system, user, assistant with reasoning plus answer `Paris.`, new user question; active tool loop = system, user asking for weather, assistant with reasoning plus `get_weather` tool call, tool result `12 C, light rain`, then generation. Results: `coding/livecheck-ninfer.json`, `coding/livecheck-vllm-reasoning.json` (and `coding/livecheck-vllm.json`); request bodies `coding/livecheck-<engine>-<case>-request.json`.

### NInfer-all (port 8113)

Rendered prompt path: `POST /apply-template` on the server message list, then `POST /tokenize`; the rendered token count equals the request `prompt_tokens` in all four cases.

| Case | prompt_tokens | /apply-template rendered tokens | `Reasoning strength: 256.` | earlier marker present | active marker present |
|---|---:|---:|---|---|---|
| earlier without thinking | 184 | 184 | yes | no | no |
| earlier with thinking | 184 | 184 | yes | no | no |
| active without thinking | 750 | 750 | yes | no | no |
| active with thinking | 780 | 780 | yes | no | yes |

- Earlier delta 0 tokens (184 against 184); active delta 30 tokens (780 against 750)
- Decoded system excerpt: `<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-27.\n\nYou are a helpful coding assistant.\n\nReasoning strength: 256.\n\nUse the appropriate recipient for each message:...`
- Decoded earlier-with-thinking prompt: `<|start|>assistant to=user<|message|>Paris.<|eot|><|start|>user<|message|>What is 2+2?<|eot|><|start|>assistant`; the earlier marker text is absent
- Decoded active-with-thinking prompt: `...get_weather tool.<|eot|><|start|>assistant to=self<|message|>ACTIVE-THINK-MARKER: the user asks for the weather in Warsaw, so call get_weather with city Warsaw.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>...`; the active reasoning is present

### vLLM BF16 (port 8110)

Decoded render path: `POST /tokenize` with the same messages and tools, then `POST /detokenize`; request and render use the `reasoning` field (`coding/livecheck-vllm-reasoning.json`). Rendered token counts equal the request `prompt_tokens` in all four cases.

| Case | prompt_tokens | /tokenize+detokenize rendered tokens | `Reasoning strength: 256.` | earlier marker present | active marker present |
|---|---:|---:|---|---|---|
| earlier without thinking | 184 | 184 | yes | no | no |
| earlier with thinking | 184 | 184 | yes | no | no |
| active without thinking | 749 | 749 | yes | no | no |
| active with thinking | 779 | 779 | yes | no | yes |

- Earlier delta 0 tokens (184 against 184); active delta 30 tokens (779 against 749)
- Control that the field was not silently dropped: the same earlier-thinking request with request `chat_template_kwargs: {"preserve_thinking": true}` gave 211 prompt tokens (against 184 with the server default false); the `reasoning_content` request pair gave 184 against 184 for earlier and 779 against 749 for the active loop (`coding/livecheck-vllm.json`)
- Decoded system excerpt: `<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-12-27.\n\nYou are a helpful coding assistant.\n\nReasoning strength: 256.\n\nUse the appropriate recipient for each message:...`
- Decoded earlier-with-thinking prompt contains `assistant to=user<|message|>Paris.` and no earlier marker
- Decoded active-with-thinking prompt contains `<|start|>assistant to=self<|message|>ACTIVE-THINK-MARKER: the user asks for the weather in Warsaw, so call get_weather with city Warsaw.<|eom|><|start|>assistant to=get_weather`; the active reasoning is present

## Tool calls

Tests ran with the servers' default sampling (1.0, 0.95, 64), default effort high, `max_tokens 65536`, no `reasoning_effort` and no sampling fields in the requests. Requests, responses and raw SSE are under `coding/toolcalls/ninfer/` and `coding/toolcalls/vllm/`; summaries are `toolcalls-ninfer.json` and `toolcalls-vllm.json`.

| Engine | Test | finish_reason | Parser result (names, arguments, ids) | Observed content / stream detail |
|---|---|---|---|---|
| NInfer-all | one tool | `tool_calls` | `get_weather`, `{"city":"Warsaw"}`, id `call_f9a6b713f4de08f5` | content empty; prompt_tokens 673; `reasoning_content` 442 chars |
| NInfer-all | two tools in one reply | `tool_calls` | two calls: `get_weather`, `{"city":"Warsaw"}`, id `call_8cee77fd857e170c`; `get_time`, `{"city":"Tokyo"}`, id `call_0e37130542139fa2` | content `I'll check the weather in Warsaw and the current time in Tokyo for you.`; prompt_tokens 734 |
| NInfer-all | round with tool result | `stop` | no new call | content `The weather in Warsaw is 12 C, light rain.`; uses tool result; prompt_tokens 743 |
| NInfer-all | streamed call | `tool_calls` | one tool_call delta chunk: index 0, id `call_e9176cf0794cd6be`, `get_weather`, `{"city":"Warsaw"}` | 7 `reasoning_content` delta chunks, 3 `content` delta chunks, usage chunk present; prompt_tokens 673 |
| vLLM BF16 | one tool | `tool_calls` | `get_weather`, `{"city": "Warsaw"}`, id `chatcmpl-tool-93cd5e30c80b516e` | content `I'll check the current weather in Warsaw.`; prompt_tokens 672; `reasoning` 604 chars |
| vLLM BF16 | two tools in one reply | `tool_calls` | two calls: `get_weather`, `{"city": "Warsaw"}`, id `chatcmpl-tool-8bc8f83184dbbe8f`; `get_time`, `{"city": "Tokyo"}`, id `chatcmpl-tool-a2d75c345da8a8a9` | content `I'll check the weather in Warsaw and the current time in Tokyo in parallel.`; prompt_tokens 733 |
| vLLM BF16 | round with tool result | `stop` | no new call | content `The weather in Warsaw is **12°C with light rain**.`; uses tool result; prompt_tokens 742 |
| vLLM BF16 | streamed call | `tool_calls` | one tool_call delta chunk: index 0, id `chatcmpl-tool-9cceb16dfd65d5de`, `get_weather`, `{"city": "Warsaw"}` | 9 `reasoning` delta chunks, 8 `content` delta chunks, usage chunk present; prompt_tokens 672 |

Template line 154 says the model emits one tool call per message and several across separate assistant messages of the same turn. In the two-tool test both parsers returned both calls in one `message.tool_calls` array with distinct ids (and a commentary content string), so the template's one-call-per-message rule does not limit the parser or the model to one returned call. No call arrived as text in any test. In the streamed test each engine delivered the call as one `tool_calls` delta with the id, name and full arguments string, followed by `finish_reason` `tool_calls` and a usage chunk.

## Runs - NInfer-all NVFP4 draft-7

One row per trial from `results/agent-ninfer-nvfp4.json`. The `requests`, `prompt tokens`, `cached prompt tokens`, `generated tokens` and `decode tok/s` values are the JSON fields `server_requests`, `server_prompt_tokens`, `server_cached_prompt_tokens`, `server_generation_tokens` and `decode_tok_s`: all 0, 0, 0, 0 and null because `qbench_agent.py` reads `vllm:*` counters from `/metrics` while NInfer `/metrics` exposes `llamacpp:*` names. These four counters and the decode rate are unavailable in the result JSON; engine-side counts are in `coding-runs-ninfer-nvfp4.md` (from `coding/ninfer-requests.jsonl` and the relay log, 450 requests in total).

| Run | Reward | Verifier checks | wall_s | requests (JSON) | prompt tokens (JSON) | cached prompt tokens (JSON) | generated tokens (JSON) | decode tok/s (JSON) | exception |
|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | 1.0 | reward 1; build_ok, package_json_valid, pyproject_toml, index_ts_plugin, css_keyframes, reduced_motion all true (6/6) | 188.3 | 0 | 0 | 0 | 0 | null | none |
| 2 | 1.0 | reward 1; all 6 checks true (6/6) | 222.8 | 0 | 0 | 0 | 0 | null | none |
| 3 | 1.0 | reward 1; all 6 checks true (6/6) | 167.4 | 0 | 0 | 0 | 0 | null | none |
| 4 | 1.0 | reward 1; all 6 checks true (6/6) | 197.3 | 0 | 0 | 0 | 0 | null | none |
| 5 | 1.0 | reward 1; all 6 checks true (6/6) | 208.6 | 0 | 0 | 0 | 0 | null | none |
| 6 | 1.0 | reward 1; all 6 checks true (6/6) | 205.8 | 0 | 0 | 0 | 0 | null | none |
| 7 | 1.0 | reward 1; all 6 checks true (6/6) | 162.7 | 0 | 0 | 0 | 0 | null | none |
| 8 | 1.0 | reward 1; all 6 checks true (6/6) | 177.7 | 0 | 0 | 0 | 0 | null | none |

- **Pass count** - 8 of 8 runs (reward 1.0 in every trial; `reward.json` carries `reward` 1 and all 6 verifier checks true)
- **Pass rate** - 1.0 (`pass_rate` 1.0 in the JSON)
- **Bar** - 7 of 8 met (8 of 8 passed); bar missed would be fewer than 7 of 8
- **Difference against the BF16 reference** - 0.00 in pass rate (1.00 against 1.00; 0 of 8 runs)
- **Decode median** - `decode_tok_s_median` is null in the JSON (unavailable from NInfer `/metrics`)
- **Engine-side counts** - from `coding-runs-ninfer-nvfp4.md` (NInfer request log and relay log, not the result JSON): 450 requests, all HTTP 200; 22,875,357 prompt tokens; 22,467,654 cached prompt tokens; 133,881 generated tokens; 177.67 decode tok/s overall; 532 tool calls parsed; largest prompt 87,583 tokens

## Runs - vLLM BF16 reference

One row per trial from `results/agent-vllm-bf16.json`. The `requests`, `prompt tokens`, `cached prompt tokens`, `generated tokens` and `decode tok/s` values are the JSON fields `server_requests`, `server_prompt_tokens`, `server_cached_prompt_tokens`, `server_generation_tokens` and `decode_tok_s` (deltas of the vLLM `/metrics` counters around each trial).

| Run | Reward | Verifier checks | wall_s | requests | prompt tokens | cached prompt tokens | generated tokens | decode tok/s | exception |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 1.0 | reward 1; build_ok, package_json_valid, pyproject_toml, index_ts_plugin, css_keyframes, reduced_motion all true (6/6) | 204.3 | 41 | 1,947,016 | 1,867,904 | 11,663 | 114.29 | none |
| 2 | 1.0 | reward 1; all 6 checks true (6/6) | 225.2 | 48 | 1,905,296 | 1,856,512 | 13,048 | 103.38 | none |
| 3 | 1.0 | reward 1; all 6 checks true (6/6) | 259.0 | 66 | 3,977,920 | 3,902,720 | 16,432 | 114.26 | none |
| 4 | 1.0 | reward 1; all 6 checks true (6/6) | 254.1 | 54 | 2,844,481 | 2,779,136 | 14,710 | 102.13 | none |
| 5 | 1.0 | reward 1; all 6 checks true (6/6) | 218.6 | 42 | 1,867,007 | 1,808,576 | 12,465 | 103.09 | none |
| 6 | 1.0 | reward 1; all 6 checks true (6/6) | 239.4 | 56 | 2,834,103 | 2,769,792 | 14,159 | 111.03 | none |
| 7 | 1.0 | reward 1; all 6 checks true (6/6) | 222.4 | 52 | 2,761,390 | 2,690,624 | 13,489 | 111.64 | none |
| 8 | 1.0 | reward 1; all 6 checks true (6/6) | 243.8 | 54 | 2,468,692 | 2,411,456 | 14,263 | 105.32 | none |

- **Pass count** - 8 of 8 runs (reward 1.0 in every trial; `reward.json` carries `reward` 1 and all 6 verifier checks true)
- **Pass rate** - 1.0 (`pass_rate` 1.0 in the JSON)
- **Bar** - 7 of 8 met (8 of 8 passed)
- **Difference against the BF16 reference** - reference build; difference of NInfer-all against it is 0.00
- **Decode median** - `decode_tok_s_median` 108.17740751773641 in the JSON (108.18 tok/s)
- **Sums from the JSON trials** - 413 requests, 20,605,905 prompt tokens, 20,086,720 cached prompt tokens, 110,229 generated tokens; all 413 requests HTTP 200 in the relay log

## Result and limits

**Result** - NInfer-all NVFP4 draft-7: 8 of 8 runs, pass rate 1.00, bar 7 of 8 met. vLLM BF16 reference: 8 of 8 runs, pass rate 1.00, bar 7 of 8 met. Difference in pass rate against the BF16 reference: 0.00 (0 of 8 runs). Every trial on both engines scored reward 1.0 with all 6 verifier checks true (`build_ok`, `package_json_valid`, `pyproject_toml`, `index_ts_plugin`, `css_keyframes`, `reduced_motion`).

- **Agent timeout** - 3600 s (`agent_timeout` 3600.0 in both result JSONs); longest wall time 222.8 s (NInfer-all run 2) and 259.0 s (vLLM BF16 run 3); no trial timed out
- **Exceptions** - `exception` is null and `harbor_exit` is 0 in all 16 trials; no timeout or exception occurred
- **Screenshots off** - `UV_OFFLINE=1`; `screenshot_test` is `extension install failed` and `screenshot` is null in all 16 trials (the offline `uv pip install` for the screenshot extension fails); screenshots are not part of the reward
- **NInfer-all counter zeros** - `server_requests`, `server_prompt_tokens`, `server_cached_prompt_tokens`, `server_generation_tokens` are 0.0 and `decode_tok_s` is null in all 8 NInfer-all trials because NInfer `/metrics` exposes `llamacpp:*`, not `vllm:*`. Engine-side counts for those runs are in `coding-runs-ninfer-nvfp4.md` (from the NInfer request log `coding/ninfer-requests.jsonl` and the relay log): 450 requests, 22,875,357 prompt tokens, 22,467,654 cached prompt tokens, 133,881 generated tokens, 177.67 decode tok/s overall
- **vLLM per-request log** - vLLM writes no per-request log file in this launch setup; the relay log `logs/muse-glimmer-coding-relay-bf16.jsonl` is the per-request log (413 lines, all HTTP 200) and the JSON counters are `/metrics` deltas matching it line for line. Largest prompt and tool-call counts per run are not recorded for this engine
- **Task copy** - the campaign-local copy `agent-task/muse-glimmer-jupyterlab-hello-anim` was used on both engines; `diff -r` against `src/scripts/codegen_task/harbor/jupyterlab-hello-anim` shows only `environment/Dockerfile` = `FROM hb__gpu-benchmark-jupyterlab-hello-anim:latest` and `task.toml` name `gpu-benchmark/muse-glimmer-jupyterlab-hello-anim`; no downloads happened (details in `coding-runs-ninfer-nvfp4.md` and `coding-runs-vllm-bf16.md`, Gaps and deviations)
- **Harness short request** - each run starts with one 2-message, 0-tool request with `max_tokens` 64 (8 per engine; `output_limit` on NInfer, `length` on vLLM); it is included in the counts. All other requests carry 25 tools and `max_tokens` 65,536
- **Scope** - one task (`jupyterlab-hello-anim`), 8 runs per engine; this is not a general coding benchmark. Both builds scored 8 of 8, so this task does not separate the builds at the bar 7 of 8
- **Known parser and template caveats** - vLLM logs `Auto-initialization of reasoning token IDs failed` at startup while its reasoning parser separated reasoning in every test (12 WARNING lines, 0 ERROR lines); NInfer native `--preserve-thinking` alone does not strip Muse Glimmer reasoning, so the campaign chat template with `--no-preserve-thinking` is required (coding-settings.md sections 2 and 7)
- **Temperature during runs** - the cooling gate applied to each single server start (NInfer-all 41.10 C <= 56 C; vLLM 49.70 C <= 50 C); during the runs the card was sampled at poll time only (NInfer-all 57.5 to 87.7 C; vLLM 84.70 C, 77.70 C, 73.40 C)
- **Verdict** - not recorded in this file; stage 11 records verdicts

## Files

- `coding-settings.md` - stage 10 actions 1 to 3: controls, template and strip, live check, tool calls, launch commands
- `coding-runs-ninfer-nvfp4.md` - action 4 on NInfer-all NVFP4 draft-7: gates, commands, engine-side counts, gaps
- `coding-runs-vllm-bf16.md` - action 4 on vLLM BF16 reference: gates, commands, metrics, gaps
- `results/agent-ninfer-nvfp4.json` - NInfer-all result JSON, 8 trials, pass rate 1.0
- `results/agent-vllm-bf16.json` - vLLM BF16 result JSON, 8 trials, pass rate 1.0
- `logs/muse-glimmer-coding-relay-ninfer.jsonl`, `logs/muse-glimmer-coding-relay-ninfer.jsonl.stdout` - NInfer relay request log (450 lines) and stdout
- `logs/muse-glimmer-coding-relay-bf16.jsonl`, `logs/muse-glimmer-coding-relay-bf16.jsonl.stdout` - vLLM relay request log (413 lines) and stdout
- `logs/muse-glimmer-coding-ninfer-serve.log` - NInfer server gates, launch command, output, stop
- `logs/muse-glimmer-coding-bf16-serve.log` - vLLM server gates, launch command, output, stop
- `logs/muse-glimmer-coding-ninfer.log`, `logs/muse-glimmer-coding-ninfer-runner.log` - NInfer qbench_agent runner log and stdout
- `logs/muse-glimmer-coding-bf16.log`, `logs/muse-glimmer-coding-bf16-runner.log` - vLLM qbench_agent runner log and stdout
- `logs/muse-glimmer-coding-ninfer-checks.log`, `logs/muse-glimmer-coding-vllm-checks.log`, `logs/muse-glimmer-coding-vllm.log` - settings-stage check logs and vLLM server log
- `coding/ninfer-requests.jsonl` - NInfer request log; lines 1 to 101 are the settings stage, line 102 onward is the action 4 session `serve-2858294-1798372217984480` (1,131 events, 450 requests)
- `coding/ninfer-stats-before.json`, `coding/ninfer-stats-after.json`, `coding/ninfer-metrics-before.txt`, `coding/ninfer-metrics-after.txt`, `coding/vllm-metrics-before.txt`, `coding/vllm-metrics-after.txt` - engine counter snapshots
- `coding/analysis-ninfer.txt`, `coding/analysis-vllm.txt`, `coding/analyze-agent-ninfer.py`, `coding/analyze-agent-vllm.py` - per-run engine-side summaries
- `coding/livecheck-ninfer.json`, `coding/livecheck-vllm-reasoning.json`, `coding/livecheck-vllm.json`, `coding/livecheck-offline.json`, `coding/livecheck-*-request.json` - live check evidence
- `coding/toolcalls/ninfer/`, `coding/toolcalls/vllm/` - tool-call requests, responses, SSE and `toolcalls-*.json` summaries
- `coding/chat_template.preserve_thinking.jinja` - campaign chat template (SHA-256 `cf102f6fe9809416ee74122bb592ac3372c2a1c431aba21b1650a68084dea118`)
- `coding/start-agent-ninfer.sh`, `coding/run-agent-ninfer.sh`, `coding/start-agent-vllm.sh`, `coding/run-agent-vllm.sh`, `coding/start-ninfer.sh`, `coding/start-vllm.sh`, `coding/stop-coding-server.sh` - start, run and stop scripts
- `coding/build-probe/` - classic-builder cache-miss and network-failure evidence
- `agent-jobs/` - trial jobs directories and logs for runs 1 to 8 on each engine (16 job directories)
- `agent-task/muse-glimmer-jupyterlab-hello-anim/` - campaign-local E30 task copy
- `relay.token` - mode 600 campaign-local relay token

DONE
