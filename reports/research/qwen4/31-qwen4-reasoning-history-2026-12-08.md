# Qwen 4 reasoning strip and effort cap: the layer between inference and harness, 2026-12-08

The layer is the Qwen 4 chat encoder itself, reached through `chat_template_kwargs`; no middleware is required for the two basic jobs. The checkpoint implements both: `preserve_thinking` (default true) drops prior-turn reasoning when set false, and `reasoning_effort` (xhigh/high/low/off, default high) sets the effort. The installed vLLM 0.35 nightly and llama.cpp b12977 both forward these settings out of the box and return reasoning out of band (verified-local [1][3][4]; documented-upstream [17][19]).

- vLLM FP8 carrier: send `chat_template_kwargs: {"preserve_thinking": false}` per request, or set `--default-chat-template-kwargs '{"preserve_thinking": false}'` on the server. Effort is the top-level `reasoning_effort` with `xhigh`, `high`, `low` or `none` (none becomes off). The hard cap is `thinking_token_budget`. `--reasoning-parser qwen4` splits `reasoning` from `content` in the response (verified-local [3][11]; documented-upstream [19]).
- llama.cpp b12977 Q4_K_M carrier: `--reasoning-format deepseek`, `--no-reasoning-preserve`, `--reasoning-budget N`, `--reasoning-effort low|high|xhigh`, and per-request `chat_template_kwargs`. The shipped GGUF template is classified Qwen3-Coder, and the b12977 caps probe reports `supports_preserve_reasoning` and `supports_reasoning_effort` true (verified-local [4][12][14]).
- Open-source proxies: anvil-serving is the only project reviewed with its own history strip (`strip_reasoning_history`); LiteLLM is the injection layer (`extra_body.chat_template_kwargs`); AISIX rewrites effort (`effort_mapping`); claude-code-router is not this layer (documented-upstream [5][32]-[44]).
- The strip boundary is the last user message, not the last tool result. Reasoning inside an active tool loop is kept by design; Qwen Cloud documents that omitting it degrades tool-call accuracy (verified-local [1]; documented-upstream [18]).
- No live GPU test was run. Server behavior comes from the installed sources, the b12977 binary and GGUF, and CPU renders; live server starts remain to be measured.

## Scope

- Question: what out-of-the-box or open-source layer strips prior-turn thinking and caps reasoning effort for Qwen 4 between model inference and the harness.
- Evidence base: the five arm checkpoints and the encoder proof under `tmp/workflows/qwen4-reasoning-strip/`. The directory contains `server-vllm.md`, `server-llamacpp.md`, `harness-layer.md`, `encoder-proof.md`, `checkpoint.md` and `prior-art.md`. All are present [2]; no arm is missing and no claim here is marked unverified for a missing arm.
- Carriers: the FP8 checkpoint `/home/lab/models/Qwen4-35B-A3B-FP8` on the installed vLLM wheel `0.35.0rc1.dev528+gfce098680`, and the Q4_K_M GGUF `/home/lab/models/Qwen4-35B-A3B-GGUF-Q4_K_M/` on llama.cpp b12977 (1.1.1-dev, commit `1579b0254`).
- Harness context: Claude Code with the captured 2.1.301 request shape (installed client 2.1.339) against the vLLM Anthropic Messages route is the Claude-Code-style case; DeepSeek Harness 0.1.5-rc.1, opencode, qwen-code and Qwen-Agent are the OpenAI-chat-completions cases.
- Excluded by this run: GPU work, vLLM or llama-server starts, NAS access, git operations, deletions, Docker, MCP servers and the Skill tool. This synthesis fetched no external URL; the upstream pages were fetched by the arm runs on 2026-12-08 and are recorded in their Sources sections.

## Protocol

1. List `tmp/workflows/qwen4-reasoning-strip/` and read every checkpoint. Record which arm wrote which fact and which checkout the fact came from.
2. Re-read the encoder contract in the checkpoint files at the exact lines the arms cite: `encoding_qwen4.py`, `tokenization_qwen4.py`, `processing_qwen4.py` under `/home/lab/models/Qwen4-35B-A3B-FP8/`.
3. Spot-check the installed vLLM renderer and protocol in the live wheel at `tmp/qwen4/venv/lib/python3.12/site-packages/vllm/`, and the b12977 offline probe output in `probe-params.txt` and `analysis-tool.txt`.
4. Resolve disagreements between arms before writing: the only one is the llama.cpp `supports_preserve_reasoning` capability, resolved in section 3 below from the b12977 probe on the shipped GGUF.
5. Assemble the report in the structure of report 30 [16]: Scope, Protocol, Results, Decision, Sources.

Labels used on every claim:

- **verified-local**: read in local source or binary, or measured by a CPU-only run on this workstation (the arm checkpoints' from-source and probe evidence).
- **documented-upstream**: stated in a fetched public documentation page or source repository.
- **unverified**: neither; needed but not established here, or a reading without a primary measurement.

This run did not test on a live GPU. No serving process was started for any claim in this report.

## Results

### 1. The encoder contract

The checkpoint is the source of both controls. The switch is a named parameter of the chat encoder, not a server feature.

| Control | Default | Effect | Evidence | Status |
|---|---|---|---|---|
| `preserve_thinking` | `True` | With `False`, every assistant message before the most recent `user` message loses its `reasoning_content`; assistant messages at or after the last user message keep it. The block renders as `<think></think>`; `content` and `tool_calls` survive. | `tokenization_qwen4.py:315` (`preserve_thinking: bool | None = True`); `encoding_qwen4.py:216-217` (None becomes True); `encoding_qwen4.py:236-251` (last-user scan and clear); render table in `encoder-proof.md` | verified-local [1][7][8] |
| `reasoning_effort` | `high` (from `(enable_thinking=None, reasoning_effort=None)`) | Accepts `xhigh`, `high`, `low`, `off`. Writes the system line `Reasoning effort is set to <level>.`; `off` prefills `<think></think>` in the generation prompt; `xhigh` opens a bare `<think>`. It does not strip history. | `tokenization_qwen4.py:314` (literal type); `encoding_qwen4.py:129-197` (mapping and rejection); `encoding_qwen4.py:276-280` (inserted line) | verified-local [1][7][8] |
| Flattened kwargs | n/a | `processing_qwen4.py:565` reads a flattened `preserve_thinking`; the wrapper name `chat_template_kwargs` is ignored as an image/video option. An engine must unpack the OpenAI wrapper into the tokenizer call. | `processing_qwen4.py:565` (`preserve_thinking=template_kwargs.get("preserve_thinking", True),`); CPU render 179 tokens with the wrapper, 155 with the flattened key | verified-local [1][9] |

Measured renders of the seven-case fixture in `encoder-proof.md` [1]:

| Render | OLD-THINK | CURRENT-THINK | Empty think blocks | Tokens |
|---|---|---|---|---:|
| defaults (high, preserve true) | present | present | 0 | 179 |
| `preserve_thinking=False` | absent | absent | 2 | 155 |
| `reasoning_effort=off` | present | present | 0 | 179 |
| `reasoning_effort=xhigh` | present | present | 0 | 180 |
| preserve false, no final user turn | absent | present | 1 | 151 |
| preserve false, active tool loop | present | present | 0 | 191 |
| preserve false, tool loop plus new user | absent | absent | 2 | 183 |

The boundary rule is the one an agent harness needs. The encoder's own comment at `encoding_qwen4.py:237-238` says: "A tool or system message does not begin a new user task. With no user turn, retain all reasoning rather than guessing a history boundary." The proof confirms it: in an active tool loop with no new user message, both reasoning blocks survive; when user turn 3 is appended, both are emptied (verified-local [1][7]). A strip that also removes the current loop's reasoning is more aggressive than the checkpoint's own rule.

Defaults and publisher guidance: the model card states thinking mode defaults to `reasoning_effort="high"` with `preserve_thinking` enabled, and Qwen Cloud says to return historical thinking in the assistant `reasoning_content` field, not concatenated into `content`, and to include the immediately preceding reasoning when sending tool results back (documented-upstream [10][17][18]).

The two controls are independent. Modes c and d above show effort changes with `preserve_thinking` at its default, so both reasoning blocks remain; a request that wants both effects must send both settings (verified-local [1]).

### 2. What the installed vLLM does out of the box

Server of record: wheel `0.35.0rc1.dev528+gfce098680`, launched with `VLLM_USE_RUST_FRONTEND=1`, so the HTTP frontend is the `vllm-rs` binary and the Qwen4 renderer is its Rust port of the checkpoint encoder. The Rust path reads the effort in `convert.rs` and consumes it in `encoding.rs` [21][22]. The Python renderer is the equivalent path when the Rust frontend is off; both agree on the facts below (verified-local [3][11][15]). The current `serve.sh` sets `--reasoning-parser qwen4` and `--tool-call-parser qwen4` but sets neither `--default-chat-template-kwargs` nor `--reasoning-effort-map` (verified-local [5][15]).

Request fields accepted:

| Field | Where it goes | Qwen4 values | Effect | Status |
|---|---|---|---|---|
| `reasoning_effort` | Top-level chat-completions field, and the Anthropic route's `output_config.effort` | `xhigh`, `high`, `low`; top-level `none` is lowered to `off`. `minimal`, `medium`, `max` are rejected by the Qwen4 renderer. Top-level `off` is not in the request enum. | Writes the system effort line. An instruction, not a token cap. | verified-local [3]; documented-upstream [19] |
| `chat_template_kwargs` | Top-level chat-completions field; also accepted in the Anthropic Messages body | `preserve_thinking`, `reasoning_effort`, `enable_thinking` (with `thinking` renamed) | Forwarded to the encoder; request values override the server default. `preserve_thinking` reaches the encoder only here or through the server default. | verified-local [3]; documented-upstream [19] |
| `thinking_token_budget` | Top-level integer | `-1` unlimited, `N` a hard cap | Sampler forces `</think>` when the budget is reached. Requires the reasoning config that `--reasoning-parser qwen4` installs. | verified-local [3] |
| `include_reasoning` | Top-level boolean | `false` | Suppresses the reasoning field in the response while the tokens are still generated. Response-side only. | verified-local [3]; documented-upstream [19] |
| `enable_thinking` | Only inside `chat_template_kwargs` | boolean | Alias path; `none` effort is mapped to `off` before the encoder sees it. | verified-local [3] |

The server default is `preserve_thinking=true` and effort `high`. No vLLM code passes `preserve_thinking`; the default comes independently from the tokenizer (`tokenization_qwen4.py:315`) and the Rust renderer (`encoding.rs:81-82`) (verified-local [3][8]). There is no dedicated `--preserve-thinking` flag and no environment variable for it.

Server flags that exist:

- `--default-chat-template-kwargs '{"preserve_thinking": false}'` sets the server-wide default; request values take priority (documented-upstream [19]; implemented in the local source, verified-local [3]).
- `--reasoning-effort-map '{"xhigh": "low"}'` rewrites the typed top-level effort and the Anthropic `output_config.effort`. It does not rewrite a `reasoning_effort` placed inside `chat_template_kwargs`. The installed `serve.sh` does not set it, so a client sending `medium` currently gets an invalid-request error (verified-local [3]).

Response split under `--reasoning-parser qwen4`: the parser is registered in both frontends. Reasoning is removed from `content` and returned in the vLLM-specific `reasoning` field: non-streaming `choices[0].message.reasoning`, streaming `choices[0].delta.reasoning`. The old field name `reasoning_content` is no longer emitted; the docs say to replace it with `reasoning` (verified-local [3]; documented-upstream [19]).

Thinking inlined in `content` is ordinary text to vLLM. The renderer test asserts a literal `<think></think>` in a message cannot produce control tokens, and no Qwen4 renderer path inspects content for thinking and removes it (verified-local [3]). A harness that inlines thinking into `content` therefore cannot have it stripped by `preserve_thinking`.

Plain statement of what the client must send: prior thinking in the assistant `reasoning` or `reasoning_content` field, `preserve_thinking=false` in `chat_template_kwargs` (or rely on a server default set to false with `--default-chat-template-kwargs`), effort as top-level `reasoning_effort` with `xhigh`, `high`, `low` or `none`, and `thinking_token_budget` when a hard ceiling is wanted (verified-local [3]). The vLLM docs show a client appending `response.choices[0].message.reasoning` back into assistant history; the interleaved-thinking page lists only Kimi-K2 and MiniMax-M2, so the Qwen4 route here is from source [3][20].

### 3. What llama.cpp b12977 does out of the box

Exact flags from the installed `llama-server --help` (verified-local [4][12][31]):

| Flag | Default | Effect | Status |
|---|---|---|---|
| `--reasoning-format FORMAT` | `auto`, defined as `deepseek` | `deepseek` puts thoughts in `message.reasoning_content` and leaves them out of `message.content`; `none` leaves them inline; `deepseek-legacy` does both. | verified-local [4][12][28] |
| `--reasoning [on|off|auto]` | `auto` (detected from the template; on for Qwen4) | Sets `enable_thinking`. `off` pre-closes the think block in the generation prompt. Not a history strip. | verified-local [4][12] |
| `--reasoning-effort LEVEL` | `default`, which leaves the template default `high` | Passes the effort to the template. For this GGUF only `low`, `high`, `xhigh` are valid; `minimal`, `medium`, `max` make the template raise. | verified-local [4][12][14] |
| `--reasoning-budget N` | `-1` (unrestricted) | `0` ends thinking immediately; `N>0` caps generated thinking tokens and forces the first end tag when the budget is exhausted. | verified-local [4][29]; generation-time forcing unverified (server not started) |
| `--reasoning-budget-message MESSAGE` | none | Text injected before the forced end tag. | verified-local [4][12] |
| `--reasoning-preserve` / `--no-reasoning-preserve` | enabled | b12977 writes `default_template_kwargs["preserve_reasoning"]="true"` when absent and maps it to the template variables, including `preserve_thinking`. | verified-local [4][25][26] |
| `--chat-template-kwargs JSON` | none | Merges template kwargs. Setting `enable_thinking` or `preserve_reasoning` here is deprecated in favour of the two flags, but it still works. | verified-local [4][12][25] |
| `--jinja` / `--no-jinja` | enabled | Required for the GGUF template. | verified-local [4][12] |

The GGUF template finding: the dumped template at `template-qwen4.jinja` reads `enable_thinking`, `reasoning_effort` (`xhigh`, `high`, `low`, `off` only), `preserve_thinking` (default true) and the message fields `reasoning_content` and `reasoning` [13][14]. llama.cpp classifies it as the specialized Qwen3-Coder format [27]. The offline caps probe on the shipped GGUF reports (verified-local [4][14]):

```json
{
  "supports_preserve_reasoning": true,
  "supports_reasoning_effort": true,
  "reasoning_effort_levels": ["low", "high", "xhigh"],
  "reasoning_effort_rejected": ["minimal", "medium", "max"]
}
```

The params probe reports `supports_thinking: 1`, thinking start tag `<think>`, and end tags `</think>` and `<tool_call>` for the compact layout; the compact condition (generation prompt ends `<think></think>`) is true for this template. The sandboxed renders confirm the strip: with `preserve_reasoning=true` the prompt contains `<think>OLD-THINK</think>FIRST-ANSWER`; with `preserve_reasoning=false` it contains `<think></think>FIRST-ANSWER`. A render of an active tool loop with two assistant/tool turns keeps both THINK-A and THINK-B under `preserve_thinking=false` (verified-local [4][14]).

One disagreement between checkpoints and its resolution: `prior-art.md` read the Qwen4 Jinja template text from the llama.cpp repository and inferred that the template does not declare `supports_preserve_reasoning`, so `--no-reasoning-preserve` would have no effect [6]. The b12977 offline probe on the chat template dumped from the shipped GGUF reports the capability true, and the renders show `preserve_reasoning=false` stripping. The capability is determined by llama.cpp's template analysis, not by a literal string in the template. The local, build-specific evidence governs: on b12977 the flag and the per-request kwarg work (verified-local [4][14]; the analyzer mechanism itself unverified).

Per-request controls (verified-local source [4][24][30]):

- OpenAI `/v1/chat/completions`: `chat_template_kwargs: {"preserve_reasoning": false}`, `reasoning_budget_tokens` (alias `thinking_budget_tokens`), `reasoning_budget_message`, `reasoning_effort`.
- Anthropic `/v1/messages`: `thinking` blocks in history are converted to `reasoning_content`; `extra_params` is merged into the request, so it can carry `chat_template_kwargs` and the budget fields.
- In-flight stop: `reasoning_control: true` arms the budget sampler on demand, and `POST /v1/chat/completions/control` with `{"id": ..., "action": "reasoning_end"}` forces the end tag.

History limit: llama-server keeps no history; it renders only the `messages` array in the request. With the default preserve, prior `reasoning_content` is rendered back. `preserve_reasoning=false` drops it only before the last user message; inside one user turn's tool loop it stays. The only complete strip in that shape is client-side (do not resend thinking) or a custom template that ignores `reasoning_content` unconditionally (verified-local [4]).

### 4. Harness and proxy table

Which OSS project to put in front of which harness, and which feature does the strip and the cap:

| Client harness | Project in front | Placement | Strip feature | Cap feature | Status |
|---|---|---|---|---|---|
| Claude Code, captured 2.1.301 request shape (installed client 2.1.339), Anthropic Messages | vLLM 0.35 nightly FP8, no proxy | Engine | Server default `--default-chat-template-kwargs '{"preserve_thinking": false}'`; the route maps assistant `thinking` blocks to `Reasoning` so the strip can act | `output_config.effort` maps to `reasoning_effort`; `--reasoning-effort-map` for a global rewrite; `thinking_token_budget` for a hard ceiling | verified-local engine behavior [3][5][23]; live Claude Code to Qwen4 route unverified |
| Claude Code | LiteLLM 1.112.3 | Proxy, `/v1/messages` in | Injection only: `litellm_params.extra_body.chat_template_kwargs = {"preserve_thinking": false}`; the engine does the strip; the `extra_body` merge is documented for chat completions, and the native `/v1/messages` passthrough has not been shown to merge it | `reasoning_effort` mapping to `output_config.effort`; a pre-call hook for per-request policy | documented-upstream [5][32][33][34]; Qwen4 route not measured here |
| Claude Code | anvil-serving 3.4.0 | Proxy, Anthropic in, OpenAI-compatible vLLM tier out | Its own `strip_reasoning_history = true`, which removes prior assistant `reasoning_content`, `reasoning` and `reasoning_text`, including inside a tool cycle | Tier `extra_body` / `extra_body_defaults` can carry a fixed `reasoning_effort`; `supportedReasoningEfforts` is only a declaration | documented-upstream [5][35]; not installed or measured here |
| Claude Code | AISIX OSS | Proxy | None documented | `effort_mapping` rewrites `output_config.effort` on `/v1/messages`; `*` fallback, `null` removal | documented-upstream [5][36]; not measured here |
| Claude Code | claude-code-router 3.1.6 | Router | None: v3 deletes top-level `thinking` and `reasoning_split` parameters only, not history blocks | None | documented-upstream [5][37]; not the reasoning layer |
| DeepSeek Harness 0.1.5-rc.1 (OpenAI chat completions) | vLLM or llama.cpp direct | Engine | Request `chat_template_kwargs` with `preserve_thinking` / `preserve_reasoning` false | `reasoning_effort`; `thinking_token_budget` or `reasoning_budget_tokens` | verified-local engine side [3][4]; whether this harness resends reasoning unverified |
| opencode 2.4.6 | Engine direct, plus plugin | Harness | `@ghilteras/opencode-reasoning-pruner` prunes historical reasoning parts, keeping the last turn | Model variants from `capabilities.reasoning.effort`; `body` overlay can inject `chat_template_kwargs` | documented-upstream [5][38][39]; not run against Qwen4 |
| qwen-code 0.29.7 | Engine direct | Harness | `extra_body.preserve_thinking = false` is the opt-out; the default is preserve | `/effort` and `model.reasoningEffort`; Qwen4 sends a flat `reasoning_effort` | documented-upstream [5][40][41] |
| Qwen-Agent | Engine direct | Harness | No named switch; `generate_cfg` / `extra_body` can carry `chat_template_kwargs` | Same `extra_body` route | documented-upstream [5][42] |
| Any OpenAI-compatible client | cc-thinkfix 0.2.1 | Proxy | Normalizes Anthropic thinking blocks only; no history strip | None | documented-upstream [5][43] |
| Any OpenAI-compatible client | billion-context | Proxy | `compress.reasoning.drop` removes one historical reasoning run before a closed `compress` call, 2048-character threshold; no tool-loop strip | None | documented-upstream [5][44] |

Reading the table by harness:

- A Claude-Code-style harness needs no proxy on this rig. The vLLM Anthropic route already accepts the effort field and the thinking blocks, and the server default does the strip. Put LiteLLM in front only when one gateway must serve several engines; put anvil-serving in front only when a proxy-side strip is mandated; put AISIX in front only when a declarative effort rewrite is wanted.
- An OpenAI-compatible harness (DeepSeek Harness, Qwen-Agent, qwen-code) points at the engine directly. qwen-code has its own preserve switch; Qwen-Agent and DeepSeek Harness need the request kwargs injected by their own config, or by LiteLLM.
- opencode is the one mainstream harness with a shipped history pruner as an external plugin; without it, opencode preserves reasoning through tool loops by design.

### Limitations

- No live GPU test in this run. The vLLM claims come from the installed wheel at the exact commit and from CPU tokenizer renders; the llama.cpp claims come from the b12977 binary, its exact source and offline template renders. Neither server was started.
- The effort levels are prompt instructions, not enforced caps. The only hard caps are `thinking_token_budget` on vLLM and `--reasoning-budget` / `reasoning_budget_tokens` on llama.cpp; llama.cpp's generation-time forcing was verified from source and arming only, not executed.
- `preserve_thinking=false` empties the think block but keeps the two control tokens; the saving is the reasoning text. The measured saving is 24 tokens on the 179-token fixture, not a production measurement.
- The Qwen4 strip boundary is per user turn. In a one-prompt agent loop it removes nothing inside the loop. The harness or proxy strip is the only complete answer there, and Qwen Cloud warns it can reduce tool-call accuracy.
- The cost of replay is measured upstream, not here: QbitX reports earlier thinking at 63 percent of a step-57 prompt and says `preserve_thinking: false` did not fix a one-turn loop [45]; Unsloth measures a turn-2 prompt of 14,294 tokens with the thought duplicated against 8,294 without it [46]; vLLM issue #72149 reports a Qwen4 FP8 loop at 18.19M input tokens over 251 tool calls, and issue #49281 states the Responses path has no way to drop earlier-turn reasoning from input [47][48].
- The Claude Code request shape cited here is the captured 2.1.301 shape from the Qwen3.8 launcher. There is no Qwen4 launcher and no captured Qwen4 request yet.
- anvil-serving, AISIX, LiteLLM and the other proxies were read from their documentation and source, not installed or tested on this rig. Their rows are documented-upstream, not verified-local.

## Decision

Use the engine's chat-template control. It is the smallest complete change, it preserves the active tool loop as the checkpoint and Qwen Cloud intend, and it needs no new process.

For the vLLM FP8 carrier [3][5][11][15]:

```text
vllm serve /home/lab/models/Qwen4-35B-A3B-FP8 \
  ... existing flags: --max-model-len 32768 --enable-auto-tool-choice \
      --tool-call-parser qwen4 --reasoning-parser qwen4 ... \
  --default-chat-template-kwargs '{"preserve_thinking": false}' \
  --reasoning-effort-map '{"xhigh": "low"}'
```

- The first added flag strips reasoning from assistant turns before the last user message and keeps the active loop.
- The second rewrites the typed effort before the encoder; the example lowers `xhigh` to `low`, which caps a client that sends `xhigh` (the captured Claude Code default). Add more keys if other levels must move too. Qwen4 accepts `low`, `high`, `xhigh`, `off`; do not map to `minimal`, `medium` or `max`.
- Per request: `"chat_template_kwargs": {"preserve_thinking": false}` (or rely on the server default), top-level `"reasoning_effort": "low"` (or `"none"` for off), and `"thinking_token_budget": 1024` when a hard cap is wanted.
- The client must send prior thinking in the assistant `reasoning` or `reasoning_content` field. Thinking inlined in `content` is invisible to the strip.
- All of this is proposed on the installed sources and CPU renders. The engine-level check still to run: start with the two flags, send the fixture from `proof/encoder_proof.py` with top-level `reasoning_effort: "xhigh"` so the map rewrites it to `low` (or send `"low"` directly), decode the prompt, and confirm `OLD-THINK` is absent, the active loop's reasoning is present, and the prompt says `Reasoning effort is set to low.`

For the llama.cpp Q4_K_M carrier [4][12][13][14]:

```bash
llama-server \
  -m /home/lab/models/Qwen4-35B-A3B-GGUF-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --jinja --reasoning-format deepseek --no-reasoning-preserve \
  --reasoning-budget 1024 \
  --reasoning-budget-message "Reasoning budget reached. Answer with the best current solution." \
  --reasoning-effort high
```

- Per request on `/v1/chat/completions`: `"chat_template_kwargs": {"preserve_reasoning": false}`, `"reasoning_budget_tokens": 1024`, `"reasoning_effort": "low"`.
- On `/v1/messages` the same values go inside `extra_params`.
- Use only `low`, `high` or `xhigh` for this model; `minimal`, `medium` and `max` are rejected with a 400 on the OpenAI field.
- The tool-loop gap remains: within one user turn the template keeps earlier iterations' thinking. The harness must not resend it, or a custom template must ignore `reasoning_content` unconditionally.
- Proposed, not measured live. The budget sampler arming and the template renders are verified; a live forced end tag was not run.

For a Claude-Code-style harness [5][49]:

- Point it at the vLLM Anthropic route with the server default strip; Claude Code needs no modification.
- Set `CLAUDE_CODE_EFFORT_LEVEL=low` for the cap (or `high`/`xhigh` where the task needs it). Do not set `medium`: Qwen4 rejects it, so every request would fail.
- Claude Code sends assistant thinking blocks back within a tool-use turn; the vLLM route maps them to `Reasoning`, so the strip acts on history. A harness that flattens thinking into text gets no strip.
- Proposed, not measured here: no Qwen4 launcher exists yet; the Qwen3.8 launcher is the template.

If a proxy must own the strip, use anvil-serving 3.4.0 with `strip_reasoning_history = true` on a qualified OpenAI-compatible tier and `chat_template_kwargs` injected through tier `extra_body`. It is the only reviewed OSS project with an explicit history strip, but its strip also removes reasoning inside the active tool cycle, which is more aggressive than the Qwen4 rule and contradicts Qwen Cloud's accuracy guidance. It is not installed or measured here. If one gateway must front several harnesses and engines, use LiteLLM 1.112.3 and let the engine do both jobs through `extra_body.chat_template_kwargs`; a per-step effort policy is custom code in a pre-call hook. Do not use claude-code-router as the reasoning layer.

Bottom line: no single OSS proxy ships both jobs for every harness. The engine ships both; the proxy only injects the settings, and anvil-serving is the one proxy that strips history itself.

## Sources

Local files read:

| # | Source |
|---:|---|
| 1 | `tmp/workflows/qwen4-reasoning-strip/encoder-proof.md` - seven-render proof, token counts, processor path, public sources |
| 2 | `tmp/workflows/qwen4-reasoning-strip/checkpoint.md` - arm summary and measured numbers |
| 3 | `tmp/workflows/qwen4-reasoning-strip/server-vllm.md` - installed wheel behavior, request fields, Rust and Python sources, response split |
| 4 | `tmp/workflows/qwen4-reasoning-strip/server-llamacpp.md` - b12977 flags, defaults, template finding, per-request fields |
| 5 | `tmp/workflows/qwen4-reasoning-strip/harness-layer.md` - harness and proxy survey, current rig setup, recommendations |
| 6 | `tmp/workflows/qwen4-reasoning-strip/prior-art.md` - Qwen, vLLM, SGLang, llama.cpp and third-party prior art; conflict on the llama.cpp capability |
| 7 | `/home/lab/models/Qwen4-35B-A3B-FP8/encoding_qwen4.py` - strip rule at lines 236-251, effort mapping at 129-197, effort line at 276-280 |
| 8 | `/home/lab/models/Qwen4-35B-A3B-FP8/tokenization_qwen4.py` - `reasoning_effort` at 314, `preserve_thinking` at 315 |
| 9 | `/home/lab/models/Qwen4-35B-A3B-FP8/processing_qwen4.py` - flattened `preserve_thinking` at 565 |
| 10 | `/home/lab/models/Qwen4-35B-A3B-FP8/README.md` - default effort high, preserve enabled |
| 11 | `tmp/qwen4/venv/lib/python3.12/site-packages/vllm/` - installed wheel `0.35.0rc1.dev528+gfce098680`; renderer `renderers/qwen4.py`, protocol `entrypoints/openai/chat_completion/protocol.py` |
| 12 | `/home/lab/src/llama.cpp-b12977/llama-b12977/llama-server` - build 12977, commit 1579b0254, `--help` and `--version` |
| 13 | `/home/lab/models/Qwen4-35B-A3B-GGUF-Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` - GGUF metadata and embedded chat template |
| 14 | `tmp/workflows/qwen4-reasoning-strip/template-qwen4.jinja`, `probe-params.txt`, `analysis-tool.txt`, `template-render-tests.txt` - template text, caps and params probes, sandboxed renders |
| 15 | `tmp/workflows/qwen4-vllm-fix/serve.sh` - installed server flags, read by the harness-layer arm [5] |
| 16 | `reports/research/qwen4/30-qwen4-35b-a3b-2026-12-08.md` - report structure only, not evidence |

Upstream URLs, fetched by the arm runs on 2026-12-08 and recorded in the checkpoints:

| # | Source |
|---:|---|
| 17 | https://huggingface.co/Qwen/Qwen4-35B-A3B - model card: default effort high, preserve enabled, effort ladder, reasoning_content guidance |
| 18 | https://docs.qwencloud.com/developer-guides/text-generation/thinking - preserve behavior, reasoning_content in tool flows, thinking_budget |
| 19 | https://docs.vllm.ai/en/latest/features/reasoning_outputs/ - reasoning field, `--default-chat-template-kwargs`, `--reasoning-effort-map`, thinking budget, `include_reasoning` |
| 20 | https://docs.vllm.ai/en/latest/features/interleaved_thinking/ - client returns prior reasoning in assistant history |
| 21 | https://github.com/vllm-project/vllm/blob/fce098680c0ee62b132f460a4f6f8f24615905a7/rust/src/chat/src/renderer/qwen4/encoding.rs - Rust Qwen4 renderer: preserve default and strip rule |
| 22 | https://github.com/vllm-project/vllm/blob/fce098680c0ee62b132f460a4f6f8f24615905a7/rust/src/server/src/routes/openai/chat_completions/convert.rs - `reasoning_effort` and `chat_template_kwargs` lowering |
| 23 | https://github.com/vllm-project/vllm/blob/fce098680c0ee62b132f460a4f6f8f24615905a7/rust/src/server/src/routes/anthropic/convert.rs - `output_config.effort` to `reasoning_effort`, thinking blocks to `Reasoning` |
| 24 | https://raw.githubusercontent.com/ggml-org/llama.cpp/1579b0254/tools/server/server-common.cpp - per-request `chat_template_kwargs` merge, budget fields, effort validation |
| 25 | https://raw.githubusercontent.com/ggml-org/llama.cpp/1579b0254/common/arg.cpp - `preserve_reasoning` default true, effort flag parsing |
| 26 | https://raw.githubusercontent.com/ggml-org/llama.cpp/1579b0254/common/chat.cpp - `reasoning_content` parsing and preserve mapping |
| 27 | https://raw.githubusercontent.com/ggml-org/llama.cpp/1579b0254/common/parsers/qwen3-coder.cpp - Qwen3-Coder classification, compact think tags, end tags |
| 28 | https://raw.githubusercontent.com/ggml-org/llama.cpp/1579b0254/common/common.h - `auto` reasoning format equals `deepseek` |
| 29 | https://raw.githubusercontent.com/ggml-org/llama.cpp/1579b0254/common/sampling.cpp - budget sampler arming and forcing |
| 30 | https://raw.githubusercontent.com/ggml-org/llama.cpp/1579b0254/tools/server/server-chat.cpp - Anthropic thinking blocks to `reasoning_content`, `extra_params` merge |
| 31 | https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md - `--reasoning-budget` and `--reasoning-preserve` documentation |
| 32 | https://docs.litellm.ai/docs/providers/togetherai - `chat_template_kwargs` passthrough on chat completions, Messages and Responses |
| 33 | https://docs.litellm.ai/docs/anthropic_unified/native_passthrough - `/v1/messages` native passthrough |
| 34 | https://docs.litellm.ai/docs/completion/drop_params - `drop_params`, `additional_drop_params`, `modify_params` scope |
| 35 | https://github.com/fakoli/anvil-serving/blob/main/docs/CONFIGURATION.md - `strip_reasoning_history`, tier `extra_body` |
| 36 | https://docs.api7.ai/ai-gateway/models/reasoning-effort-mapping - `effort_mapping` on Messages, chat completions and Responses |
| 37 | https://github.com/musistudio/claude-code-router/blob/v3.1.6/packages/core/src/gateway/upstream/executor.ts - deletion of top-level thinking parameters |
| 38 | https://github.com/anomalyco/opencode/issues/54492 - `chat_template_kwargs` dropped from the request body in V2 |
| 39 | https://www.npmjs.com/package/@ghilteras/opencode-reasoning-pruner - opencode plugin that prunes historical reasoning parts |
| 40 | https://github.com/QwenLM/qwen-code/pull/5637 - `extra_body.preserve_thinking = true` default for DashScope |
| 41 | https://github.com/QwenLM/qwen-code/pull/6072 - unified `/effort`, `model.reasoningEffort`, flat `reasoning_effort` for Qwen4 |
| 42 | https://github.com/QwenLM/Qwen-Agent/blob/main/qwen_agent/llm/base.py - `reasoning_content` re-emitted on assistant messages |
| 43 | https://www.npmjs.com/package/cc-thinkfix - Anthropic thinking block normalization only |
| 44 | https://github.com/ranxianglei/billion-context/blob/6282f356a393f07a9fa9a831fc91fc76637c7c31/CONFIGURATION.md - `compress.reasoning.drop` |
| 45 | https://docs.qbitz.foo/docs/local-llm/reasoning-and-sampling - community measurement: preserve false does not fix a one-turn tool loop |
| 46 | https://github.com/unslothai/unsloth/pull/21535 - duplicated thought doubles the next prompt, 14,294 versus 8,294 tokens |
| 47 | https://github.com/vllm-project/vllm/issues/72149 - Qwen4 FP8 multi-turn tool loop defect at low and high effort |
| 48 | https://github.com/vllm-project/vllm/issues/49281 - no way to drop earlier-turn reasoning on the Responses path |
| 49 | https://code.claude.com/docs/en/model-config - `CLAUDE_CODE_EFFORT_LEVEL` and the documented thinking controls |

This synthesis fetched no URL of its own; items 17-49 are the pages the arm runs fetched, as recorded in checkpoints 3, 4, 5 and 6. Every claim above carries a checkpoint reference or one of these URLs, and every claim is labelled verified-local, documented-upstream or unverified.
