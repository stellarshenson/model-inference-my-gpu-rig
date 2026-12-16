---
name: claude-code-launcher
description: "Use when running Claude Code against a local model server that answers the Anthropic Messages API, writing one launcher script per local model that ends in exec claude, or pointing Claude Code at Strata or vLLM without a proxy; the launcher starts no server."
---

# Claude Code launcher (shared)

Builds the launcher script that runs Claude Code against a local model server that answers the Anthropic Messages API (`POST /v1/messages`). The filled-in Qwen3.8-Flash-Next launcher lives in [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md); each local model gets one copy of this template.

## Use when

- **Running Claude Code against a local model** - Strata and vLLM 0.31.0 both serve the Anthropic Messages API by default, so no proxy is needed
- **One launcher per local model** - the script lives in the my-gpu skill under `scripts/claude-<model>.sh` and ends in `exec claude "$@"`, so every Claude Code argument passes through; this is the same form as the `claude-deepseek` wrapper for the DeepSeek API
- **The server is already running** - the launcher starts no server
- **The filled-in example** - [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md) holds the launcher for that model, with the values `qwen38-flash-next[1m]`, `229376` and `xhigh`

## Steps

Fill the five placeholders by the rules below, then:

```bash
cat > ~/.claude/skills/my-gpu/scripts/claude-<model>.sh <<'EOF'
#!/bin/sh
# claude-<model> - runs Claude Code against <model> served on this workstation; arguments pass through
unset ANTHROPIC_API_KEY CLAUDE_CODE_OAUTH_TOKEN

export ANTHROPIC_AUTH_TOKEN='local'
export ANTHROPIC_BASE_URL="${<MODEL>_BASE_URL:-<server root URL>}"
export ANTHROPIC_MODEL='<served name>[1m]'
export ANTHROPIC_DEFAULT_OPUS_MODEL='<served name>[1m]'
export ANTHROPIC_DEFAULT_SONNET_MODEL='<served name>[1m]'
export ANTHROPIC_DEFAULT_HAIKU_MODEL='<served name>[1m]'
export CLAUDE_CODE_SUBAGENT_MODEL='<served name>[1m]'
export CLAUDE_CODE_AUTO_COMPACT_WINDOW='<server context - 32768>'
export CLAUDE_CODE_EFFORT_LEVEL='<highest effort the chat template accepts>'

exec claude "$@"
EOF
chmod 755 ~/.claude/skills/my-gpu/scripts/claude-<model>.sh
```

Start the model server, then run the launcher with any Claude Code arguments: `~/.claude/skills/my-gpu/scripts/claude-<model>.sh -p "<task>" --permission-mode bypassPermissions`.

| Variable | Rule |
|---|---|
| `ANTHROPIC_BASE_URL` | the server's root, not `/v1`; default to the fastest engine for the model, with a `<MODEL>_BASE_URL` override for the others |
| `ANTHROPIC_AUTH_TOKEN` | any dummy, with `ANTHROPIC_API_KEY` and `CLAUDE_CODE_OAUTH_TOKEN` unset; with no token set, claude sends its own credentials to the local endpoint |
| Model aliases (`ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL`, `CLAUDE_CODE_SUBAGENT_MODEL`) | the name the server serves (vLLM rejects any other name; Strata ignores it) plus `[1m]` on every alias; claude strips the suffix before the request and stops assuming 200,000 tokens for a model it does not know |
| `CLAUDE_CODE_AUTO_COMPACT_WINDOW` | the server's context minus 32,768 output tokens; Claude Code compacts at the minimum of this setting and the model's maximum window, which `[1m]` sets to 1M |
| `CLAUDE_CODE_EFFORT_LEVEL` | the highest reasoning effort the model's chat template accepts (read the template's `reasoning_effort` check); Claude Code sends it as `output_config.effort` and vLLM passes it to the template unchanged, so a value the template does not know fails every request |

## Verify

- **Request shape, captured** - Claude Code 2.1.301 sent `model` without the `[1m]` suffix, the beta header `context-1m-2025-08-07`, `max_tokens: 32000`, `thinking: {"type": "adaptive"}` and `output_config: {"effort": "xhigh"}`
- **Effort** - the Qwen3.8 template accepts `xhigh`, `medium` and `low`; `max` and `high` raise "Unexpected reasoning effort" on vLLM, while Strata maps both to `xhigh`
- **Runs on Strata** - a file-writing task (write `fib.py` and `test_fib.py`, run the tests) finished in 4 turns and 26.6 s; a one-word reply took 7.8 s
- **Earlier launchers without `[1m]`, effort and compact settings** - Strata 4 turns in 40 s; vLLM 0.31.0 6 turns in 22.9 s with every request answered 200
- **Thinking** - both servers return reasoning as `thinking` blocks; vLLM signs them with a random value and Strata with an empty `signature`, and neither side verifies it; `alwaysThinkingEnabled` in `~/.claude/settings.json` was accepted
- **Tools** - `tool_use` and `tool_result` blocks map onto the server's tool parser; no request was rejected
- **`count_tokens`** - vLLM serves `/v1/messages/count_tokens`; Claude Code did not call it
- **The Qwen3.8 instance** - the filled-in launcher in [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md) sets the served name `qwen38-flash-next[1m]` on every alias, the compact window `229376` (262,144 tokens minus 32,768 output tokens) and `xhigh`
- **Not measured** - long interactive sessions and the compaction point, subagents, image input; a launcher run against vLLM with the `[1m]`, compact and effort settings (the captured request carries only values vLLM accepts)

## Traps

- **Your configuration travels with it** - the launcher loads the full `~/.claude` setup (CLAUDE.md, skills, plugins, MCP servers, hooks), so every request carries about 63,000-73,000 input tokens before the task and the model follows those rules; `claude --bare` skips hooks, CLAUDE.md discovery and auto-memory but takes credentials only from `ANTHROPIC_API_KEY` or `apiKeyHelper` - not tested
- **Expected stderr** - "claude.ai connectors are disabled because ANTHROPIC_API_KEY or another auth source is set", `[claude-code:unrecognized_model]`, and an auto-mode classifier billing notice; none stops a run
- **Every run is a session** - each launcher run leaves a session folder under `~/.claude/projects/<encoded folder>/`; the project rule (`.claude/CLAUDE.md`) forbids runs from other folders without approval, and a test run's folder is deleted afterwards
- **Starting it from inside Claude Code** - a nested `claude` inherits the parent session's variables and attaches to its messaging socket; run the launcher through `env -u CLAUDECODE -u CLAUDE_CODE_CHILD_SESSION -u CLAUDE_CODE_SESSION_ID -u CLAUDE_PID -u CLAUDE_CODE_MESSAGING_SOCKET -u CLAUDE_CODE_MESSAGING_TOKEN -u CLAUDE_CODE_BRIDGE_SESSION_ID -u CLAUDE_CODE_SESSION_ATTENDED -u CLAUDE_CODE_ENTRYPOINT -u CLAUDE_CODE_EXECPATH -u CLAUDE_EFFORT`; a normal shell does not have them
- **The server must be running** - the launcher starts no server; a closed port fails the first request
- **Agent quality is the open risk** - on driver 616.92 vLLM lost 3 of 3 E30 agent benchmark trials with Qwen3.8 (replies past 60k-100k tokens of context lost track of tool results), FreeToken passed its one trial; none of that was re-tested on Strata or vLLM 0.31.0

## Sources

- Old recipe [r12-claude-code-local-model.md](../../../tmp/workflows/recipes-per-model/before/docs-recipes/r12-claude-code-local-model.md) (derived 2026-10-16 from Qwen3.8-Flash-Next on Strata and vLLM 0.31.0; absorbed as this file)
- [SOTA design](../../quantized-inference-sota.md): Pipeline, the Claude Code on a local model bullet
- my-gpu `SKILL.md`: Recipe - MoE decoders, the Claude Code on local model bullet
- Filled-in launcher: [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md), from the r10 and r13 snapshot recipes (`tmp/workflows/recipes-per-model/before/docs-recipes/`)
- Evidence: E30 agent benchmark trials, driver 616.92
