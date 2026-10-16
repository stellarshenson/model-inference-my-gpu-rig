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
