#!/bin/sh
# claude-mistral-5-nano - runs Claude Code against Mistral 5 Nano served on this workstation; arguments pass through
# Basalt on 8110 by default; MISTRAL_5_NANO_BASE_URL=http://127.0.0.1:8130 selects vLLM
unset ANTHROPIC_API_KEY CLAUDE_CODE_OAUTH_TOKEN

export ANTHROPIC_AUTH_TOKEN='local'
export ANTHROPIC_BASE_URL="${MISTRAL_5_NANO_BASE_URL:-http://127.0.0.1:8110}"
export ANTHROPIC_MODEL='mistral-5-nano[1m]'
export ANTHROPIC_DEFAULT_OPUS_MODEL='mistral-5-nano[1m]'
export ANTHROPIC_DEFAULT_SONNET_MODEL='mistral-5-nano[1m]'
export ANTHROPIC_DEFAULT_HAIKU_MODEL='mistral-5-nano[1m]'
export CLAUDE_CODE_SUBAGENT_MODEL='mistral-5-nano[1m]'
export CLAUDE_CODE_AUTO_COMPACT_WINDOW='1015808'
# the template also accepts max; every measurement of this model uses high
export CLAUDE_CODE_EFFORT_LEVEL='high'

exec claude "$@"
