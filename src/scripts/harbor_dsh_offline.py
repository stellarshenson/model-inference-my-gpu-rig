"""DeepSeek Harness (dsh) run headless inside the task container (E30 agent benchmark, third harness arm).

`dsh --profile headless "<task>"` runs one task until the agent's turn ends, prints the final answer and exits 0 when
the turn completed. The task container has no internet access, so the npm install made on the host
(`npm install --ignore-scripts @deepseek-ai/dsh@0.1.5-rc.1` in tmp/agent-bench/dsh/, packed as a tarball) is copied in.
A patch overlay adds a `vllm-local` route (pi-ai `openai-completions`) for the served model and makes it the default
model; no reasoning effort is sent, so the chat template's default `xhigh` applies. `DSH_PERMISSION_MODE=danger-full-access`
approves every tool call (the container is the sandbox) and `DSH_TELEMETRY_MODE=DISABLED` stops session export.
The exit code is written to /logs/agent/dsh.exit instead of failing the run, so the verifier also runs after an aborted turn.
Goal rounds (2026-09-15): both trials on driver 616.92 ended when a reply carried no tool call, which ends a dsh turn
and the headless run. dsh's own continuation is a goal: dsh-goal-round-driver re-prompts an idle agent with a
<goal_round> message while its goal is active and armed. The stock headless runner exits at the first idle, which
cancels the round queued at that idle, so the packed tarball carries a patched dsh-headless/lib/index.js
(whenGoalRoundsDone: wait while a goal is active and armed, stop after 60 s without session events; the stock
tarball is kept as dsh-0.1.5-rc.1-offline-stock.tgz), and run() appends a create_goal instruction to the task.
Select with: harbor run --agent-import-path harbor_dsh_offline:OfflineDeepSeekHarness -m <model> --ak base_url=<url>/v1
"""
import json
import os
import shlex
from pathlib import Path

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template

TARBALL = Path(__file__).resolve().parents[2] / "tmp/agent-bench/dsh/dsh-0.1.5-rc.1-offline.tgz"
PREFIX = "/opt/dsh"
PATCH = "/installed-agent/vllm-route.patch.yml"


class OfflineDeepSeekHarness(BaseInstalledAgent):
    def __init__(self, *args, base_url=None, max_tokens=65536, context_window=262144, **kwargs):
        super().__init__(*args, **kwargs)
        self.base_url, self.max_tokens, self.context_window = base_url, int(max_tokens), int(context_window)

    @staticmethod
    def name() -> str:
        return "deepseek-harness"

    def get_version_command(self) -> str | None:
        return f"node -p \"require('{PREFIX}/node_modules/@deepseek-ai/dsh/package.json').version\""

    async def install(self, environment) -> None:
        await environment.upload_file(TARBALL, "/tmp/dsh.tgz")
        # node:sqlite (session query plugin) needs node 22.13 or later
        await self.exec_as_root(environment, command=f"mkdir -p {PREFIX} && tar xzf /tmp/dsh.tgz -C {PREFIX} "
                                                     f"&& node -e \"require('node:sqlite')\"")

    @with_prompt_template
    async def run(self, instruction, environment, context) -> None:
        # JSON is valid YAML, and the patch loader reads YAML
        route = [{"id": "llm-pi-ai", "config": {"providers": {"vllm-local": {
                     "displayName": "vLLM local", "api": "openai-completions", "baseURL": self.base_url,
                     "apiKeyEnv": "VLLM_API_KEY", "models": [{"id": self.model_name, "name": self.model_name,
                                                              "contextWindow": self.context_window,
                                                              "maxTokens": self.max_tokens}]}}}},
                 {"id": "agent-default-model", "config": {"provider": "vllm-local", "model": self.model_name}}]
        patch = self.logs_dir / "vllm-route.patch.yml"
        patch.write_text(json.dumps(route, indent=1))
        await environment.upload_file(patch, PATCH)
        # goal rounds: the driver re-prompts the agent while the goal is active, so a reply without a tool call
        # no longer ends the run (the packed dsh-headless is patched to wait for the rounds)
        task = (f"{instruction}\n\nThis run continues in goal rounds. Before anything else, call create_goal with the "
                "objective \"jlpm build exits with status 0 in /app/jupyterlab-hello-anim with the extension described "
                "above\" and max_goal_rounds 200. Leave the goal active while work remains; mark it complete only after "
                "a fresh jlpm build has exited 0.")
        env = {"DSH_HOME": "/logs/agent/dsh-home", "DSH_PERMISSION_MODE": "danger-full-access",
               # RELAY_TOKEN (host env, E31-H145): the token openai_relay.py requires; read here so it stays out of job files
               "DSH_TELEMETRY_MODE": "DISABLED", "VLLM_API_KEY": os.environ.get("RELAY_TOKEN", "local")}
        await self.exec_as_agent(environment, env=env, cwd="/app", command=(
            f"mkdir -p /logs/agent/dsh-home; {PREFIX}/node_modules/.bin/dsh --profile headless --patch {PATCH} "
            f"{shlex.quote(task)} > /logs/agent/dsh.stdout 2> /logs/agent/dsh.stderr; echo $? > /logs/agent/dsh.exit"))

    def populate_context_post_run(self, context) -> None:
        # token counts come from the vLLM /metrics deltas in qbench_agent.py
        pass
