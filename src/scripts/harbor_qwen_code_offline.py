"""Harbor's Qwen Code agent installed without internet access (E30 agent benchmark, second harness arm).

Harbor's own install fetches curl through apt, nvm from GitHub, node from nodejs.org and Qwen Code from npmjs; the task
container reaches none of them. The package has no dependencies and needs node 22, which the task image already has, so
the tarball packed on the host (`npm pack @qwen-code/qwen-code@0.23.3` into tmp/agent-bench/qwen-code/) is copied in and
installed offline. `run` sources `~/.nvm/nvm.sh`, so an empty one is created.
Select with: harbor run --agent-import-path harbor_qwen_code_offline:OfflineQwenCode
"""
from pathlib import Path

from harbor.agents.installed.qwen_code import QwenCode

TARBALL = Path(__file__).resolve().parents[2] / "tmp/agent-bench/qwen-code/qwen-code-qwen-code-0.23.3.tgz"


class OfflineQwenCode(QwenCode):
    async def install(self, environment) -> None:
        await environment.upload_file(TARBALL, "/tmp/qwen-code.tgz")
        await self.exec_as_root(environment, command="npm install -g --offline --no-audit --no-fund /tmp/qwen-code.tgz")
        await self.exec_as_agent(environment, command="mkdir -p ~/.nvm && touch ~/.nvm/nvm.sh && qwen --version")
