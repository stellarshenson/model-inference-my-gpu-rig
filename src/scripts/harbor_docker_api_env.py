"""Harbor environment that runs a task in a Docker container through the Docker Engine API.

Harbor's own DockerEnvironment does not work from this workstation's dev container, although the Docker daemon runs
containers normally. The Docker socket forwarded into the dev container (/run/dockersock/docker.sock) is a proxy with
three differences from a plain daemon socket:
- it returns no data after an HTTP connection upgrade, so the docker CLI prints no attach or exec output and BuildKit
  builds fail with "http2: frame too large"
- it prefixes a per-user namespace to container names, so a container is not found by the name it was created with
- bind-mount paths resolve on the daemon's filesystem, not the dev container's
This class builds the task image with the classic builder, addresses the container by ID, copies files with docker cp,
and runs commands through the exec API without an upgrade, reading the multiplexed stdout and stderr frames from the
plain response body.
Select with: harbor run --environment-import-path harbor_docker_api_env:DockerApiEnvironment
"""
import asyncio
import http.client
import json
import os
import socket
import struct
import time

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.docker.docker import _sanitize_docker_image_name
from harbor.models.environment_type import EnvironmentType
from harbor.models.trial.paths import EnvironmentPaths

SOCKET = os.environ.get("DOCKER_HOST", "unix:///var/run/docker.sock").removeprefix("unix://")
# Task containers on the default per-user bridge have internet access since 2026-12; HARBOR_DOCKER_NETWORK names an
# internal network (no internet) for offline trials, e.g. hb-e31-offline with a forwarder to the workstation (E31-H145)
NETWORK = ["--network", os.environ["HARBOR_DOCKER_NETWORK"]] if os.environ.get("HARBOR_DOCKER_NETWORK") else []


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, timeout: float):
        super().__init__("localhost", timeout=timeout)

    def connect(self):
        self.sock = self.unix_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(SOCKET)


def _api(method: str, path: str, body: dict | None = None) -> bytes:
    conn = _UnixConnection(timeout=60)
    try:
        conn.request(method, path, body=None if body is None else json.dumps(body),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = resp.read()
    finally:
        conn.close()
    if resp.status >= 400:
        raise RuntimeError(f"Docker API {method} {path} returned {resp.status}: {data[:500]!r}")
    return data


def _demux(raw: bytes) -> tuple[str, str]:
    """Split a non-TTY exec stream: each frame is [stream id, 0, 0, 0, uint32 big-endian size] + payload."""
    out, err, i = bytearray(), bytearray(), 0
    while i + 8 <= len(raw):
        size = struct.unpack(">I", raw[i + 4:i + 8])[0]
        (err if raw[i] == 2 else out).extend(raw[i + 8:i + 8 + size])
        i += 8 + size
    return out.decode(errors="replace"), err.decode(errors="replace")


class DockerApiEnvironment(BaseEnvironment):
    _id: str | None = None

    @staticmethod
    def type() -> EnvironmentType:
        return EnvironmentType.DOCKER

    @property
    def is_mounted(self) -> bool:
        # Harbor then copies /logs/agent, /logs/verifier and /logs/artifacts out with download_dir
        return False

    @property
    def supports_gpus(self) -> bool:
        return False

    @property
    def can_disable_internet(self) -> bool:
        return False

    def _validate_definition(self):
        if not (self.environment_dir / "Dockerfile").is_file():
            raise FileNotFoundError(f"{self.environment_dir / 'Dockerfile'} not found")

    async def _docker(self, *args: str, check: bool = True) -> str:
        proc = await asyncio.create_subprocess_exec("docker", *args, env={**os.environ, "DOCKER_BUILDKIT": "0"},
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = (b.decode(errors="replace") for b in await proc.communicate())
        if check and proc.returncode:
            raise RuntimeError(f"docker {' '.join(args)} failed with {proc.returncode}: {(out + err)[-2000:]}")
        return out

    async def start(self, force_build: bool) -> None:
        image = _sanitize_docker_image_name(f"hb__{self.environment_name}")
        # The classic builder reuses its layer cache, so building on every trial costs seconds after the first
        await self._docker("build", "-t", image, str(self.environment_dir))
        # the proxy reserves names that match its platform containers (jupyterlab-*), so every trial name gets a prefix
        self._id = (await self._docker(
            "run", "-d", "--name", "hb-" + _sanitize_docker_image_name(self.session_id), *NETWORK, "--cpus", str(self.task_env_config.cpus),
            "--memory", f"{self.task_env_config.memory_mb}m", image, "sh", "-c", "sleep infinity")).strip()
        dirs = f"{EnvironmentPaths.agent_dir} {EnvironmentPaths.verifier_dir} {EnvironmentPaths.artifacts_dir}"
        await self.exec(f"mkdir -p {dirs} && chmod 777 {dirs}", user="root")

    async def stop(self, delete: bool):
        # The image is kept so the next trial's build is a cache hit
        if self._id:
            await self._docker("rm", "-f", self._id, check=False)

    async def upload_file(self, source_path, target_path: str):
        await self.exec(f"mkdir -p \"$(dirname '{target_path}')\"", user="root")
        await self._docker("cp", str(source_path), f"{self._id}:{target_path}")

    async def upload_dir(self, source_dir, target_dir: str):
        await self.exec(f"mkdir -p '{target_dir}'", user="root")
        await self._docker("cp", f"{source_dir}/.", f"{self._id}:{target_dir}")

    async def download_file(self, source_path: str, target_path):
        os.makedirs(os.path.dirname(str(target_path)) or ".", exist_ok=True)
        await self._docker("cp", f"{self._id}:{source_path}", str(target_path))

    async def download_dir(self, source_dir: str, target_dir):
        os.makedirs(str(target_dir), exist_ok=True)
        await self._docker("cp", f"{self._id}:{source_dir}/.", str(target_dir))

    async def exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None,
                   timeout_sec: int | None = None, user: str | int | None = None) -> ExecResult:
        spec = {"AttachStdout": True, "AttachStderr": True, "Cmd": ["bash", "-c", command],
                "Env": [f"{k}={v}" for k, v in (self._merge_env(env) or {}).items()]}
        if cwd:
            spec["WorkingDir"] = cwd
        user = self._resolve_user(user)
        if user is not None:
            spec["User"] = str(user)
        return await asyncio.to_thread(self._exec_blocking, spec, timeout_sec)

    def _exec_blocking(self, spec: dict, timeout_sec: int | None) -> ExecResult:
        exec_id = json.loads(_api("POST", f"/containers/{self._id}/exec", spec))["Id"]
        deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
        conn, raw = _UnixConnection(timeout=60), bytearray()
        try:
            conn.request("POST", f"/exec/{exec_id}/start", body=json.dumps({"Detach": False, "Tty": False}),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            while True:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError
                conn.unix_sock.settimeout(remaining)
                chunk = resp.read1(65536)
                if not chunk:
                    break
                raw += chunk
        except TimeoutError:
            # Same behaviour as Harbor's DockerEnvironment; the process keeps running in the container
            raise RuntimeError(f"Command timed out after {timeout_sec} seconds")
        finally:
            conn.close()
        info = json.loads(_api("GET", f"/exec/{exec_id}/json"))
        while info["Running"]:
            time.sleep(0.05)
            info = json.loads(_api("GET", f"/exec/{exec_id}/json"))
        stdout, stderr = _demux(bytes(raw))
        return ExecResult(stdout=stdout, stderr=stderr, return_code=info["ExitCode"])
