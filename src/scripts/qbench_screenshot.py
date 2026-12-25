"""Galata screenshot of the JupyterLab extension an E30 agent trial built (spec: docs/experiments/e30-agentic-codegen-benchmark-spec.md).

Installs the trial's verifier project copy into a temporary folder in tmp/agent-bench/galata, never into .venv, and removes the
folder after the run (hatch-jupyter-builder skips the npm build when the prebuilt labextension/static/style.js exists). JupyterLab 4.6
of .venv finds the copy through JUPYTER_PATH, JUPYTER_CONFIG_PATH and PYTHONPATH. Runs the Galata test in codegen_task/galata and writes
<trial>/screenshot.png. The test runs hello-anim:open, waits 6 s and captures the page; it fails when the command is
missing or the page logs a console error, and the screenshot is taken either way.
The workstation runs inside JupyterHub: the test server gets private Jupyter config, data and runtime directories and
no JUPYTER*/JPY_* variables, so neither ~/.jupyter/jupyter_lab_config.py nor the hub credentials reach it.
Usage: python src/scripts/qbench_screenshot.py <harbor trial dir> [--port 8890]
"""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = Path(__file__).resolve().parent / "codegen_task/galata"
VENV = ROOT / ".venv"
MISSING = f"{VENV} has no JupyterLab: run make create_environment, then make requirements"


def run(cmd, log, **kw):
    log.write(f"$ {' '.join(map(str, cmd))}\n")
    log.flush()
    return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, **kw).returncode


def take(trial_dir, port="8890", work=ROOT / "tmp/agent-bench/galata"):
    # absolute paths: Playwright runs with the tests directory as its working directory
    trial_dir, work = Path(trial_dir).resolve(), Path(work).resolve()
    project = trial_dir / "verifier/project"
    if not (project / "package.json").is_file():
        return {"screenshot": None, "screenshot_test": "no project copy"}
    if not (VENV / "bin/jupyter-lab").exists():
        return {"screenshot": None, "screenshot_test": MISSING}
    tests, shot = work / "tests-run", trial_dir / "screenshot.png"
    work.mkdir(parents=True, exist_ok=True)
    with open(trial_dir / "screenshot.log", "w") as log, tempfile.TemporaryDirectory(prefix="extension-", dir=work) as extension:
        # --no-deps: a dependency in this folder would hide the version in .venv; the task is an extension without a server part
        if run(["uv", "pip", "install", "--python", VENV / "bin/python", "--no-cache", "--no-deps",
                "--target", extension, project], log):
            return {"screenshot": None, "screenshot_test": "extension install failed"}
        shutil.copytree(SOURCES, tests, dirs_exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("JUPYTER", "JPY_"))}
        for name in ("CONFIG", "DATA", "RUNTIME"):
            env[f"JUPYTER_{name}_DIR"] = str(work / f"jupyter-{name.lower()}")
        env.update(JUPYTER_PATH=f"{extension}/share/jupyter", JUPYTER_CONFIG_PATH=f"{extension}/etc/jupyter", PYTHONPATH=extension,
                   PATH=f"{VENV / 'bin'}:{env['PATH']}", JUPYTER_TEST_PORT=str(port), BENCH_SCREENSHOT=str(shot),
                   BENCH_TEST_RESULTS=str(trial_dir / "screenshot-test-results"))
        shot.unlink(missing_ok=True)
        if not (tests / "node_modules/@jupyterlab/galata").is_dir():
            run(["jlpm", "install"], log, cwd=tests, env=env)
            run(["jlpm", "playwright", "install", "chromium"], log, cwd=tests, env=env)
        rc = run(["jlpm", "playwright", "test"], log, cwd=tests, env=env)
    return {"screenshot": str(shot) if shot.is_file() else None, "screenshot_test": "passed" if rc == 0 else "failed"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("trial_dir")
    ap.add_argument("--port", default="8890")
    a = ap.parse_args()
    result = take(a.trial_dir, a.port)
    print(json.dumps(result))
    if result["screenshot_test"] == MISSING:
        sys.exit(MISSING)
