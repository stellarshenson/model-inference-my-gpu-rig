"""qbench_screenshot.py without JupyterLab in .venv, and the place where it installs generated code."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/scripts"))

import qbench_screenshot


def trial(tmp_path):
    (tmp_path / "verifier/project").mkdir(parents=True)
    (tmp_path / "verifier/project/package.json").write_text("{}")
    return tmp_path


def test_missing_jupyterlab_names_the_make_target(tmp_path, monkeypatch):
    monkeypatch.setattr(qbench_screenshot, "VENV", tmp_path / ".venv")
    result = qbench_screenshot.take(trial(tmp_path), work=tmp_path / "work")
    assert result["screenshot"] is None
    assert "make requirements" in result["screenshot_test"]
    assert not (tmp_path / ".venv").exists() and not (tmp_path / "work").exists()


def test_extension_goes_into_a_temporary_folder(tmp_path, monkeypatch):
    (tmp_path / ".venv/bin").mkdir(parents=True)
    (tmp_path / ".venv/bin/jupyter-lab").touch()
    calls = []

    def run(cmd, log, **kw):
        calls.append((list(map(str, cmd)), kw.get("env")))
        return 0

    monkeypatch.setattr(qbench_screenshot, "VENV", tmp_path / ".venv")
    monkeypatch.setattr(qbench_screenshot, "run", run)
    assert qbench_screenshot.take(trial(tmp_path), work=tmp_path / "work")["screenshot_test"] == "passed"
    install, test = calls[0][0], calls[-1]
    target = Path(install[install.index("--target") + 1])
    assert target.parent == tmp_path / "work" and not target.exists()
    assert test[0][-1] == "test"
    assert test[1]["PYTHONPATH"] == str(target)
    assert test[1]["JUPYTER_PATH"] == f"{target}/share/jupyter"
    assert test[1]["JUPYTER_CONFIG_PATH"] == f"{target}/etc/jupyter"
