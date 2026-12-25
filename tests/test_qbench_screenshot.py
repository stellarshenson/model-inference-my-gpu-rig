"""qbench_screenshot.py without its environment .venv-galata."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/scripts"))

import qbench_screenshot


def test_missing_environment_names_the_make_target(tmp_path, monkeypatch):
    (tmp_path / "verifier/project").mkdir(parents=True)
    (tmp_path / "verifier/project/package.json").write_text("{}")
    monkeypatch.setattr(qbench_screenshot, "VENV", tmp_path / ".venv-galata")
    result = qbench_screenshot.take(tmp_path, work=tmp_path / "work")
    assert result["screenshot"] is None
    assert "make galata_environment" in result["screenshot_test"]
    assert not (tmp_path / ".venv-galata").exists() and not (tmp_path / "work").exists()
