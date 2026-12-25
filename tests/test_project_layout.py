"""Project layout contract tests.

Lock the directory structure and the environment rules that the README,
the Makefile, .gitignore and .claude/CLAUDE.md document.
"""
from pathlib import Path
import subprocess

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DIRECTORIES = [
    "src/gpu_inference",
    "tests",
    "notebooks",
    "data/raw",
    "data/interim",
    "data/processed",
    "data/external",
    "models",
    "docs/recipes",
    "docs/experiments",
    "reports",
    "references",
    "tmp",
    "logs",
    "configs",
]


@pytest.mark.parametrize("directory", DIRECTORIES)
def test_directory_exists(directory):
    """Every copier data-science directory exists at the project root."""
    assert (PROJECT_ROOT / directory).is_dir()


def test_models_gitkeep():
    """The models directory is tracked even while it holds no weights."""
    assert (PROJECT_ROOT / "models" / ".gitkeep").is_file()


@pytest.mark.parametrize("name", ["train.txt", "serve.txt"])
def test_requirements_pinned(name):
    """Each ML stack file is non-empty, exactly pinned and names an index."""
    path = PROJECT_ROOT / "requirements" / name
    assert path.is_file()
    text = path.read_text()
    assert text.strip()
    assert "==" in text
    assert "--index-url" in text


def test_makefile_targets_and_venv_paths():
    """The Makefile creates every ML env at the project root."""
    text = (PROJECT_ROOT / "Makefile").read_text()
    assert "train_environment:" in text
    assert "serve_environment:" in text
    assert "cpu_environment:" in text
    assert "vllm_cpu_environment:" in text
    assert "agent_environment:" in text
    assert "galata_environment:" in text
    assert "remove_extra_environment:" in text
    assert "TRAIN_VENV_PATH = $(PROJECT_DIR)/.venv-train" in text
    assert "SERVE_VENV_PATH = $(PROJECT_DIR)/.venv-serve" in text
    assert "AGENT_VENV_PATH = $(PROJECT_DIR)/.venv-agent" in text
    assert "GALATA_VENV_PATH = $(PROJECT_DIR)/.venv-galata" in text
    assert "CPU_VENV_PATH = $(PROJECT_DIR)/.venv-cpu" in text
    assert "VLLM_CPU_VENV_PATH = $(PROJECT_DIR)/.venv-vllm-cpu" in text


def test_cpu_lane_inputs_exist():
    """Each CPU target installs from an input file its lane owns."""
    text = (PROJECT_ROOT / "Makefile").read_text()
    assert "-r requirements/cpu.in" in text
    assert "src/scripts/build_vllm_cpu.sh" in text
    assert (PROJECT_ROOT / "requirements" / "cpu.in").is_file()
    script = (PROJECT_ROOT / "src" / "scripts" / "build_vllm_cpu.sh").read_text()
    assert "VLLM_TARGET_DEVICE=cpu" in script


def test_gitignore_covers_every_venv():
    """Every environment directory stays out of git."""
    text = (PROJECT_ROOT / ".gitignore").read_text()
    assert ".venv-train/" in text
    assert ".venv-serve/" in text
    assert ".venv-agent/" in text
    assert ".venv-galata/" in text
    assert ".venv-cpu/" in text
    assert ".venv-vllm-cpu/" in text


def test_readme_names_every_top_level_folder():
    """Every top-level folder in git has a row in the README section Project structure."""
    text = (PROJECT_ROOT / "README.md").read_text()
    section = text.split("\n## Project structure\n")[1].split("\n## ")[0]
    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
    ).stdout.split("\0")
    folders = {name.split("/")[0] for name in listed if "/" in name}
    assert folders
    missing = sorted(folder for folder in folders if f"\n| `{folder}/" not in section)
    assert not missing, f"folders without a row in README.md, Project structure: {missing}"


def test_claude_md_holds_environment_rules():
    """Project instructions keep the environment rules beside the layout."""
    text = (PROJECT_ROOT / ".claude" / "CLAUDE.md").read_text()
    assert "Repository layout and environments" in text
    assert "no venv lives outside the project" in text


def test_notebooks_grouped_by_category():
    """Every experiment notebook sits in a category folder named in notebooks/README.md."""
    notebooks = PROJECT_ROOT / "notebooks"
    readme = (notebooks / "README.md").read_text()
    found = sorted(notebooks.rglob("*.ipynb"))
    assert found
    for path in found:
        relative = path.relative_to(notebooks)
        assert len(relative.parts) == 2, f"{relative} is not in a category folder"
        assert relative.as_posix() in readme, f"{relative} is not named in notebooks/README.md"
