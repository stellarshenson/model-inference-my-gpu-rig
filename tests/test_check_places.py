"""check_places.py of the research-model skill, run on a small project in tmp_path."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1] / ".claude/skills/research-model/scripts/check_places.py"
)
RECIPE = "docs/recipes/models/nano.md"
LEDGER = "docs/experiments/nano-experiments.md"
FILES = {
    RECIPE: '---\nname: nano\ndescription: "Use when serving Nano"\n---\n\n# Nano 5 on this rig\n\n'
    "`src/scripts/bench.py`, `.venv-eng/bin/x`, `vendor/engine-1/bin`, `$PWD/models/a--nano`\n"
    "`.venv-shared`, `vendor/engine-1/build/lib`, archive `/mnt/nas-shared/models/a--nano`\n",
    "docs/recipes/models/other.md": "`.venv-shared/bin/x`\n",
    "docs/recipes/README.md": "- [Nano](models/nano.md)\n",
    LEDGER: "# Nano 5\n",
    "src/scripts/bench.py": "",
    "notebooks/README.md": "- `speed/01-kj-a.ipynb`\n",
    "notebooks/speed/01-kj-a.ipynb": "{}",
    "README.md": "# P\n\n## Project structure\n\n| Folder | In git |\n|---|---|\n"
    + "".join(
        f"| `{name}/` | - |\n"
        for name in ("docs", "src", "notebooks", "models", "vendor", "build", "tests", "reports")
    )
    + "| `tmp/workflows/<campaign>/` | - |\n| `bin/`, `.venv-eng/` | - |\n| `.venv-shared/` | - |\n"
    "\n## Other\n\n| `stray/` | - |\n",
    "Makefile": "eng_environment:\nshared_environment:\n",
    ".gitignore": "/tmp/\n/models/\n/vendor/\n/build/\n.venv*/\nvenv/\n/bin/\n*.log\n",
    ".venv-eng/pyvenv.cfg": "",
    ".venv-shared/pyvenv.cfg": "",
    "vendor/engine-1/bin": "",
    "models/a--nano/w.bin": "",
    "tmp/workflows/nano-1/brief.md": "",
    "tmp/workflows/nano-1/created.md": "# Created\n\n- `.venv-eng/` - vLLM pin differs from `.venv-shared` - 2026-12-25 - 9 GB\n",
    # stand-in for the real CLI: the words BROKEN and OPEN in the document select the bad answers
    "bin/hypothesis-tools": "#!/bin/sh\nfor f; do :; done\n"
    'if [ "$1" = check ]; then ! grep BROKEN "$f"; exit; fi\n'
    'if grep -q OPEN "$f"; then echo \'[{"id": "E01-H1"}]\'; else echo "[]"; fi\n',
}


def write(root, path, text):
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(text)


@pytest.fixture
def project(tmp_path):
    for path, text in FILES.items():
        write(tmp_path, path, text)
    (tmp_path / "bin/hypothesis-tools").chmod(0o755)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    return tmp_path


def check(project, *options, campaign="nano-1"):
    env = {**os.environ, "PATH": f"{project / 'bin'}:{os.environ['PATH']}"}
    return subprocess.run(
        [sys.executable, SCRIPT, campaign, "nano", *options],
        check=False,
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
    )


def close(project):
    for path in ("tmp/workflows/nano-1", "models/a--nano", ".venv-eng", "vendor/engine-1"):
        shutil.rmtree(project / path)


def test_good_project_and_removal_list(project):
    done = check(project)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "FAIL" not in done.stdout and "WARN" not in done.stdout
    removal = done.stdout.split("Removal list")[1]
    for command in (
        "make remove_extra_environment ENV=eng",
        "trash-put models/a--nano",
        "trash-put vendor/engine-1",
    ):
        assert command in removal
    assert removal.rstrip().endswith("trash-put tmp/workflows/nano-1")
    assert "stays  .venv-shared  also used by other" in removal


def test_closed_project(project):
    close(project)
    done = check(project, "--closed")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Removal list" not in done.stdout and "WARN" not in done.stdout
    assert "NOTE  record tmp/workflows/nano-1/created.md: the folder is removed" in done.stdout


def test_record_of_the_campaign(project):
    record = "tmp/workflows/nano-1/created.md"
    write(project, "vendor/loser-2/x", "")
    write(project, "build/lost/x", "")
    write(
        project,
        "tmp/workflows/nano-1/created.md",
        FILES[record] + "- `vendor/loser-2` - `build/lost` - d - 1 GB\n",
    )
    done = check(project)
    assert done.returncode == 0, done.stdout
    assert "trash-put vendor/loser-2\n" in done.stdout
    assert (
        "trash-put build/lost  no recipe names it" in done.stdout
    )  # a path in the reason is not a product
    done = check(project, "--closed")
    assert (
        done.returncode == 1
        and "models/a--nano, vendor/engine-1, vendor/loser-2, tmp" in done.stdout
    )
    write(project, "docs/recipes/models/other.md", "`.venv-shared` `vendor/loser-2`\n")
    assert "stays  vendor/loser-2  also used by other" in check(project).stdout
    assert "vendor/engine-1, tmp/workflows/nano-1 →" in check(project, "--closed").stdout
    (project / record).unlink()
    done = check(project)
    assert done.returncode == 0 and f"WARN  record {record}: missing →" in done.stdout


def test_environment_must_be_recorded_somewhere(project):
    write(project, ".venv-new/pyvenv.cfg", "")
    write(project, "Makefile", FILES["Makefile"] + "new_environment:\n")
    line = "FAIL  .venv-<name> in no created.md, recipe or README.md row: .venv-new →"
    done = check(project)
    assert done.returncode == 1 and line in done.stdout, done.stdout
    write(project, "tmp/workflows/other-1/created.md", "- `.venv-new` - pin - 2026-12-25 - 1 GB\n")
    done = check(project)
    assert done.returncode == 0, done.stdout


def test_products_of_no_recipe_are_shown(project):
    write(project, "models/b--cand/w.bin", "")
    write(project, "vendor/loser-2/x", "")
    write(project, "build/lib/x", "")  # the recipe names only vendor/engine-1/build/lib
    write(project, ".venv-lose/pyvenv.cfg", "")
    write(project, "Makefile", FILES["Makefile"] + "lose_environment:\n")
    row = "| `.venv-shared/` | - |\n"
    write(project, "README.md", FILES["README.md"].replace(row, row + "| `.venv-lose/` | - |\n"))
    line = "WARN  products that no recipe names: .venv-lose, build/lib, models/b--cand, vendor/loser-2"
    done = check(project)
    assert done.returncode == 0 and line in done.stdout, done.stdout
    assert "trash-put models/b--cand  no recipe names it" in done.stdout
    close(project)
    assert line in check(project, "--closed").stdout


def test_build_of_two_recipes_goes_in_both_modes(project):
    write(project, "docs/recipes/models/other.md", "`.venv-shared` `models/a--nano`\n")
    assert "trash-put models/a--nano  also used by other" in check(project).stdout
    done = check(project, "--closed")
    assert "models/a--nano" in done.stdout and ".venv-shared" not in done.stdout
    close(project)
    assert check(project, "--closed").returncode == 0


@pytest.mark.parametrize(
    "path, text, line",
    [
        (RECIPE, "# Nano 5 on this rig\n", f"FAIL  recipe {RECIPE}"),
        ("docs/recipes/README.md", "", "FAIL  recipe index"),
        (LEDGER, "# Another model\n", "FAIL  hypothesis document"),
        (LEDGER, "nanotechnology\n", "FAIL  hypothesis document"),
        (LEDGER, "Nano 5 BROKEN\n", "FAIL  hypothesis-tools check"),
        (LEDGER, "Nano 5 OPEN\n", f"FAIL  verdicts in {LEDGER}: E01-H1"),
        (LEDGER, "Nano 5 tmp/workflows/nano-1/a.csv\n", "FAIL  paths of tmp/workflows/nano-1"),
        ("src/scripts/new.py", "# tmp/workflows/nano-1\n", "FAIL  paths of tmp/workflows/nano-1"),
        ("tests/test_new.py", "# tmp/workflows/nano-1\n", "FAIL  paths of tmp/workflows/nano-1"),
        (
            "reports/research/nano/01.md",
            "tmp/workflows/nano-1.\n",
            "FAIL  paths of tmp/workflows/nano-1",
        ),
        (RECIPE, FILES[RECIPE] + "`../../../src/scripts/gone.py`", "src/scripts/gone.py"),
        (RECIPE, FILES[RECIPE] + "`tests/gone.py`", "tests/gone.py"),
        ("Makefile", "shared_environment:\n", "FAIL  Make target of each .venv-<name>: .venv-eng"),
        (".venv-hand/pyvenv.cfg", "", "FAIL  Make target of each .venv-<name>: .venv-hand"),
        ("tmp/workflows/nano-1/env/pyvenv.cfg", "", "FAIL  environments"),
        ("vendor/engine-1/.venv/pyvenv.cfg", "", "FAIL  environments"),
        ("vendor/engine-1/a/b/.venv/pyvenv.cfg", "", "FAIL  environments"),
        ("notebooks/02-kj-b.ipynb", "{}", "FAIL  notebooks"),
        ("notebooks/speed/02-kj-b.ipynb", "{}", "FAIL  notebooks"),
        ("vendor/loser-2/.venv/pyvenv.cfg", "", "named by the recipe: vendor/loser-2/.venv →"),
        ("stray.txt", "", "without a row in README.md: stray.txt →"),
        ("llama.log", "", "without a row in README.md: llama.log →"),
        ("venv/pyvenv.cfg", "", "without a row in README.md: venv/ →"),
        ("stray/a.txt", "", "without a row in README.md: stray/ →"),
        ("README.md", "", "without a row in README.md: bin/, docs/"),
        ("tmp/workflows/nano-1/created.md", "vendor/x, 1 GB\n", "created.md: vendor/x, 1 GB →"),
    ],
)
def test_each_fault_fails(project, path, text, line):
    write(project, path, text)
    done = check(project)
    assert done.returncode == 1, done.stdout + done.stderr
    assert line in done.stdout


def test_missing_documents_fail(project):
    (project / RECIPE).unlink()
    (project / LEDGER).unlink()
    done = check(project)
    assert done.returncode == 1
    assert f"FAIL  recipe {RECIPE}" in done.stdout
    assert f"FAIL  hypothesis document {LEDGER}: missing" in done.stdout


def test_family_document(project):
    (project / LEDGER).rename(project / "docs/experiments/family.md")
    assert check(project, "--family-doc", "docs/experiments/family.md").returncode == 0


def test_warnings_do_not_fail(project):
    write(project, "docs/log.md", "tmp/workflows/nano-1/a.csv\n")
    write(project, "docs/other.md", "tmp/workflows/nano-1-old\n")
    done = check(project)
    assert done.returncode == 0, done.stdout
    assert "in other documents: docs/log.md →" in done.stdout


def test_closed_fails_while_products_remain(project):
    text = FILES[RECIPE].replace("/mnt/nas-shared", "nas") + "`build/lib/x` `tmp/agent-bench/k`"
    write(project, RECIPE, text)
    write(project, "build/lib/x", "")
    write(project, "tmp/agent-bench/k", "")
    done = check(project, "--closed")
    assert done.returncode == 1
    for line in (
        "FAIL  removal of the campaign products: .venv-eng, build/lib, models/a--nano, tmp/agent-bench",
        "vendor/engine-1, tmp/workflows/nano-1 → run",
        "FAIL  path of the archived build",
    ):
        assert line in done.stdout


def test_environment_in_tmp(project):
    write(project, "tmp/kit/.venv/pyvenv.cfg", "")
    (project / "tmp/link").symlink_to(project / ".venv-eng")
    (project / "vendor/link").symlink_to(project / ".venv-eng")
    write(project, "docs/recipes/models/other.md", "`.venv-shared` `vendor/link`\n")
    done = check(project)
    assert done.returncode == 0, done.stdout
    assert "WARN  other environments in tmp/: tmp/kit/.venv →" in done.stdout
    write(project, RECIPE, FILES[RECIPE] + "`tmp/kit/.venv/bin/python`")
    done = check(project)
    assert done.returncode == 1 and "named by the recipe: tmp/kit/.venv →" in done.stdout


def test_closed_shows_a_name_that_can_be_wrong(project):
    close(project)
    write(project, "tmp/workflows/nano-1/brief.md", "")
    done = check(project, "--closed", campaign="nano-9")
    assert done.returncode == 0, done.stdout
    assert "WARN  campaign name nano-9: no folder tmp/workflows/nano-9 →" in done.stdout


@pytest.mark.parametrize("campaign", ["", ".", "..", "../x", "a/b"])
def test_campaign_must_be_a_plain_name(project, campaign):
    assert check(project, campaign=campaign).returncode == 2
