"""Tests of bin/my-gpu-skill, the indexer and finder of the my-gpu skill.

Every test runs the command with sys.executable through subprocess against the
repository's .claude/skills/my-gpu, or against a copy of it in a temporary folder.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SKILL = PROJECT_ROOT / ".claude" / "skills" / "my-gpu"
COMMAND = SKILL / "bin" / "my-gpu-skill"
RECIPES = PROJECT_ROOT / "docs" / "recipes" / "models"
SKIPPED = shutil.ignore_patterns(".ipynb_checkpoints", "@archive")

# Model-selection asks that name a purpose and no model, each from one line of the
# 'Choose a ...' sections of SKILL.md, with the recipe that line links.
PURPOSE_ASKS = [
    # language: "Claude Code on a local model - Qwen3.8-Flash-Next ... the one measured launcher"
    ("Claude Code local model launcher", "qwen38-flash-next"),
    # language: "Agent harness - DeepSeek V4.1 Flash-1017; ... 262,144 context, one lane"
    ("agent harness long context single lane", "deepseek-v41-flash-1017"),
    # language: "Many users, steady per-request speed - Qwen 4 35B-A3B FP8"
    ("many users steady per-request speed", "qwen4-35b-a3b"),
    # language: "Verbatim-copy output - Qwen2.5-7B-Instruct target, Qwen2.5-0.5B Q8_0 draft"
    ("verbatim copy output draft model", "qwen25-7b-instruct"),
    # language: "MoE on one card - gpt-oss-120b"
    ("MoE model one card", "gpt-oss-120b"),
    # language: "Mistral-Large-Instruct-2407 (123B dense) - beyond one card: ... PRO 6000 + PRO 4000"
    ("dense model larger than one card split across two cards", "mistral-large-instruct-2407"),
    # language: "Encoder throughput - mmBERT-base, 748,662 tok/s"
    ("encoder throughput", "mmbert-base"),
    # language: "mDeBERTa-v3-base-mnli-xnli (280M NLI) - batched pairs"
    ("NLI batched pairs", "mdeberta-v3-base-mnli-xnli"),
    # decision: "General typed decisions, fastest and fine-tunable - Jev-Style 2B v4"
    ("typed decisions fastest fine-tunable calibrated probabilities", "jev-style-2b-decision-v4"),
    # decision: "Hallucination detection specialist - jevstyle-sharp fine-tuned on the groundrails corpora"
    ("hallucination detection specialist", "jev-style-2b-hallucination-finetune"),
    # decision: "Hallucination checks, CPU only, smallest working build - jevstyle-sharp ... Setups 6 to 9"
    ("hallucination checks CPU only smallest build", "jev-style-2b-hallucination-finetune"),
    # decision: "Calibration and thresholds - fit one temperature per question type"
    ("calibration thresholds temperature per question type", "jev-style-2b-decision-v4"),
    # voice: "Batch transcription - NVIDIA Nemotron 3.5 Transcribe 30B-A4B"
    ("batch transcription recorded audio", "nemotron-35-transcribe-30b-a4b"),
    # Natural-language asks with function words, written by the verifier from the same
    # chooser lines (tmp/workflows/skill-index-1216/verify2.md check 15).
    ("mixture of experts model that runs on a single card", "gpt-oss-120b"),
    ("many concurrent users with steady speed per request", "qwen4-35b-a3b"),
    ("transcribe long audio recordings in batch", "nemotron-35-transcribe-30b-a4b"),
    ("agent harness for an unattended coding task", "deepseek-v41-flash-1017"),
    ("agent harness", "deepseek-v41-flash-1017"),
    ("calibrated yes or no decision with probabilities that I can fine-tune", "jev-style-2b-decision-v4"),
    ("check answers for hallucination on a CPU without a GPU", "jev-style-2b-hallucination-finetune"),
]

# Asks holding a hyphenated word, each with the same ask written with a space and the recipes
# its chooser line links (docs/defects.md DEF-TOOL-16-HYPHEN).
HYPHEN_ASKS = [
    # language: "Verbatim-copy output - Qwen2.5-7B-Instruct target, Qwen2.5-0.5B Q8_0 draft"
    # (tmp/workflows/skill-index-1216/verify3.md check 11, ask 2)
    ("a draft model for copy-heavy edits that repeat the input word for word",
     "a draft model for copy heavy edits that repeat the input word for word",
     {"qwen25-7b-instruct", "qwen25-05b-instruct"}),
    # decision: "General typed decisions, fastest and fine-tunable - Jev-Style 2B v4"
    ("a fine-tunable model for fast typed decisions",
     "a fine tunable model for fast typed decisions",
     {"jev-style-2b-decision-v4"}),
]


def run(*args):
    """The command's completed process; exit code, stdout and stderr as text."""
    return subprocess.run([sys.executable, str(COMMAND), *args],
                          capture_output=True, text=True, timeout=120)


def find_paths(words, folder=SKILL):
    """The paths of the find matches, best first."""
    result = run("find", *words, "-C", str(folder), "--json")
    assert result.returncode in (0, 1), result.stderr
    return [match["path"] for match in json.loads(result.stdout)["matches"]]


def model_name(recipe):
    """The recipe's model name: its first '# ' heading without ' on this rig'."""
    heading = next(line[2:] for line in recipe.read_text(encoding="utf-8").splitlines()
                   if line.startswith("# "))
    return heading.removesuffix(" on this rig").strip()


@pytest.fixture
def skill_copy(tmp_path):
    """A copy of the skill folder, .ipynb_checkpoints and @archive left out."""
    folder = tmp_path / "my-gpu"
    shutil.copytree(SKILL, folder, ignore=SKIPPED)
    return folder


def test_find_exit_0_on_match():
    result = run("find", "DeepSeek")
    assert result.returncode == 0, result.stderr
    assert "[page]" in result.stdout


def test_find_exit_1_on_no_match():
    result = run("find", "qqqqzzzzxxxxjjjj")
    assert result.returncode == 1
    assert result.stdout == ""


@pytest.mark.parametrize("args", [
    ["find"],
    ["find", "DeepSeek", "--limit", "0"],
    ["find", "!!"],
    ["find", "DeepSeek", "-C", "/nonexistent/my-gpu"],
    ["search", "DeepSeek"],
    [],
])
def test_usage_error_exits_2(args):
    assert run(*args).returncode == 2


def test_find_exit_2_when_the_folder_has_no_index(tmp_path):
    assert run("find", "DeepSeek", "-C", str(tmp_path)).returncode == 2


def test_find_json_shape():
    result = run("find", "speculative", "decoding", "--json")
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["query"] == ["speculative", "decoding"]
    assert 1 <= len(data["matches"]) <= 10
    for match in data["matches"]:
        assert set(match) == {"name", "description", "kind", "path", "lines"}
        assert match["kind"] in {"skill", "page"}
        assert not Path(match["path"]).is_absolute()
        assert (SKILL / match["path"]).is_file()
        assert len(match["lines"]) <= 3
        for line in match["lines"]:
            assert set(line) == {"line", "text"}
            assert isinstance(line["line"], int) and line["line"] >= 1


def test_find_limit():
    data = json.loads(run("find", "model", "--json", "--limit", "3").stdout)
    assert len(data["matches"]) == 3


def test_index_check_passes_on_the_committed_index():
    result = run("index", "--check")
    assert result.returncode == 0, result.stdout


def test_index_writes_one_entry_per_md_file_and_reruns_byte_identical(skill_copy):
    checkpoint = skill_copy / "references" / ".ipynb_checkpoints" / "old-checkpoint.md"
    checkpoint.parent.mkdir()
    checkpoint.write_text("# old\n", encoding="utf-8")
    assert run("index", "-C", str(skill_copy)).returncode == 0
    index = skill_copy / "references" / "index.json"
    first = index.read_bytes()
    assert run("index", "-C", str(skill_copy)).returncode == 0
    assert index.read_bytes() == first
    assert first.endswith(b"\n")
    entries = json.loads(first)["entries"]
    expected = sorted(path.relative_to(skill_copy).as_posix() for path in skill_copy.rglob("*.md")
                      if ".ipynb_checkpoints" not in path.parts)
    assert [entry["path"] for entry in entries] == expected
    for entry in entries:
        assert list(entry) == ["kind", "name", "description", "path"]
        assert entry["kind"] == ("skill" if entry["path"] == "SKILL.md" else "page")
        assert entry["name"]
    skill = next(entry for entry in entries if entry["kind"] == "skill")
    assert skill["name"] == "my-gpu"


def test_index_check_fails_on_a_stale_index(skill_copy):
    assert run("index", "-C", str(skill_copy)).returncode == 0
    assert run("index", "--check", "-C", str(skill_copy)).returncode == 0
    (skill_copy / "references" / "new-page.md").write_text(
        "---\nname: new-page\ndescription: \"Use when testing the index\"\n---\n\n# New page\n",
        encoding="utf-8")
    result = run("index", "--check", "-C", str(skill_copy))
    assert result.returncode == 1
    assert "references/new-page.md" in result.stdout


@pytest.mark.parametrize("recipe", sorted(RECIPES.glob("*.md")), ids=lambda path: path.stem)
def test_find_model_returns_its_recipe_in_the_top_3(recipe):
    """FIND-MODEL: the recipe's model name finds that recipe in the top 3."""
    paths = find_paths(model_name(recipe).split())
    assert f"references/recipes/models/{recipe.name}" in paths[:3], paths[:3]


@pytest.mark.parametrize("ask, recipe", PURPOSE_ASKS, ids=[ask for ask, _ in PURPOSE_ASKS])
def test_find_purpose_returns_the_chosen_recipe_in_the_first_3(ask, recipe):
    """FIND-PURPOSE: a purpose with no model name finds the recipe the chooser names."""
    paths = find_paths(ask.split())
    assert f"references/recipes/models/{recipe}.md" in paths[:3], paths[:3]


def test_find_purpose_asks_name_no_model():
    names = [model_name(path).lower() for path in RECIPES.glob("*.md")]
    for ask, _ in PURPOSE_ASKS:
        assert not any(name in ask.lower() for name in names), ask


@pytest.mark.parametrize("hyphenated, spaced, recipes", HYPHEN_ASKS, ids=[ask for ask, _, _ in HYPHEN_ASKS])
def test_find_hyphenated_word_ranks_like_its_parts(hyphenated, spaced, recipes):
    """A hyphenated word is searched as its parts: the ask gives the top 3 of the ask written
    with a space, and that top 3 holds a recipe the chooser names."""
    top = find_paths(hyphenated.split())[:3]
    assert top == find_paths(spaced.split())[:3]
    assert any(f"references/recipes/models/{recipe}.md" in top for recipe in recipes), top


@pytest.mark.parametrize("ask", [ask for ask, _ in PURPOSE_ASKS])
def test_find_function_words_ending_in_s_leave_the_top_3_unchanged(ask):
    """'does' and 'this' are dropped as function words before the plural s is removed, so
    they are not searched as 'doe' and 'thi'."""
    assert find_paths((ask + " does this").split())[:3] == find_paths(ask.split())[:3]


@pytest.mark.parametrize("words", [["a", "4"], ["24"]], ids=["a 4", "24"])
def test_find_refuses_a_search_with_no_word_of_3_or_more_characters(words):
    result = run("find", *words)
    assert result.returncode == 2
    assert "no searchable word of 3 or more characters" in result.stderr


def test_find_benchmark_ask_with_a_unit_returns_the_benchmarks_page_first():
    paths = find_paths("benchmark tok/s per card".split())
    assert paths[0] == "references/benchmarks.md", paths[:3]
    assert not any("[paper digest]" in path for path in paths[:3]), paths[:3]


def test_find_words_under_3_characters_are_not_searched():
    """'24' and 'GB' are dropped, so the ask ranks like its longer words alone."""
    assert find_paths("MoE model 24 GB card".split()) == find_paths("MoE model card".split())


def test_find_benchmark_ask_returns_the_benchmarks_page():
    paths = find_paths("tokens per second benchmark table single stream".split())
    assert "references/benchmarks.md" in paths[:3], paths[:3]


@pytest.mark.parametrize("doc", [SKILL / "SKILL.md", PROJECT_ROOT / ".claude" / "commands" / "export-as-skill.md"],
                         ids=lambda path: path.name)
def test_documented_commands_run_through_python3(doc):
    """A copy on a share that keeps no execute bit runs the command only through python3."""
    commands = re.findall(r"`([^`]*bin/my-gpu-skill [^`]*)`", doc.read_text(encoding="utf-8"))
    assert commands
    assert all(command.startswith("python3 bin/my-gpu-skill ") for command in commands), commands


def test_index_entries_have_a_description_and_no_paper_digest_is_in_the_skill():
    """INDEX-DESCRIPTIONS: every index entry has a non-empty description, and the skill
    folder carries no paper digest file."""
    entries = json.loads((SKILL / "references" / "index.json").read_text(encoding="utf-8"))["entries"]
    assert all(entry.get("description", "").strip() for entry in entries), [
        entry["path"] for entry in entries if not entry.get("description", "").strip()]
    assert not [path for path in SKILL.rglob("*") if path.is_file() and "[paper digest]" in path.name]
