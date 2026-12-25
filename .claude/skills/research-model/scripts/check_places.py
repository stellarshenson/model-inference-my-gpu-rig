"""Check that every product of a campaign is in its place. Run it from the project root.

It changes nothing. Exit code 1 means at least one FAIL. The places are in README.md,
section "Project structure"; the close is in references/benchmarking-plan.md, stage 11.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

# root entries that need no row in README.md; .git is a file in a worktree
ROOT_FILES = {
    *("README.md", "Makefile", "pyproject.toml", "uv.lock", "LICENSE", ".gitignore"),
    *(".copier-answers.yml", ".env", ".coverage", ".git", ".ipynb_checkpoints"),
}
failed = False


def report(name, bad, action, level="FAIL"):
    global failed
    failed |= bool(bad) and level == "FAIL"
    print(f"{level}  {name}: {', '.join(bad)} → {action}" if bad else f"PASS  {name}")


def run(*command):
    try:
        done = subprocess.run(command, check=False, capture_output=True, text=True)
    except FileNotFoundError:
        return 127, f"{command[0]} is not installed"
    return done.returncode, done.stdout or done.stderr


def named(text, folder, rest=r"\w[\w@.+-]*"):
    """Paths below a root folder that a text names; a path like vendor/x/build/y is not in build/."""
    root = re.escape(str(Path.cwd()))
    found = re.findall(rf"(?<![\w/.-])(?:\$PWD/|{root}/|(?:\.\.?/)+)?({folder}/{rest})", text)
    return {path.rstrip(".") for path in found}


def products(text):
    """Local products that a recipe names and that go at the close."""
    return (
        named(text, "models")
        | named(text, "vendor")
        | named(text, "build")
        | named(text, "tmp", "agent-bench")
        | set(re.findall(r"\.venv-\w[\w-]*", text))
    )


def record(campaign):
    """Products in created.md of a campaign folder, and its lines that name none at the start."""
    file = campaign / "created.md"
    lines = file.read_text().splitlines() if file.is_file() else []
    place = r"- `((?:\.venv-\w[\w-]*|(?:vendor|build)/\w[\w@.+-]*))/?`"
    found = {line: re.match(place, line) for line in lines if line.strip() and line[0] != "#"}
    return {m[1] for m in found.values() if m}, [line for line, m in found.items() if not m]


def environments_below(folder):
    """Python environments below a folder. It follows no links and does not search in an environment."""
    found = set()
    for path, folders, files in os.walk(folder):
        if "pyvenv.cfg" in files:
            found.add(path)
            folders.clear()
        folders[:] = [f for f in folders if f not in (".ipynb_checkpoints", "@archive")]
    return found


def readme_rows():
    """First path parts that the folder table of README.md names."""
    readme = Path("README.md").read_text() if Path("README.md").is_file() else ""
    section = readme.partition("\n## Project structure\n")[2].partition("\n## ")[0]
    cells = re.findall(r"^\| ([^|]*) \|", section, re.MULTILINE)
    return {path.split("/")[0] for cell in cells for path in re.findall(r"`([^`]+)`", cell)}


def on_disk(slug, own):
    """Own products with the other recipes that name them, and products of no recipe or record."""
    others = {
        p.stem: products(p.read_text())
        for p in Path("docs/recipes").glob("*/*.md")
        if p.stem != slug
    }
    used = {
        path: [stem for stem, theirs in sorted(others.items()) if path in theirs]
        for path in sorted(own)
        if Path(path).exists()
    }
    found = {str(p) for root in ("models", "vendor", "build") for p in Path(root).glob("[!.]*")}
    found |= {str(p) for p in Path().glob(".venv-*")}
    return used, sorted(found - own.union(*others.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", help="folder name in tmp/workflows/")
    parser.add_argument("slug", help="file name of the recipe without .md")
    parser.add_argument("--family-doc", help="hypothesis document of the model family")
    parser.add_argument(
        "--closed", action="store_true", help="also check that the removal is done"
    )
    args = parser.parse_args()
    for value in (args.campaign, args.slug):
        if not re.fullmatch(r"\w[\w.-]*", value):
            parser.error(f"not a plain name: {value!r}")

    recipe = Path(f"docs/recipes/models/{args.slug}.md")
    text = recipe.read_text() if recipe.is_file() else ""
    head = rf'---\nname: {re.escape(args.slug)}\ndescription: "Use when .+"\n---\n'
    report(
        f"recipe {recipe}",
        [] if re.match(head, text) else ["missing, or without the frontmatter"],
        "write it in the format of docs/recipes/TEMPLATE.md",
    )
    index = Path("docs/recipes/README.md")
    linked = index.is_file() and f"](models/{args.slug}.md)" in index.read_text()
    report(
        f"recipe index {index}",
        [] if linked else [f"no link to models/{args.slug}.md"],
        "add the line",
    )

    ledger = Path(args.family_doc or f"docs/experiments/{args.slug}-experiments.md")
    if ledger.is_file():
        title = re.search(r"^# (.+) on this rig$", text, re.MULTILINE)
        names = [args.slug] + ([title[1]] if title else [])
        content = ledger.read_text().lower()
        report(
            f"hypothesis document {ledger}",
            []
            if any(re.search(rf"(?<!\w){re.escape(n.lower())}(?!\w)", content) for n in names)
            else ["does not name the model"],
            "name the model in each new entry",
        )
        code, output = run("hypothesis-tools", "check", str(ledger))
        report(
            f"hypothesis-tools check {ledger}",
            [output.strip()] if code else [],
            "correct the document",
        )
        code, output = run("hypothesis-tools", "list", "--verdict", "none", "--json", str(ledger))
        report(
            f"verdicts in {ledger}",
            [output.strip()] if code else [h["id"] for h in json.loads(output)],
            "record result and verdict",
        )
    else:
        report(f"hypothesis document {ledger}", ["missing"], "create it, or give --family-doc")

    campaign = Path("tmp/workflows") / args.campaign
    pattern = rf"tmp/workflows/\Q{args.campaign}\E(?![\w-]|\.\w)"
    kept = ["docs", "reports", "src", "configs", "notebooks", "tests"]
    code, output = run("git", "grep", "-lP", "--untracked", pattern, "--", *kept)
    hits = output.splitlines() if code != 1 else []
    others = [
        h
        for h in hits
        if h.startswith(("docs/", "reports/"))
        and h not in (str(recipe), str(ledger))
        and not h.startswith(f"reports/research/{args.slug}/")
    ]
    action = f"put the fact into the file and remove the path; lines: git grep -n --untracked {campaign}"
    report(
        f"paths of {campaign} in the files of the model",
        [h for h in hits if h not in others],
        action,
    )
    report(f"paths of {campaign} in other documents", others, action, "WARN")

    scripts = set().union(
        *(
            named(text, folder, r"[\w@.+/*-]+")
            for folder in ("src", "configs", "notebooks", "tests")
        )
    )
    report(
        "files in src/, configs/, notebooks/ and tests/ that the recipe names",
        sorted(s for s in scripts if not any(Path().glob(s))),
        "add the file; put the folder of another project in front of its path",
    )

    created, unread = record(campaign)
    recorded = (campaign / "created.md").is_file()
    if args.closed and not campaign.exists():
        print(f"NOTE  record {campaign}/created.md: the folder is removed, so it cannot be read")
    else:
        report(
            f"record {campaign}/created.md",
            [] if recorded else ["missing"],
            "write one line for each environment, vendor/ and build/ folder of this campaign",
            "WARN",
        )
    report(
        f"lines of {campaign}/created.md",
        unread,
        "write: - `<path>` - reason - date - size; path is .venv-<name>, vendor/<name> or build/<name>",
    )

    makefile = Path("Makefile").read_text() if Path("Makefile").is_file() else ""
    environments = {p for p in products(text) if p.startswith(".venv-")} | {
        str(p) for p in Path().glob(".venv-*")
    }
    report(
        "Make target of each .venv-<name>",
        sorted(
            e
            for e in environments
            if not re.search(rf"^{e[6:].replace('-', '_')}_environment:", makefile, re.MULTILINE)
        ),
        "add the extra and the target <name>_environment",
    )
    inside = environments_below("vendor")
    temporary = environments_below("tmp")
    paths = named(text, "tmp", r"[\w@.+/-]+") | {str(campaign)}
    ours = {
        e
        for e in temporary
        if e.startswith(f"{campaign}/") or any(f"{p}/".startswith(f"{e}/") for p in paths)
    }
    report(
        "environments in vendor/, in the campaign folder, or in tmp/ and named by the recipe",
        sorted(inside | ours),
        "make it an extra with a Make target",
    )
    report(
        "other environments in tmp/",
        sorted(temporary - ours),
        "make it an extra with a Make target, or remove it if this campaign made it",
        "WARN",
    )

    listing = (
        Path("notebooks/README.md").read_text() if Path("notebooks/README.md").is_file() else ""
    )
    notebooks = [
        p.relative_to("notebooks")
        for p in Path("notebooks").rglob("*.ipynb")
        if ".ipynb_checkpoints" not in p.parts
    ]
    report(
        "notebooks in notebooks/<category>/ and in notebooks/README.md",
        sorted(str(n) for n in notebooks if len(n.parts) != 2 or str(n) not in listing),
        "move it to a category and add its line",
    )
    rows = readme_rows()
    report(
        "files and folders in the project root without a row in README.md",
        sorted(
            p.name + "/" * p.is_dir()
            for p in Path().iterdir()
            if p.name not in rows | ROOT_FILES and not p.name.startswith(".venv-")
        ),
        "move it to its place in README.md, Project structure, or add its row",
    )
    known = rows.union(
        *(record(p)[0] for p in Path("tmp/workflows").glob("*/")),
        *(products(p.read_text()) for p in Path("docs/recipes").glob("*/*.md")),
    )
    report(
        ".venv-<name> in no created.md, recipe or README.md row",
        sorted(str(p) for p in Path().glob(".venv-*") if p.name not in known),
        "add its line to created.md of the campaign that made it, or remove it",
    )

    used, unnamed = on_disk(args.slug, products(text) | created)
    # no local weights stay after a close, also when another recipe names the build
    stays = {p for p, users in used.items() if users and not p.startswith("models/")}
    report(
        "products that no recipe names",
        unnamed,
        "remove it with the others if this campaign made it",
        "WARN",
    )

    others = [p for p in Path("tmp/workflows").glob("*/") if p != campaign]
    missing = not campaign.is_dir() and (others or not args.closed)
    report(
        f"campaign name {args.campaign}",
        [f"no folder {campaign}"] if missing else [],
        "the name can be wrong: check it" + " if you did not remove this folder" * args.closed,
        "WARN",
    )

    if args.closed:
        report(
            "removal of the campaign products",
            [p for p in used if p not in stays] + [str(campaign)] * campaign.exists(),
            "run its command from the approved removal list",
        )
        report(
            "path of the archived build in the recipe",
            []
            if re.search(r"/mnt/nas-shared/models/\w", text)
            else ["no path in /mnt/nas-shared/models/"],
            "archive the best build and write its path",
        )
        return failed

    print("\nRemoval list (size, command):")
    for path in [*used, *unnamed] + [str(campaign)] * campaign.is_dir():
        note = f"  also used by {', '.join(used[path])}" if used.get(path) else ""
        if path in stays:
            print(f"  stays  {path}{note}")
            continue
        if path in unnamed:
            note = "  no recipe names it: only if this campaign made it"
        size = run("du", "-sh", path)[1].split()[0]
        venv = path.startswith(".venv-")
        print(
            f"  {size}  "
            + (f"make remove_extra_environment ENV={path[6:]}" if venv else f"trash-put {path}")
            + note
        )
    return failed


if __name__ == "__main__":
    sys.exit(main())
