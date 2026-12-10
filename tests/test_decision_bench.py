"""Tests for the decision-evaluation harness (src/scripts/decision_bench.py)."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "src" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import decision_bench as db  # noqa: E402


def items_with(golds, labels=("a", "b")):
    """Synthetic normalised items, two items per group."""
    return [
        {
            "id": f"item-{n}",
            "tier": "synthetic",
            "type": "choice",
            "family": "test",
            "group": f"group-{n // 2}",
            "state": "",
            "labels": list(labels),
            "gold": gold,
        }
        for n, gold in enumerate(golds)
    ]


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "decision_bench", *args],
        cwd=SCRIPTS,
        capture_output=True,
        text=True,
        check=False,
    )


def test_perfect_predictions():
    items = items_with([0, 1, 0])
    predictions = {"item-0": [1.0, 0.0], "item-1": [0.0, 1.0], "item-2": [1.0, 0.0]}

    assert db.accuracy(items, predictions) == 1.0
    assert db.ece(items, predictions)["ece"] == 0.0
    assert db.brier(items, predictions) == 0.0
    assert db.nll(items, predictions) == 0.0

    confusion = db.confusion(items, predictions)
    assert confusion["labels"] == ["a", "b"]
    assert confusion["matrix"] == [[2, 0], [0, 1]]


def test_uniform_predictions_hand_computed():
    items = items_with([0, 1])
    predictions = {"item-0": [0.5, 0.5], "item-1": [0.5, 0.5]}

    # argmax ties go to label 0, so one of the two items is correct.
    assert db.accuracy(items, predictions) == 0.5
    ece = db.ece(items, predictions)
    assert ece["ece"] == 0.0
    assert ece["bins"][5]["count"] == 2
    assert sum(row["count"] for row in ece["bins"]) == 2


def test_ece_hand_computed_nonzero():
    items = items_with([0, 1])
    predictions = {"item-0": [0.9, 0.1], "item-1": [0.9, 0.1]}

    # Both items land in the 0.9-1.0 bin: confidence 0.9, accuracy 0.5.
    assert db.accuracy(items, predictions) == 0.5
    ece = db.ece(items, predictions)
    assert ece["ece"] == pytest.approx(0.4)
    assert ece["bins"][9]["count"] == 2
    assert ece["bins"][9]["confidence"] == pytest.approx(0.9)

    assert db.brier(items, predictions) == pytest.approx(0.82)
    assert db.nll(items, predictions) == pytest.approx(-math.log(0.9) / 2 - math.log(0.1) / 2)


def test_risk_coverage_shape_and_bounds():
    items = items_with([0, 1, 0])
    predictions = {
        "item-0": [1.0, 0.0],
        "item-1": [0.7, 0.3],
        "item-2": [0.1, 0.9],
    }

    curve = db.risk_coverage(items, predictions)
    assert len(curve) == 50
    assert curve[0]["threshold"] == 0.5
    assert curve[-1]["threshold"] == 0.99
    assert all(row["count"] <= len(items) for row in curve)
    coverage = [row["coverage"] for row in curve]
    assert coverage == sorted(coverage, reverse=True)
    assert curve[0]["coverage"] == 1.0
    assert curve[-1]["count"] == 1
    assert curve[-1]["accuracy"] == 1.0


def test_read_jevbench_normalises_gold_and_tier(tmp_path):
    records = [
        {
            "id": "score-1",
            "expected": 2,
            "labels": ["0", "1", "2", "3"],
            "group": "g1",
            "family": "ordinal",
            "state": "s",
            "question": {"type": "score"},
        },
        {
            "id": "choice-1",
            "expected": "yes",
            "labels": ["no", "yes"],
            "group": None,
            "family": "policy",
            "state": "s",
            "question": {"type": "choice"},
        },
    ]
    path = tmp_path / "original.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")

    items = db.read_jevbench(path)
    assert [item["tier"] for item in items] == ["original", "original"]
    assert [item["type"] for item in items] == ["score", "choice"]
    assert [item["gold"] for item in items] == [2, 1]
    assert items[0]["labels"] == ["0", "1", "2", "3"]
    # A null group falls back to the item id (easy.jsonl stores group: null).
    assert items[1]["group"] == "choice-1"


def test_read_predictions_aligns_and_normalises(tmp_path):
    items = items_with([0, 1])
    path = tmp_path / "predictions.jsonl"
    path.write_text(
        json.dumps({"id": "item-0", "probabilities": {"b": 0.25, "a": 0.75}})
        + "\n"
        + json.dumps({"id": "item-1", "probabilities": [0.25, 0.75]})
        + "\n"
    )

    predictions = db.read_predictions(path, items)
    assert predictions["item-0"] == [0.75, 0.25]
    assert predictions["item-1"] == [0.25, 0.75]


def test_read_predictions_rejects_raw_sum_far_from_one(tmp_path):
    bad = tmp_path / "bad_sum.jsonl"
    bad.write_text(json.dumps({"id": "item-0", "probabilities": [1.0, 1.0]}) + "\n")
    with pytest.raises(ValueError, match="item-0"):
        db.read_predictions(bad)

    close = tmp_path / "close_sum.jsonl"
    close.write_text(json.dumps({"id": "item-0", "probabilities": [0.5005, 0.5]}) + "\n")
    predictions = db.read_predictions(close)
    assert sum(predictions["item-0"]) == pytest.approx(1.0)


def test_read_predictions_rejects_duplicate_ids(tmp_path):
    row = json.dumps({"id": "item-0", "probabilities": [0.5, 0.5]})
    path = tmp_path / "duplicates.jsonl"
    path.write_text(row + "\n" + row + "\n")
    with pytest.raises(ValueError, match="item-0"):
        db.read_predictions(path)


def grouped_items():
    return [
        {"id": f"item-{g}-{j}", "group": f"group-{g:02d}"} for g in range(12) for j in range(2)
    ]


def test_kfold_keeps_groups_together_and_uses_every_item():
    items = grouped_items()
    splits = db.make_splits(items, "group", "kfold", seed=1, k=4)

    assert sorted(splits["assignments"]) == sorted(item["id"] for item in items)
    assert set(splits["assignments"].values()) == {0, 1, 2, 3}

    fold_of_group = {}
    for item in items:
        fold = splits["assignments"][item["id"]]
        assert fold_of_group.setdefault(item["group"], fold) == fold


def test_split_is_deterministic_and_seed_sensitive():
    items = grouped_items()
    first = db.make_splits(items, "group", "kfold", seed=1, k=4)
    again = db.make_splits(items, "group", "kfold", seed=1, k=4)
    changed = db.make_splits(items, "group", "kfold", seed=2, k=4)

    assert first == again
    assert first["assignments"] != changed["assignments"]


def test_holdout_keeps_groups_together():
    items = grouped_items()
    splits = db.make_splits(items, "group", "holdout", seed=3, k=5)

    assert splits["seed"] == 3
    assert splits["group_key"] == "group"
    assert splits["mode"] == "holdout"
    assert set(splits["assignments"].values()) == {"train", "test"}

    side_of_group = {}
    for item in items:
        side = splits["assignments"][item["id"]]
        assert side_of_group.setdefault(item["group"], side) == side


def synthetic_dataset(tmp_path):
    """Four all-correct predictions: dict and list rows, string and integer gold."""
    items_dir = tmp_path / "items"
    items_dir.mkdir()
    records = [
        {
            "id": "q1",
            "expected": "yes",
            "labels": ["no", "yes"],
            "group": "g1",
            "family": "policy",
            "state": "s1",
            "question": {"type": "choice"},
        },
        {
            "id": "q2",
            "expected": "no",
            "labels": ["no", "yes"],
            "group": "g1",
            "family": "policy",
            "state": "s2",
            "question": {"type": "choice"},
        },
        {
            "id": "q3",
            "expected": 2,
            "labels": ["0", "1", "2", "3"],
            "group": "g2",
            "family": "ordinal",
            "state": "s3",
            "question": {"type": "score"},
        },
        {
            "id": "q4",
            "expected": "0",
            "labels": ["0", "1", "2", "3"],
            "group": "g2",
            "family": "ordinal",
            "state": "s4",
            "question": {"type": "score"},
        },
    ]
    (items_dir / "easy.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    predictions = [
        {"id": "q1", "probabilities": {"yes": 1.0, "no": 0.0}},
        {"id": "q2", "probabilities": {"no": 1.0, "yes": 0.0}},
        {"id": "q3", "probabilities": [0.0, 0.0, 1.0, 0.0]},
        {"id": "q4", "probabilities": [1.0, 0.0, 0.0, 0.0]},
    ]
    predictions_path = tmp_path / "predictions.jsonl"
    predictions_path.write_text("\n".join(json.dumps(r) for r in predictions) + "\n")
    return items_dir, predictions_path


def test_cli_help():
    done = run_cli("--help")
    assert done.returncode == 0, done.stderr
    assert "evaluate" in done.stdout
    assert "split" in done.stdout


def test_cli_evaluate_and_split_end_to_end(tmp_path):
    items_dir, predictions_path = synthetic_dataset(tmp_path)

    out = tmp_path / "eval.json"
    done = run_cli(
        "evaluate",
        "--items",
        str(items_dir),
        "--predictions",
        str(predictions_path),
        "--out",
        str(out),
    )
    assert done.returncode == 0, done.stderr
    summary = json.loads(done.stdout)
    assert summary == {
        "items": 4,
        "scored": 4,
        "accuracy": 1.0,
        "brier": 0.0,
        "nll": 0.0,
        "ece": 0.0,
    }
    result = json.loads(out.read_text())
    assert result["ece"]["ece"] == 0.0
    assert len(result["risk_coverage"]) == 50
    matrix = result["confusion"]["matrix"]
    assert len(matrix) == 6
    assert sum(matrix[i][i] for i in range(len(matrix))) == 4

    split_out = tmp_path / "splits.json"
    done = run_cli(
        "split",
        "--items",
        str(items_dir),
        "--out",
        str(split_out),
        "--seed",
        "7",
        "--folds",
        "2",
    )
    assert done.returncode == 0, done.stderr
    splits = json.loads(split_out.read_text())
    assert splits["seed"] == 7
    assert splits["group_key"] == "group"
    assert splits["mode"] == "kfold"
    assert splits["assignments"]["q1"] == splits["assignments"]["q2"]
    assert splits["assignments"]["q3"] == splits["assignments"]["q4"]
    assert splits["assignments"]["q1"] != splits["assignments"]["q3"]
