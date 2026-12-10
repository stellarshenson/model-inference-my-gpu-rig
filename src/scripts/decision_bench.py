"""Decision-evaluation harness for the decision-model campaign.

Reads JevBench public items, scores a predictions JSONL, and makes grouped
splits. Standard library only; every probability row's raw sum must be within
1e-3 of 1 and is rescaled to 1; duplicate prediction ids are rejected.

JevBench public records carry ``id``, ``expected``, ``labels``, ``group``,
``family``, ``state`` and ``question.type`` (choice, score or noul).  The gold
label is ``expected`` resolved against ``labels``; score items may store it as
an integer, so comparison is by string.

Run from this directory:

    python -m decision_bench evaluate --items DIR --predictions FILE --out FILE
    python -m decision_bench split --items DIR --out FILE --seed N --folds K
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

TIERS = ("original", "easy", "hard")
ECE_BINS = 10
# {0.50, 0.51, ..., 0.99}
RISK_THRESHOLDS = tuple(round(0.50 + i / 100, 2) for i in range(50))
EPS = 1e-12


def read_jevbench(path):
    """Read JevBench items from a public directory or one JSONL file.

    A directory is read through the tier files original/easy/hard.jsonl that
    exist in it.  Returns a list of dicts with id, tier, type, family, group,
    state, labels (option labels in order) and gold (index into labels).
    """
    path = Path(path)
    if path.is_dir():
        files = [path / f"{tier}.jsonl" for tier in TIERS if (path / f"{tier}.jsonl").is_file()]
    else:
        files = [path]
    items = []
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            labels = list(rec["labels"])
            items.append(
                {
                    "id": rec["id"],
                    "tier": file.stem,
                    "type": rec["question"]["type"],
                    "family": rec.get("family"),
                    # easy.jsonl stores group as null; a null group becomes a singleton group.
                    "group": rec.get("group") or rec["id"],
                    "state": rec.get("state", ""),
                    "labels": labels,
                    "gold": labels.index(str(rec["expected"])),
                }
            )
    if not items:
        raise ValueError(f"no JevBench items found at {path}")
    return items


def read_predictions(path, items=None):
    """Read a JSONL of {id, probabilities} rows into {item_id: probability vector}.

    ``probabilities`` is either a {label: p} object or a [p, ...] list.  With
    ``items`` the vector is put in that item's option order (object rows are
    reordered by label, list rows are checked for length); every row's raw sum
    must be within 1e-3 of 1 and is rescaled to 1.  A duplicate id is an error.
    """
    by_id = {it["id"]: it for it in items or []}
    predictions = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["id"] in predictions:
            raise ValueError(f"{rec['id']}: duplicate prediction id")
        probs = rec["probabilities"]
        item = by_id.get(rec["id"])
        if isinstance(probs, dict):
            if item is None:
                vector = [float(p) for p in probs.values()]
            else:
                missing = [label for label in item["labels"] if label not in probs]
                if missing:
                    raise ValueError(f"{rec['id']}: missing probabilities for {missing}")
                vector = [float(probs[label]) for label in item["labels"]]
        else:
            vector = [float(p) for p in probs]
            if item is not None and len(vector) != len(item["labels"]):
                raise ValueError(
                    f"{rec['id']}: {len(vector)} probabilities for {len(item['labels'])} labels"
                )
        if not vector or any(not math.isfinite(p) or p < 0 for p in vector):
            raise ValueError(f"{rec['id']}: invalid probabilities")
        total = sum(vector)
        if total <= 0:
            raise ValueError(f"{rec['id']}: probabilities sum to zero")
        if abs(total - 1.0) > 1e-3:
            raise ValueError(f"{rec['id']}: probabilities sum to {total}, not 1")
        predictions[rec["id"]] = [p / total for p in vector]
    return predictions


def _pairs(items, predictions):
    pairs = [(item["gold"], predictions[item["id"]]) for item in items if item["id"] in predictions]
    if not pairs:
        raise ValueError("no item ids overlap between items and predictions")
    return pairs


def _argmax(vector):
    return max(range(len(vector)), key=vector.__getitem__)


def _correct(gold, vector):
    return _argmax(vector) == gold


def accuracy(items, predictions):
    """Share of scored items whose top label is the gold label."""
    pairs = _pairs(items, predictions)
    return sum(_correct(gold, probs) for gold, probs in pairs) / len(pairs)


def confusion(items, predictions):
    """Per-class confusion matrix over the union of all option labels.

    Returns {"labels": sorted labels, "matrix": rows gold, columns predicted}.
    """
    labels = sorted({label for item in items for label in item["labels"]})
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for item in items:
        if item["id"] not in predictions:
            continue
        gold_label = item["labels"][item["gold"]]
        pred_label = item["labels"][_argmax(predictions[item["id"]])]
        matrix[index[gold_label]][index[pred_label]] += 1
    return {"labels": labels, "matrix": matrix}


def ece(items, predictions, bins=ECE_BINS):
    """Top-label expected calibration error with equal-width bins.

    Returns {"ece": float, "bins": [{lo, hi, count, accuracy, confidence}]}.
    """
    pairs = _pairs(items, predictions)
    counts = [0] * bins
    confidence_sum = [0.0] * bins
    correct_sum = [0] * bins
    for gold, probs in pairs:
        confidence = max(probs)
        b = min(int(confidence * bins), bins - 1)
        counts[b] += 1
        confidence_sum[b] += confidence
        correct_sum[b] += int(_correct(gold, probs))
    total = len(pairs)
    value = 0.0
    rows = []
    for b in range(bins):
        n = counts[b]
        mean_confidence = confidence_sum[b] / n if n else 0.0
        mean_accuracy = correct_sum[b] / n if n else 0.0
        if n:
            value += n / total * abs(mean_accuracy - mean_confidence)
        rows.append(
            {
                "lo": b / bins,
                "hi": (b + 1) / bins,
                "count": n,
                "accuracy": mean_accuracy,
                "confidence": mean_confidence,
            }
        )
    return {"ece": value, "bins": rows}


def brier(items, predictions):
    """Multiclass Brier score: mean over items of the sum of squared label errors."""
    total = 0.0
    scored = 0
    for item in items:
        if item["id"] not in predictions:
            continue
        probs = predictions[item["id"]]
        total += sum(
            (p - (1.0 if i == item["gold"] else 0.0)) ** 2 for i, p in enumerate(probs)
        )
        scored += 1
    if not scored:
        raise ValueError("no item ids overlap between items and predictions")
    return total / scored


def nll(items, predictions):
    """Mean negative log-likelihood of the gold label."""
    pairs = _pairs(items, predictions)
    total = sum(math.log(max(probs[gold], EPS)) for gold, probs in pairs)
    return -total / len(pairs) if total else 0.0


def risk_coverage(items, predictions, thresholds=RISK_THRESHOLDS):
    """Coverage and selective accuracy at each top-label confidence threshold.

    A row keeps items with max(probabilities) >= threshold.  accuracy is None
    when no item clears the threshold.
    """
    pairs = [(gold, probs, max(probs)) for gold, probs in _pairs(items, predictions)]
    total = len(pairs)
    curve = []
    for threshold in thresholds:
        kept = [(gold, probs) for gold, probs, confidence in pairs if confidence >= threshold]
        curve.append(
            {
                "threshold": threshold,
                "count": len(kept),
                "coverage": len(kept) / total,
                "accuracy": (sum(_correct(g, p) for g, p in kept) / len(kept)) if kept else None,
            }
        )
    return curve


def evaluate(items, predictions):
    """Return the full metric dict for items scored by predictions."""
    return {
        "items": len(items),
        "scored": sum(1 for item in items if item["id"] in predictions),
        "accuracy": accuracy(items, predictions),
        "ece": ece(items, predictions),
        "brier": brier(items, predictions),
        "nll": nll(items, predictions),
        "confusion": confusion(items, predictions),
        "risk_coverage": risk_coverage(items, predictions),
    }


def make_splits(items, group_key="group", mode="kfold", seed=0, k=5):
    """Assign items to grouped folds or a grouped hold-out.

    Groups are shuffled once with ``seed``; a group never straddles a fold.
    mode="kfold" assigns fold indices 0..k-1 round-robin over the shuffled
    groups.  mode="holdout" gives the first 1/k of the groups (at least one)
    the label "test" and the rest "train".  Returns a dict with seed,
    group_key, mode, k and assignments {item_id: fold}.
    """
    if mode not in ("kfold", "holdout"):
        raise ValueError(f"unknown split mode {mode!r}")
    groups = sorted({item[group_key] for item in items})
    if len(groups) < 2:
        raise ValueError("a split needs at least two groups")
    if mode == "kfold" and not 2 <= k <= len(groups):
        raise ValueError(f"k must be between 2 and {len(groups)}")
    random.Random(seed).shuffle(groups)
    if mode == "kfold":
        fold_of_group = {group: i % k for i, group in enumerate(groups)}
    else:
        n_test = max(1, round(len(groups) / k))
        test = set(groups[:n_test])
        fold_of_group = {group: ("test" if group in test else "train") for group in groups}
    return {
        "seed": seed,
        "group_key": group_key,
        "mode": mode,
        "k": k,
        "assignments": {item["id"]: fold_of_group[item[group_key]] for item in items},
    }


def write_json(obj, path):
    """Write obj as pretty-printed JSON, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="decision_bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("evaluate", help="score a predictions file against JevBench items")
    ev.add_argument("--items", required=True, help="JevBench public directory or JSONL file")
    ev.add_argument("--predictions", required=True, help="predictions JSONL")
    ev.add_argument("--out", required=True, help="output JSON path")

    sp = sub.add_parser("split", help="make grouped splits of JevBench items")
    sp.add_argument("--items", required=True, help="JevBench public directory or JSONL file")
    sp.add_argument("--out", required=True, help="output JSON path")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--folds", type=int, default=5)
    sp.add_argument("--mode", choices=("kfold", "holdout"), default="kfold")
    sp.add_argument("--group", default="group", help="item field holding the group key")

    args = parser.parse_args(argv)
    items = read_jevbench(args.items)
    if args.command == "evaluate":
        result = evaluate(items, read_predictions(args.predictions, items))
        write_json(result, args.out)
        summary = {key: result[key] for key in ("items", "scored", "accuracy", "brier", "nll")}
        summary["ece"] = result["ece"]["ece"]
        print(json.dumps(summary, indent=2))
    else:
        splits = make_splits(items, args.group, args.mode, args.seed, args.folds)
        write_json(splits, args.out)
        counts = {}
        for fold in splits["assignments"].values():
            counts[str(fold)] = counts.get(str(fold), 0) + 1
        print(
            json.dumps(
                {
                    "seed": splits["seed"],
                    "group_key": splits["group_key"],
                    "mode": splits["mode"],
                    "k": splits["k"],
                    "items": len(items),
                    "fold_sizes": counts,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
