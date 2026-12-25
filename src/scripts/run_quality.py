#!/usr/bin/env python3
"""Run the fixed quality set against an OpenAI-compatible chat endpoint."""
import argparse
import csv
import json
import os
import re
import sys
import time

import requests

ANSWER_RE = re.compile(r"ANSWER:\s*(.*)", re.IGNORECASE)
FIELDS = ["id", "kind", "answer", "got", "correct", "latency_s",
          "prompt_tokens", "completion_tokens", "finish_reason"]


def normalize(value):
    value = value.strip().casefold()
    try:
        return ("num", float(value))
    except ValueError:
        return ("str", value)


def correct(expected, got):
    if got is None:
        return 0
    return int(normalize(expected) == normalize(got))


def parse_answer(content):
    matches = [m.group(1).strip() for m in ANSWER_RE.finditer(content or "")]
    return matches[-1] if matches else ""


def ask(base_url, model, key, prompt, reasoning_effort=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 8192,
        "stream": False,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    resp = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": "Bearer " + key},
        json=body,
        timeout=600,
    )
    if resp.status_code != 200:
        raise RuntimeError("HTTP %s: %s" % (resp.status_code, resp.text[:300]))
    data = resp.json()
    usage = data.get("usage") or {}
    choice = data["choices"][0]
    return (choice["message"].get("content") or "", usage.get("prompt_tokens", ""),
            usage.get("completion_tokens", ""), choice.get("finish_reason") or "")


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                done.add(row["id"])
    return done


def summarize(rows, out_path, model, item_ids):
    failed = len(item_ids - {r["id"] for r in rows})
    total = len(rows)
    hits = sum(int(r["correct"]) for r in rows)
    acc = 100.0 * hits / total if total else 0.0
    kinds = {}
    for r in rows:
        kinds.setdefault(r["kind"], [0, 0])
        kinds[r["kind"]][0] += int(r["correct"])
        kinds[r["kind"]][1] += 1
    lines = [f"{'INCOMPLETE' if failed else 'DONE'} {model} {acc:.1f}% ({hits}/{total})", ""]
    if failed:
        lines += [f"{failed} item(s) failed and were not scored; rerun to retry", ""]
    lines += ["| kind | correct | n | acc |", "|---|---|---|---|"]
    for kind in sorted(kinds):
        k_hits, k_n = kinds[kind]
        lines.append(f"| {kind} | {k_hits} | {k_n} | {100.0 * k_hits / k_n:.1f}% |")
    lines += ["", "<!-- complete -->"]
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return lines[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", required=True)
    ap.add_argument("--items", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "quality_items.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--reasoning-effort", help="sent as reasoning_effort; omit to use the server default")
    args = ap.parse_args()

    key = os.environ.get(args.api_key_env)
    if not key:
        sys.exit("missing env var " + args.api_key_env)

    items = [json.loads(line) for line in open(args.items) if line.strip()]
    done = load_done(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_header = not os.path.exists(args.out) or os.path.getsize(args.out) == 0
    fields = FIELDS
    if not write_header:  # a CSV from before finish_reason keeps its own columns
        with open(args.out, newline="") as fh:
            fields = next(csv.reader(fh))
    out_fh = open(args.out, "a", newline="")
    writer = csv.DictWriter(out_fh, fieldnames=fields, extrasaction="ignore")
    if write_header:
        writer.writeheader()

    for i, item in enumerate(items, 1):
        if item["id"] in done:
            continue
        prompt = (item["prompt"] + "\n\nEnd with a line \"ANSWER: <value>\" "
                  "containing only the final answer.")
        start = time.time()
        got = None
        p_tok = c_tok = finish = ""
        for attempt in (1, 2):
            try:
                content, p_tok, c_tok, finish = ask(args.base_url, args.model, key, prompt,
                                                    args.reasoning_effort)
                got = parse_answer(content)
                error = None
                break
            except Exception as exc:  # network, HTTP, malformed JSON
                error = "%s: %s" % (type(exc).__name__, exc)
        latency = round(time.time() - start, 2)
        if error:
            print("%d/%d %s ERROR %s" % (i, len(items), item["id"], error), flush=True)
            continue
        row = {
            "id": item["id"], "kind": item["kind"], "answer": item["answer"],
            "got": got, "correct": correct(item["answer"], got),
            "latency_s": latency, "prompt_tokens": p_tok,
            "completion_tokens": c_tok, "finish_reason": finish,
        }
        writer.writerow(row)
        out_fh.flush()
        print("%d/%d %s %s %s" % (i, len(items), item["id"],
                                  "OK" if row["correct"] else "MISS", latency),
              flush=True)

    out_fh.close()
    with open(args.out, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["correct"] = int(row["correct"])
    summary = args.out + ".md"
    print(summarize(rows, summary, args.model, {it["id"] for it in items}))


if __name__ == "__main__":
    main()
