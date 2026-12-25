"""Concurrency saturation benchmark for an OpenAI-compatible chat completions server.

Runs each concurrency level for several rounds of simultaneous streaming requests and
reports per-request and aggregate throughput plus time to first token.
"""
import argparse
import csv
import json
import os
import statistics
import sys
import threading
import time
import urllib.request

PROMPT = (
    "Write a detailed technical report on the design and operation of a production GPU inference "
    "server for large language models. Cover each topic below in a numbered section and use "
    "concrete examples. When describing a mechanism, state what it optimises and what it costs. "
    "Where two approaches compete, compare them on tokens per second per GPU, time to first "
    "token, and memory footprint. Assume the reader operates a multi-GPU workstation and wants "
    "to reproduce your numbers. Treat the served workload as part of the design: interactive "
    "chat, code generation, long-context retrieval and offline summarisation place different "
    "demands on the scheduler, the key-value cache and the batch size. Keep the report "
    "self-contained and define each term the first time it appears. Begin with the memory "
    "hierarchy of a modern accelerator: "
    "registers, shared memory, L2 cache, high-bandwidth memory and the host interconnect. Explain "
    "how each level constrains the design of attention and feed-forward kernels, and where the "
    "arithmetic intensity of each dominates. Continue with attention: multi-head, grouped-query "
    "and multi-query attention, sliding-window attention and paged key-value caches. Explain how "
    "batching changes the arithmetic intensity of decoding and why prefill and decode have "
    "different bottlenecks. Discuss weight quantization formats, including FP8, FP4 and integer "
    "schemes, and the accuracy risk each one introduces. Describe continuous batching and "
    "scheduling: how requests enter and leave a batch, how the scheduler balances latency against "
    "throughput, and how preemption and chunked prefill behave under memory pressure. Explain "
    "speculative decoding and the trade-offs of its acceptance rate. Then describe tensor "
    "parallelism, pipeline parallelism and expert parallelism for mixture-of-experts models, "
    "including the communication cost of each. Address serving reliability: health checks, "
    "request timeouts, cancellation, graceful restarts, and what the server does when the GPU "
    "runs out of memory. Finish with a measurement plan for a new deployment: which metrics to "
    "collect, how to separate time to first token from inter-token latency, how to detect "
    "saturation, and how to report results so two servers can be compared fairly. Close each "
    "section with the failure mode an operator should watch for in production and the signal "
    "that exposes it. Use headings, "
    "short paragraphs and bullet lists where they help the reader. Write in plain English without "
    "marketing language. Prefer specific numbers where you know them, and state when a number "
    "depends on hardware or model size. Target roughly two thousand words."
)

CSV_FIELDS = ("level", "round", "request", "ttft_s", "total_s", "completion_tokens",
              "tok_per_s", "error")


def one_request(base_url, model, prompt, max_tokens, timeout, api_key=None, reasoning_effort=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": 0,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers=headers, method="POST")
    start = time.perf_counter()
    ttft = None
    deltas = 0
    usage_tokens = None
    raw_body = []
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                raw_body.append(raw)
                line = raw.decode("utf-8", "replace").strip()
                payload = None
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                elif line.startswith("{"):
                    payload = line  # some servers answer one JSON document instead of SSE
                if payload is None:
                    continue
                chunk = json.loads(payload)
                if chunk.get("usage"):
                    usage_tokens = chunk["usage"].get("completion_tokens", usage_tokens)
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    message = choice.get("message") or {}
                    if (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                            or message.get("content") or message.get("reasoning")):
                        deltas += 1
                        if ttft is None:
                            ttft = time.perf_counter() - start
    except Exception as exc:  # HTTP errors, timeouts, malformed streams
        end = time.perf_counter()
        return {"start": start, "end": end, "ttft_s": ttft, "total_s": end - start,
                "completion_tokens": 0, "tok_per_s": 0.0,
                "error": f"{type(exc).__name__}: {exc}"}
    end = time.perf_counter()
    total = end - start
    if usage_tokens is None and deltas == 0 and raw_body:
        # one non-streamed JSON document: take its usage, else one content block
        try:
            doc = json.loads(b"".join(raw_body).decode("utf-8", "replace"))
            usage_tokens = (doc.get("usage") or {}).get("completion_tokens")
            if usage_tokens is None:
                choices = doc.get("choices") or []
                body_text = ((choices[0].get("message") or {}).get("content") if choices else None)
                deltas = 1 if body_text else 0
        except ValueError:
            pass
    tokens = usage_tokens if usage_tokens is not None else deltas
    return {"start": start, "end": end, "ttft_s": ttft, "total_s": total,
            "completion_tokens": tokens, "tok_per_s": tokens / total if total > 0 else 0.0,
            "error": ""}


def run_round(base_url, model, prompt, max_tokens, timeout, level, round_no, api_key=None,
              reasoning_effort=None):
    records = []
    lock = threading.Lock()

    def worker(index):
        record = one_request(base_url, model, prompt, max_tokens, timeout, api_key, reasoning_effort)
        record.update(level=level, round=round_no, request=index)
        with lock:
            records.append(record)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(level)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    records.sort(key=lambda record: record["request"])
    return records


def round_aggregate(records):
    wall = max(record["end"] for record in records) - min(record["start"] for record in records)
    tokens = sum(record["completion_tokens"] for record in records)
    return tokens / wall if wall > 0 else 0.0


def summarize(level, records, aggregates):
    ok = [record for record in records if not record["error"]]
    ttfts = [record["ttft_s"] for record in ok if record["ttft_s"] is not None]
    return {
        "level": level,
        "requests": len(records),
        "failed": len(records) - len(ok),
        "aggregate_max": max(aggregates),
        "aggregate_mean": statistics.fmean(aggregates),
        "per_request_mean": statistics.fmean(record["tok_per_s"] for record in ok) if ok else None,
        "per_request_median": statistics.median(record["tok_per_s"] for record in ok) if ok else None,
        "ttft_mean": statistics.fmean(ttfts) if ttfts else None,
    }


def peak_and_half_rate(summaries):
    peak = max(summaries, key=lambda summary: summary["aggregate_mean"])
    base = next((summary for summary in summaries if summary["level"] == 1), None)
    base_mean = base["per_request_mean"] if base else None
    half = None
    if base_mean is not None:
        threshold = base_mean / 2
        held = [summary for summary in summaries
                if summary["per_request_mean"] is not None
                and summary["per_request_mean"] >= threshold]
        if held:
            half = max(held, key=lambda summary: summary["level"])
    return peak, base_mean, half


def write_markdown(path, summaries):
    def fmt(value):
        return "n/a" if value is None else f"{value:.1f}"

    lines = [
        "# Saturation benchmark",
        "",
        "| level | requests | failed | aggregate tok/s max | aggregate tok/s mean | "
        "per-request tok/s mean | per-request tok/s median | TTFT mean s |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary['level']} | {summary['requests']} | {summary['failed']} | {fmt(summary['aggregate_max'])} | "
            f"{fmt(summary['aggregate_mean'])} | {fmt(summary['per_request_mean'])} | "
            f"{fmt(summary['per_request_median'])} | {fmt(summary['ttft_mean'])} |")
    best = max(summaries, key=lambda summary: summary["aggregate_max"])
    peak, base_mean, half = peak_and_half_rate(summaries)
    lines += ["", f"Maximum aggregate tok/s: {best['aggregate_max']:.1f} at level {best['level']}.",
              f"Peak aggregate mean: {peak['aggregate_mean']:.1f} tok/s at level {peak['level']}."]
    if base_mean is None:
        lines.append("Half-rate point: none (level 1 per-request mean n/a).")
    else:
        threshold = base_mean / 2
        where = f"level {half['level']}" if half else "none"
        lines.append(f"Half-rate point: {where} (level-1 per-request mean {base_mean:.1f} tok/s, "
                     f"threshold {threshold:.1f} tok/s).")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8011")
    parser.add_argument("--model", required=True)
    parser.add_argument("--levels", default="1,2,4,8,16,32")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--csv-out", required=True)
    parser.add_argument("--md-out", required=True)
    parser.add_argument("--prompt", help="file with the user prompt; built-in prompt otherwise")
    parser.add_argument("--api-key-env", help="environment variable holding a bearer token")
    parser.add_argument("--reasoning-effort", help="sent as reasoning_effort; omit to use the server default")
    args = parser.parse_args(argv)

    levels = sorted({int(part) for part in args.levels.split(",") if part.strip()})
    if not levels:
        parser.error("--levels is empty")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    api_key = None
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            parser.error(f"environment variable {args.api_key_env} is not set")
    prompt = PROMPT
    if args.prompt:
        with open(args.prompt, encoding="utf-8") as handle:
            prompt = handle.read().strip()
    for path in (args.csv_out, args.md_out):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    summaries = []
    failed = 0
    total = 0
    with open(args.csv_out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for level in levels:
            records = []
            aggregates = []
            for round_no in range(1, args.repeats + 1):
                batch = run_round(args.base_url, args.model, prompt, args.max_tokens,
                                  args.timeout, level, round_no, api_key, args.reasoning_effort)
                records += batch
                aggregates.append(round_aggregate(batch))
                for record in batch:
                    writer.writerow({
                        "level": record["level"],
                        "round": record["round"],
                        "request": record["request"],
                        "ttft_s": None if record["ttft_s"] is None else round(record["ttft_s"], 3),
                        "total_s": round(record["total_s"], 3),
                        "completion_tokens": record["completion_tokens"],
                        "tok_per_s": round(record["tok_per_s"], 2),
                        "error": record["error"],
                    })
                handle.flush()
                print(f"level {level} round {round_no}: aggregate {aggregates[-1]:.1f} tok/s, "
                      f"{len(batch)} requests", flush=True)
            total += len(records)
            failed += sum(1 for record in records if record["error"])
            summaries.append(summarize(level, records, aggregates))

    write_markdown(args.md_out, summaries)
    peak, _, half = peak_and_half_rate(summaries)
    print(f"peak aggregate mean {peak['aggregate_mean']:.1f} tok/s at level {peak['level']}; "
          f"half-rate point level {half['level'] if half else 'none'}", flush=True)
    print(f"wrote {args.csv_out} and {args.md_out}; {failed}/{total} requests failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
