"""Dual-replica vLLM HTTP load benchmark (E23-H76): fires concurrent OpenAI
/v1/completions streams at two independent servers simultaneously (speed-proportional
split) and measures combined + per-server aggregate decode throughput over wall time."""
import json, time, argparse, statistics, threading
from concurrent.futures import ThreadPoolExecutor

import requests


def one_request(url, model, prompt, gen_len, timeout=600):
    t0 = time.time()
    r = requests.post(f"{url}/v1/completions",
                      json={"model": model, "prompt": prompt, "max_tokens": gen_len,
                            "temperature": 0, "ignore_eos": True},
                      timeout=timeout)
    r.raise_for_status()
    d = r.json()
    u = d.get("usage", {})
    return {"wall_s": time.time() - t0,
            "completion_tokens": u.get("completion_tokens"),
            "prompt_tokens": u.get("prompt_tokens")}


def run_server(name, url, model, prompts, offset, n_requests, concurrency, gen_len,
               barrier, out):
    # warmup: one wave at target concurrency, short gens
    with ThreadPoolExecutor(concurrency) as ex:
        list(ex.map(lambda i: one_request(url, model, prompts[(offset + i) % len(prompts)], 8),
                    range(concurrency)))
    barrier.wait()
    t0 = time.time()
    with ThreadPoolExecutor(concurrency) as ex:
        results = list(ex.map(
            lambda i: one_request(url, model, prompts[(offset + i) % len(prompts)], gen_len),
            range(n_requests)))
    t1 = time.time()
    wall = t1 - t0
    gen_tokens = sum(r["completion_tokens"] or 0 for r in results)
    lat = sorted(r["wall_s"] for r in results)
    out[name] = {"url": url, "n_requests": n_requests, "concurrency": concurrency,
                 "t_start": t0, "t_end": t1, "wall_s": wall, "gen_tokens": gen_tokens,
                 "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in results),
                 "aggregate_gen_tok_s": gen_tokens / wall,
                 "latency_p50_s": lat[len(lat) // 2],
                 "latency_p95_s": lat[int(len(lat) * 0.95) - 1]}
    print(f"[dp2] {name}: aggregate {out[name]['aggregate_gen_tok_s']:,.1f} tok/s | "
          f"{gen_tokens} tokens / {wall:.2f}s | p50 {out[name]['latency_p50_s']:.2f}s "
          f"p95 {out[name]['latency_p95_s']:.2f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url-p6", default="http://127.0.0.1:8101")
    ap.add_argument("--url-p4", default="http://127.0.0.1:8100")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4")
    ap.add_argument("--label", required=True)
    ap.add_argument("--conc-p6", type=int, default=99)
    ap.add_argument("--conc-p4", type=int, default=29)
    ap.add_argument("--waves", type=int, default=6)        # n_requests = conc * waves
    ap.add_argument("--prompt-words", type=int, default=384)   # ~512 tokens
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--chunks", default="reports/results/chunks.json")
    ap.add_argument("--only", default="both", choices=["both", "p6", "p4"],
                    help="solo-control mode: load only one server")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    chunks = [c for c in json.load(open(a.chunks)) if len(c.split()) > 60]
    prompts = [("Continue the following text.\n\n" + " ".join(c.split()[: a.prompt_words]))
               for c in chunks]

    arms = {"p6": (a.url_p6, 0, a.conc_p6), "p4": (a.url_p4, 57, a.conc_p4)}
    if a.only != "both":
        arms = {a.only: arms[a.only]}
    barrier = threading.Barrier(len(arms))
    per = {}
    threads = [
        threading.Thread(target=run_server, args=(
            name, url, a.model, prompts, off, conc * a.waves, conc,
            a.gen_len, barrier, per))
        for name, (url, off, conc) in arms.items()
    ]
    for t in threads: t.start()
    for t in threads: t.join()

    total_tokens = sum(p["gen_tokens"] for p in per.values())
    wall = max(p["t_end"] for p in per.values()) - min(p["t_start"] for p in per.values())
    overlap = (min(p["t_end"] for p in per.values())
               - max(p["t_start"] for p in per.values())) / wall
    rec = {"label": a.label, "kind": "vllm-dp2-http", "model": a.model,
           "conc_p6": a.conc_p6, "conc_p4": a.conc_p4, "waves": a.waves,
           "gen_len": a.gen_len, "prompt_words": a.prompt_words,
           "combined_wall_s": wall, "combined_gen_tokens": total_tokens,
           "combined_gen_tok_s": total_tokens / wall, "overlap_fraction": overlap,
           "per_server": per, "ok": True}
    print(f"[dp2] {a.label}: COMBINED {rec['combined_gen_tok_s']:,.1f} tok/s "
          f"({total_tokens} tokens / {wall:.2f}s, overlap {overlap:.3f})", flush=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
