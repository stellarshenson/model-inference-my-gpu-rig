"""llama-server HTTP load benchmark (E17): fires N concurrent /completion requests and
measures aggregate decode throughput + per-request latency from the server's own timings."""
import json, time, argparse, statistics
from concurrent.futures import ThreadPoolExecutor

import requests


def one_request(url, prompt, gen_len, timeout=600):
    t0 = time.time()
    r = requests.post(f"{url}/completion",
                      json={"prompt": prompt, "n_predict": gen_len, "temperature": 0,
                            "cache_prompt": False},
                      timeout=timeout)
    r.raise_for_status()
    d = r.json()
    tm = d.get("timings", {})
    return {"wall_s": time.time() - t0,
            "predicted_n": tm.get("predicted_n"),
            "prompt_n": tm.get("prompt_n"),
            "predicted_per_second": tm.get("predicted_per_second"),
            "prompt_per_second": tm.get("prompt_per_second")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-requests", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--prompt-words", type=int, default=384)   # ~512 tokens
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--chunks", default=None,
                    help="JSON list of text chunks; cycle real prompts instead of synthetic")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.chunks:
        chunks = [c for c in json.load(open(a.chunks)) if len(c.split()) > 60]
        prompts = [("Continue the following text.\n\n" + " ".join(c.split()[: a.prompt_words]))
                   for c in chunks]
    else:
        prompts = [("The quick brown fox jumps over the lazy dog and keeps running through the "
                    "quiet forest while the morning light rises slowly over the hills. ")
                   * (a.prompt_words // 25 + 1)]

    # warmup: one wave at target concurrency
    with ThreadPoolExecutor(a.concurrency) as ex:
        list(ex.map(lambda i: one_request(a.url, prompts[i % len(prompts)], 8), range(a.concurrency)))

    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        results = list(ex.map(lambda i: one_request(a.url, prompts[i % len(prompts)], a.gen_len),
                              range(a.n_requests)))
    wall = time.time() - t0

    gen_tokens = sum(r["predicted_n"] or 0 for r in results)
    prompt_tokens = sum(r["prompt_n"] or 0 for r in results)
    total_tokens = prompt_tokens + gen_tokens
    lat = sorted(r["wall_s"] for r in results)
    rec = {"label": a.label, "kind": "llama-server-http", "n_requests": a.n_requests,
           "concurrency": a.concurrency, "gen_len": a.gen_len,
           "wall_s": wall, "gen_tokens": gen_tokens,
           "prompt_tokens": prompt_tokens, "total_tokens": total_tokens,
           "aggregate_gen_tok_s": gen_tokens / wall,
           "aggregate_total_tok_s": total_tokens / wall,
           "latency_p50_s": lat[len(lat) // 2], "latency_p95_s": lat[int(len(lat) * 0.95) - 1],
           "per_stream_tok_s_median": statistics.median(r["predicted_per_second"] or 0 for r in results),
           "ok": True}
    print(f"[srv] {a.label}: total {rec['aggregate_total_tok_s']:,.1f} tok/s | "
          f"gen {rec['aggregate_gen_tok_s']:,.1f} tok/s | "
          f"p50 {rec['latency_p50_s']:.2f}s p95 {rec['latency_p95_s']:.2f}s | "
          f"per-stream {rec['per_stream_tok_s_median']:.1f} tok/s", flush=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
