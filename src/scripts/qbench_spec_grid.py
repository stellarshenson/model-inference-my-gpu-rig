"""E29-H104 driver: concurrency=1 sequential llama-server /completion prose bench.
Essay prompts ("Continue the following text." + first N words). Captures per-request
predicted_per_second, draft_n, draft_n_accepted so throughput + acceptance are read
directly from server timings. --temperature selects greedy (0) vs default (0.8) arm."""
import json, time, argparse, statistics
import requests


def build_prompts(chunks, prompt_words, n):
    src = [c for c in chunks if len(c.split()) > 120]
    return [("Continue the following text.\n\n" + " ".join(c.split()[:prompt_words])) for c in src][:n]


def one_request(url, prompt, gen_len, temperature, timeout=600):
    t0 = time.time()
    r = requests.post(f"{url}/completion",
                      json={"prompt": prompt, "n_predict": gen_len,
                            "temperature": temperature, "cache_prompt": False},
                      timeout=timeout)
    r.raise_for_status()
    d = r.json()
    tm = d.get("timings", {})
    return {"wall_s": time.time() - t0,
            "predicted_n": tm.get("predicted_n"),
            "predicted_per_second": tm.get("predicted_per_second"),
            "draft_n": tm.get("draft_n"),
            "draft_n_accepted": tm.get("draft_n_accepted")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--label", required=True)
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--n-requests", type=int, default=16)
    ap.add_argument("--prompt-words", type=int, default=384)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--chunks", default="reports/results/chunks.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    chunks = json.load(open(a.chunks))
    prompts = build_prompts(chunks, a.prompt_words, a.n_requests + 1)
    warm, prompts = prompts[0], prompts[1:1 + a.n_requests]

    one_request(a.url, warm, 8, a.temperature)  # warmup (sequential, concurrency=1)

    results = []
    t0 = time.time()
    for p in prompts:
        results.append(one_request(a.url, p, a.gen_len, a.temperature))
    wall = time.time() - t0

    ps = sorted(r["predicted_per_second"] or 0 for r in results)
    draft_n = sum(r["draft_n"] or 0 for r in results)
    draft_acc = sum(r["draft_n_accepted"] or 0 for r in results)
    gen_tok = sum(r["predicted_n"] or 0 for r in results)
    # rounds = target forward passes = predicted - accepted (each round yields 1 target token + accepted drafts)
    rounds = gen_tok - draft_acc
    rec = {"label": a.label, "temperature": a.temperature, "kind": "llama-server-p1-seq-prose",
           "n_requests": len(results), "gen_len": a.gen_len, "wall_s": wall,
           "per_stream_tok_s_median": statistics.median(r["predicted_per_second"] or 0 for r in results),
           "per_stream_tok_s_mean": statistics.mean(r["predicted_per_second"] or 0 for r in results),
           "per_stream_min": ps[0], "per_stream_max": ps[-1],
           "draft_n_total": draft_n, "draft_n_accepted_total": draft_acc,
           "draft_acceptance_rate": (draft_acc / draft_n) if draft_n else None,
           "gen_tokens": gen_tok,
           "mean_accepted_per_round": (draft_acc / rounds) if rounds else None,
           "tokens_per_target_pass": (gen_tok / rounds) if rounds else None,
           "per_request": [{"tps": r["predicted_per_second"], "predicted_n": r["predicted_n"],
                            "draft_n": r["draft_n"], "draft_acc": r["draft_n_accepted"]} for r in results],
           "ok": True}
    print(f"[grid] {a.label} T={a.temperature}: per-stream median {rec['per_stream_tok_s_median']:.1f} "
          f"mean {rec['per_stream_tok_s_mean']:.1f} tok/s | draft_n {draft_n} acc {draft_acc} "
          f"rate {rec['draft_acceptance_rate']} | mean_acc_len {rec['mean_accepted_per_round']}", flush=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
