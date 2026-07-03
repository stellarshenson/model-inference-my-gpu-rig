"""E25-H87 arm A harness: per-stream (concurrency=1) llama-server /completion bench.
Two workloads built from the Amodei essay chunks:
  - copy : verbatim-quote / JSON-entity-extraction-with-spans / summarize-with-citations
           (outputs copy input spans -> ngram self-speculation should hit)
  - prose: plain essay continuation (E22-H69 control)
Captures full server timings incl. draft_n / draft_n_accepted so acceptance can be read directly."""
import json, time, argparse, statistics
import requests


TMPL = ["verbatim", "json-entity", "summ-cite"]


def build_prompts(chunks, workload, prompt_words, n):
    """Returns list of (prompt, template_tag)."""
    src = [c for c in chunks if len(c.split()) > 120]
    out = []
    if workload == "prose":
        for c in src:
            out.append(("Continue the following text.\n\n" + " ".join(c.split()[:prompt_words]), "prose"))
    else:  # copy-heavy: cycle three templates that force span copying
        tmpl = [
            ("Reproduce the following passage verbatim, word for word, exactly as written. "
             "Do not summarize or change anything.\n\nPASSAGE:\n{body}\n\nVERBATIM COPY:\n"),
            ("Extract every named entity (people, organizations, works, dates) from the text below "
             "as a JSON array of objects {{\"entity\": <exact substring>, \"type\": <type>}}. "
             "Each entity must be copied exactly as it appears.\n\nTEXT:\n{body}\n\nJSON:\n"),
            ("Summarize the text below. After each summary sentence, cite the exact supporting phrase "
             "from the text in double quotes, copied verbatim.\n\nTEXT:\n{body}\n\nSUMMARY WITH CITATIONS:\n"),
        ]
        for i, c in enumerate(src):
            body = " ".join(c.split()[:prompt_words])
            out.append((tmpl[i % 3].format(body=body), TMPL[i % 3]))
    return out[:n]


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
            "predicted_per_second": tm.get("predicted_per_second"),
            "draft_n": tm.get("draft_n"),
            "draft_n_accepted": tm.get("draft_n_accepted")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--label", required=True)
    ap.add_argument("--workload", choices=["copy", "prose"], required=True)
    ap.add_argument("--n-requests", type=int, default=24)
    ap.add_argument("--prompt-words", type=int, default=384)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--chunks", default="reports/results/chunks.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    chunks = json.load(open(a.chunks))
    prompts = build_prompts(chunks, a.workload, a.prompt_words, a.n_requests + 1)
    warm, prompts = prompts[0], prompts[1:1 + a.n_requests]

    one_request(a.url, warm[0], 8)  # warmup (sequential, concurrency=1)

    results = []
    t0 = time.time()
    for p, tag in prompts:
        r = one_request(a.url, p, a.gen_len)
        r["template"] = tag
        results.append(r)
    wall = time.time() - t0

    by_tmpl = {}
    for r in results:
        by_tmpl.setdefault(r["template"], []).append(r["predicted_per_second"] or 0)
    tmpl_stats = {t: {"median": statistics.median(v), "mean": statistics.mean(v),
                      "min": min(v), "max": max(v), "n": len(v)} for t, v in by_tmpl.items()}

    ps = sorted(r["predicted_per_second"] or 0 for r in results)
    draft_n = sum(r["draft_n"] or 0 for r in results)
    draft_acc = sum(r["draft_n_accepted"] or 0 for r in results)
    gen_tok = sum(r["predicted_n"] or 0 for r in results)
    rec = {"label": a.label, "workload": a.workload, "kind": "llama-server-p1-seq",
           "n_requests": len(results), "gen_len": a.gen_len, "wall_s": wall,
           "per_stream_tok_s_median": statistics.median(r["predicted_per_second"] or 0 for r in results),
           "per_stream_tok_s_mean": statistics.mean(r["predicted_per_second"] or 0 for r in results),
           "per_stream_min": ps[0], "per_stream_max": ps[-1],
           "draft_n_total": draft_n, "draft_n_accepted_total": draft_acc,
           "draft_acceptance_rate": (draft_acc / draft_n) if draft_n else None,
           "gen_tokens": gen_tok, "by_template": tmpl_stats,
           "per_request": [{"tps": r["predicted_per_second"], "template": r["template"],
                            "draft_n": r["draft_n"], "draft_acc": r["draft_n_accepted"]} for r in results],
           "ok": True}
    print(f"[srvp1] {a.label} [{a.workload}]: per-stream median {rec['per_stream_tok_s_median']:.1f} "
          f"mean {rec['per_stream_tok_s_mean']:.1f} tok/s | draft_n {draft_n} accepted {draft_acc} "
          f"rate {rec['draft_acceptance_rate']}", flush=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
