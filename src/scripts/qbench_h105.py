"""E29-H105 harness: llama-server /completion bench, prose OR copy-heavy, any concurrency.
Reads server timings incl. draft_n / draft_n_accepted so speculation acceptance is direct.
Reports per-stream median (latency basis) AND aggregate total-token throughput (E17-H49 basis)."""
import json, time, argparse, statistics
from concurrent.futures import ThreadPoolExecutor
import requests

TMPL = ["verbatim", "json-entity", "summ-cite"]


def build_prompts(chunks, workload, prompt_words, n):
    src = [c for c in chunks if len(c.split()) > 120]
    out = []
    VERB = ("Reproduce the following passage verbatim, word for word, exactly as written. "
            "Do not summarize or change anything.\n\nPASSAGE:\n{body}\n\nVERBATIM COPY:\n")
    if workload == "prose":
        for c in src:
            out.append(("Continue the following text.\n\n" + " ".join(c.split()[:prompt_words]), "prose"))
    elif workload == "verbatim":  # pure verbatim-copy (H87's paying template)
        for c in src:
            out.append((VERB.format(body=" ".join(c.split()[:prompt_words])), "verbatim"))
    else:  # copy-heavy mix (H87 3 templates)
        tmpl = [VERB,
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
    return {"wall_s": time.time() - t0, "predicted_n": tm.get("predicted_n"),
            "prompt_n": tm.get("prompt_n"),
            "predicted_per_second": tm.get("predicted_per_second"),
            "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--label", required=True)
    ap.add_argument("--workload", choices=["copy", "prose", "verbatim"], required=True)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--n-requests", type=int, default=24)
    ap.add_argument("--prompt-words", type=int, default=384)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--chunks", default="reports/results/chunks.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    chunks = json.load(open(a.chunks))
    prompts = build_prompts(chunks, a.workload, a.prompt_words, a.n_requests + 1)
    warm = prompts[0]
    prompts = prompts[1:1 + a.n_requests]

    with ThreadPoolExecutor(a.concurrency) as ex:
        list(ex.map(lambda i: one_request(a.url, prompts[i % len(prompts)][0], 8), range(a.concurrency)))

    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        results = list(ex.map(lambda pt: {**one_request(a.url, pt[0], a.gen_len), "template": pt[1]}, prompts))
    wall = time.time() - t0

    gen_tok = sum(r["predicted_n"] or 0 for r in results)
    prompt_tok = sum(r["prompt_n"] or 0 for r in results)
    total_tok = gen_tok + prompt_tok
    draft_n = sum(r["draft_n"] or 0 for r in results)
    draft_acc = sum(r["draft_n_accepted"] or 0 for r in results)
    by_tmpl = {}
    for r in results:
        by_tmpl.setdefault(r["template"], []).append(r["predicted_per_second"] or 0)
    tmpl_stats = {t: {"median": statistics.median(v), "mean": statistics.mean(v), "n": len(v)}
                  for t, v in by_tmpl.items()}
    rec = {"label": a.label, "workload": a.workload, "concurrency": a.concurrency,
           "n_requests": len(results), "gen_len": a.gen_len, "wall_s": wall,
           "per_stream_tok_s_median": statistics.median(r["predicted_per_second"] or 0 for r in results),
           "per_stream_tok_s_mean": statistics.mean(r["predicted_per_second"] or 0 for r in results),
           "aggregate_gen_tok_s": gen_tok / wall, "aggregate_total_tok_s": total_tok / wall,
           "gen_tokens": gen_tok, "prompt_tokens": prompt_tok,
           "draft_n_total": draft_n, "draft_n_accepted_total": draft_acc,
           "draft_acceptance_rate": (draft_acc / draft_n) if draft_n else None,
           "mean_accepted_len_per_draftcall": None, "by_template": tmpl_stats, "ok": True}
    print(f"[h105] {a.label} [{a.workload} c{a.concurrency}]: per-stream med {rec['per_stream_tok_s_median']:.1f} "
          f"mean {rec['per_stream_tok_s_mean']:.1f} | agg gen {rec['aggregate_gen_tok_s']:.1f} "
          f"total {rec['aggregate_total_tok_s']:.1f} | draft_n {draft_n} acc {draft_acc} "
          f"rate {rec['draft_acceptance_rate']}", flush=True)
    json.dump(rec, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
