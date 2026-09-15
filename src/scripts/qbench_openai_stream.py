"""OpenAI-compatible streaming decode benchmark (E30): one request at a time with forced long
generation; time-to-first-token and decode tok/s from stream timestamps, plus a per-window decode curve."""
import json, time, argparse, statistics

import requests

PROMPT = ("Write an exhaustive technical treatise on the engineering of GPU inference servers: "
          "memory hierarchy, attention kernels, quantization, batching and scheduling. Use numbered sections.")


def one_request(url, model, gen_len, temperature, window, timeout=3600):
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": gen_len, "min_tokens": gen_len, "ignore_eos": True,
            "temperature": temperature, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    stamps, usage = [], None
    with requests.post(f"{url}/v1/chat/completions", json=body, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            if d.get("choices"):
                delta = d["choices"][0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                    stamps.append(time.perf_counter())
    n = usage["completion_tokens"]
    decode_s = stamps[-1] - stamps[0]
    tok_per_chunk = n / len(stamps)
    curve = [{"from_token": round(k * tok_per_chunk),
              "tok_s": window * tok_per_chunk / (stamps[k + window] - stamps[k])}
             for k in range(0, len(stamps) - window, window)]
    return {"gen_len": gen_len, "prompt_tokens": usage["prompt_tokens"], "completion_tokens": n,
            "chunks": len(stamps), "ttft_s": stamps[0] - t0, "e2e_s": stamps[-1] - t0,
            "decode_tok_s": (n - 1) / decode_s, "curve": curve}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--gen-lens", default="4096,4096,4096,16384")
    ap.add_argument("--warmup", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--window", type=int, default=1024, help="chunks per decode-curve point")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    one_request(a.url, a.model, a.warmup, a.temperature, a.window)
    rec = {"label": a.label, "model": a.model, "concurrency": 1, "temperature": a.temperature, "runs": []}
    for g in (int(x) for x in a.gen_lens.split(",")):
        run = one_request(a.url, a.model, g, a.temperature, a.window)
        rec["runs"].append(run)
        rec["decode_tok_s_median"] = statistics.median(r["decode_tok_s"] for r in rec["runs"])
        json.dump(rec, open(a.out, "w"), indent=1)
        print(f"[{a.label}] gen {run['completion_tokens']} tok  ttft {run['ttft_s']:.2f} s  "
              f"decode {run['decode_tok_s']:.1f} tok/s  e2e {run['e2e_s']:.1f} s", flush=True)
    print(f"[{a.label}] median decode {rec['decode_tok_s_median']:.1f} tok/s over {len(rec['runs'])} runs", flush=True)


if __name__ == "__main__":
    main()
