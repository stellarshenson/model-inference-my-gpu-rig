"""Near-1M prompt probe: calibrate against the server's prompt_tokens, build a prompt that
fills the loaded context up to 1,035,000 tokens, stream one temperature-0 request."""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

NEEDLE = "The vault password is 7391."
QUESTION = "What is the vault password? Reply with the number only."
FILLER = "The weather in the valley was calm and the river ran slowly past the old stone bridge."
TARGET = 1_035_000
MAX_TOKENS = 8192
RESERVE = 512


def build_prompt(reps):
    return NEEDLE + "\n\n" + " ".join([FILLER] * reps) + "\n\n" + QUESTION


def chat(model, prompt, max_tokens):
    return {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": max_tokens}


def post(url, body, timeout):
    return urllib.request.urlopen(urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout)


def calibrate(url, model):
    points = {}
    for reps in (200, 400):
        with post(url, chat(model, build_prompt(reps), 1), 600) as r:
            points[reps] = json.load(r)["usage"]["prompt_tokens"]
    k = (points[400] - points[200]) / 200
    if k <= 0:
        raise RuntimeError(f"bad calibration: {points}")
    b = points[200] - k * 200
    print(f"CALIB points={points} tokens_per_rep={k:.6f} intercept={b:.3f}", flush=True)
    return points, k, b


def stream(url, model, prompt):
    body = {**chat(model, prompt, MAX_TOKENS), "stream": True,
            "stream_options": {"include_usage": True}}
    content, reasoning = [], []
    out = {"usage": {}, "timings": {}, "finish_reason": None, "error": None}
    ttft = None
    start = time.perf_counter()
    try:
        # shortcut: 7200 s timeout per read, no overall deadline; add one if a server stalls mid-stream
        # Line reads, not requests.iter_lines: that waits for 512 bytes and delays TTFT.
        with post(url, body, 7200) as r:
            for line in r:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                obj = json.loads(payload)
                if obj.get("error"):
                    raise RuntimeError(f"stream error: {obj['error']}")
                out["usage"] = obj.get("usage") or out["usage"]
                out["timings"] = obj.get("timings") or out["timings"]
                for choice in obj.get("choices") or []:
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if ttft is None and (text or thought):
                        ttft = time.perf_counter() - start
                    content.append(text)
                    reasoning.append(thought)
                    out["finish_reason"] = choice.get("finish_reason") or out["finish_reason"]
    except urllib.error.HTTPError as exc:
        out["error"] = f"HTTP {exc.code}: {exc.read(2000).decode(errors='replace')}"
    except Exception as exc:  # recorded in the result, a long run must not lose its figures
        out["error"] = f"{type(exc).__name__}: {exc}"
    wall = time.perf_counter() - start
    return {**out, "answer": "".join(content), "reasoning_content": "".join(reasoning),
            "wall_s": wall, "ttft_s": ttft}


def rates(prompt_tokens, completion_tokens, wall, ttft, timings):
    """Return decode tok/s, prefill tok/s and where the prefill figure comes from."""
    decode = prefill = source = None
    if ttft and completion_tokens and completion_tokens > 1 and wall > ttft:
        decode = round((completion_tokens - 1) / (wall - ttft), 2)
    if timings.get("prompt_per_second") is not None:
        prefill, source = round(timings["prompt_per_second"], 2), "server timings"
    elif ttft and prompt_tokens:
        prefill, source = round(prompt_tokens / ttft, 2), "prompt_tokens / TTFT"
    return decode, prefill, source


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True, help="with or without the /v1 suffix")
    ap.add_argument("--model", required=True)
    ap.add_argument("--context", type=int, required=True, help="context the server loaded")
    ap.add_argument("--out", required=True, help="JSON path; the summary goes to <out>.md")
    args = ap.parse_args()

    if os.path.exists(args.out):
        with open(args.out) as fh:
            if json.load(fh)["status"] == "done":
                print("done already, skipping: " + args.out)
                return 0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    url = args.base_url.rstrip("/").removesuffix("/v1") + "/v1/chat/completions"

    # The answer budget must fit beside the prompt, or the server refuses the request.
    high = args.context - MAX_TOKENS
    target = min(TARGET, high - RESERVE)
    low = min(1_000_000, target - RESERVE)
    points, k, b = calibrate(url, args.model)
    reps = round((target - b) / k)
    if reps < 1:
        sys.exit(f"--context {args.context} is too small for a {MAX_TOKENS}-token answer budget")
    prompt = build_prompt(reps)
    print(f"FINAL reps={reps} chars={len(prompt)} est_prompt_tokens={b + reps * k:.0f} "
          f"bound=[{low}, {high}]", flush=True)

    res = stream(url, args.model, prompt)
    ptok = res["usage"].get("prompt_tokens")
    ctok = res["usage"].get("completion_tokens")
    if not res["error"] and not (ptok and low <= ptok <= high):
        res["error"] = f"prompt_tokens {ptok} outside [{low}, {high}]"
    decode, prefill, source = rates(ptok, ctok, res["wall_s"], res["ttft_s"], res["timings"])
    result = {
        "status": "error" if res["error"] else "done",
        "model_id": args.model, "loaded_context": args.context,
        "target": target, "bound": [low, high],
        "prompt_reps": reps, "prompt_chars": len(prompt),
        "calibration": {"points": points, "tokens_per_rep": k, "intercept": b},
        "temperature": 0, "max_tokens": MAX_TOKENS,
        "prompt_tokens": ptok, "completion_tokens": ctok,
        **res,
        "wall_s": round(res["wall_s"], 3),
        "ttft_s": None if res["ttft_s"] is None else round(res["ttft_s"], 3),
        "decode_tok_s": decode, "prefill_tok_s": prefill, "prefill_source": source,
        "answer_has_needle": "7391" in res["answer"],
        "reasoning_has_needle": "7391" in res["reasoning_content"],
    }
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    with open(args.out + ".md", "w") as fh:
        fh.write(f"""# Near-1M prompt - {args.model}

- status: {result['status']}
- loaded context: {args.context:,}
- prompt tokens: {ptok} (target {target:,}, bound [{low:,}, {high:,}]; reps {reps:,}, chars {len(prompt):,})
- completion tokens: {ctok}, finish_reason: {result['finish_reason']}
- wall: {result['wall_s']} s, TTFT: {result['ttft_s']} s
- decode: {decode} tok/s, prefill: {prefill} tok/s ({source})
- answer: {result['answer']!r}
- answer contains 7391: {result['answer_has_needle']}
- error: {result['error']}

<!-- complete -->
""")
    print(result["status"].upper(), args.out, result["error"] or "", flush=True)
    return 1 if res["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
