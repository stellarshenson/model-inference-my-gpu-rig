"""Repeatable codegen benchmark (E30): an OpenAI-compatible endpoint writes a JupyterLab hello-world
extension with animations from frozen prompts (codegen_task/); one request at a time, fixed seed, sampling
from the server's defaults (the checkpoint's generation_config) unless overridden; greedy decoding loops in reasoning.
Measures prefill, time-to-first-token and decode tok/s from stream timestamps, writes the generated files
to a temp folder and scores them against a fixed checklist, so every engine and model gets the same task."""
import json, re, time, hashlib, argparse, statistics
from pathlib import Path

import requests

TASK_DIR = Path(__file__).parent / "codegen_task"
FILE_RE = re.compile(r"^=== FILE: (.+?) ===\n(.*?)^=== END FILE ===", re.S | re.M)


def checks(files):
    pkg = files.get("package.json", "")
    try:
        pkg_ok = "jupyterlab" in json.loads(pkg)
    except ValueError:
        pkg_ok = False
    css = files.get("style/base.css", "") + files.get("style/index.css", "")
    return {"package_json_valid": pkg_ok,
            "pyproject_toml": "pyproject.toml" in files,
            "index_ts_plugin": "JupyterFrontEndPlugin" in files.get("src/index.ts", ""),
            "css_keyframes": "@keyframes" in css,
            "reduced_motion": "prefers-reduced-motion" in css}


def one_run(url, model, system, task, max_tokens, seed, sampling, out_dir, timeout=3600):
    body = {"model": model, "seed": seed, "max_tokens": max_tokens, "stream": True, **sampling,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": task}]}
    t0 = time.perf_counter()
    stamps, content, reasoning, usage, finish = [], [], [], None, None
    with requests.post(f"{url}/v1/chat/completions", json=body, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                delta = c.get("delta") or {}
                text, think = delta.get("content"), delta.get("reasoning") or delta.get("reasoning_content")
                if text or think:
                    stamps.append(time.perf_counter())
                    content.append(text or "")
                    reasoning.append(think or "")
                finish = c.get("finish_reason") or finish
    content, reasoning = "".join(content), "".join(reasoning)
    files = {p.strip(): body for p, body in FILE_RE.findall(content)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "response.md").write_text(content)
    (out_dir / "reasoning.md").write_text(reasoning)
    for p, text in files.items():
        dest = (out_dir / "extension" / p).resolve()
        if (out_dir / "extension").resolve() in dest.parents:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text)
    n = usage["completion_tokens"]
    ttft = stamps[0] - t0
    details = usage.get("completion_tokens_details") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    score = checks(files)
    return {"prompt_tokens": usage["prompt_tokens"], "cached_prompt_tokens": cached, "ttft_s": ttft,
            "prefill_tok_s": usage["prompt_tokens"] / ttft, "completion_tokens": n,
            "reasoning_tokens": details.get("reasoning_tokens"), "finish_reason": finish,
            "decode_tok_s": (n - 1) / (stamps[-1] - stamps[0]), "e2e_s": stamps[-1] - t0,
            "files_written": sorted(files), "checks": score, "checks_passed": sum(score.values()),
            "out_dir": str(out_dir)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=None, help="omit to use the server default")
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--reasoning-effort", default=None, help="omit to use the server default")
    ap.add_argument("--work-dir", default="tmp/codegen-bench")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    system, task = (TASK_DIR / "system_skill.md").read_text(), (TASK_DIR / "task.md").read_text()
    sampling = {k: v for k, v in {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k,
                                  "reasoning_effort": a.reasoning_effort}.items() if v is not None}
    rec = {"label": a.label, "model": a.model, "url": a.url, "concurrency": 1, "sampling": sampling or "server default",
           "seed": a.seed, "max_tokens": a.max_tokens,
           "prompt_sha256": hashlib.sha256((system + task).encode()).hexdigest(), "runs": []}
    for i in range(1, a.repeats + 1):
        run = one_run(a.url, a.model, system, task, a.max_tokens, a.seed, sampling, Path(a.work_dir) / a.label / f"run{i}")
        rec["runs"].append(run)
        rec["decode_tok_s_median"] = statistics.median(r["decode_tok_s"] for r in rec["runs"])
        json.dump(rec, open(a.out, "w"), indent=1)
        print(f"[{a.label}] run {i}: prompt {run['prompt_tokens']} (cached {run['cached_prompt_tokens']})  "
              f"ttft {run['ttft_s']:.2f} s  gen {run['completion_tokens']} (reasoning {run['reasoning_tokens']})  "
              f"decode {run['decode_tok_s']:.1f} tok/s  e2e {run['e2e_s']:.0f} s  finish {run['finish_reason']}  "
              f"files {len(run['files_written'])}  checks {run['checks_passed']}/5", flush=True)
    print(f"[{a.label}] median decode {rec['decode_tok_s_median']:.1f} tok/s over {a.repeats} runs", flush=True)


if __name__ == "__main__":
    main()
