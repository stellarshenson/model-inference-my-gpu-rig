"""Agentic codegen benchmark (E30; spec in docs/experiments/e30-agentic-codegen-benchmark-spec.md): runs the Harbor task
codegen_task/harbor/jupyterlab-hello-anim with the Meta-Harness Terminal-Bench agent or Qwen Code against an
OpenAI-compatible endpoint, one trial at a time, and records the verifier reward, the agent's token counts and the vLLM
/metrics deltas (FreeToken /v1/stats request and token totals when the server has no /metrics)."""
import json, os, subprocess, time, argparse, statistics, tomllib, urllib.error, urllib.request
from pathlib import Path

from qbench_screenshot import MISSING, VENV, take as take_screenshot

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
TASK = SCRIPTS / "codegen_task/harbor/jupyterlab-hello-anim"
COUNTERS = ("vllm:generation_tokens_total", "vllm:prompt_tokens_total", "vllm:prompt_tokens_cached_total",
            "vllm:request_success_total", "vllm:request_prefill_time_seconds_sum", "vllm:request_decode_time_seconds_sum")
AGENTS = {"metaharness": "meta-harness-tbench2-artifact AgentHarness",
          "metaharness-write": "meta-harness-tbench2-artifact AgentHarness with a write_file tool and max_tokens/presence_penalty on every request (harbor_metaharness_write.py)",
          "qwen-code": "Qwen Code 0.23.3 (Harbor qwen-coder, offline install)",
          "dsh": "DeepSeek Harness 0.1.5-rc.1 headless profile with max_tokens on every request (harbor_dsh_offline.py, offline install)"}


def scrape(url):
    totals = dict.fromkeys(COUNTERS, 0.0)
    try:
        body = urllib.request.urlopen(f"{url}/metrics", timeout=10).read().decode()
    except urllib.error.HTTPError:
        # FreeToken has no Prometheus endpoint; /v1/stats carries no cached-token or decode-time totals
        try:
            req = json.loads(urllib.request.urlopen(f"{url}/v1/stats", timeout=10).read())["requests"]
        except urllib.error.HTTPError:  # neither endpoint (hosted API behind openai_relay.py): counters stay 0
            return totals
        totals.update({"vllm:request_success_total": req["completed"], "vllm:prompt_tokens_total": req["prompt_tokens_total"],
                       "vllm:generation_tokens_total": req["completion_tokens_total"]})
        return totals
    for line in body.splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in totals:
            totals[name] += float(line.rsplit(" ", 1)[1])
    return totals


def one_trial(a, job):
    # the Meta-Harness agent calls the model from this host; Qwen Code and DeepSeek Harness run inside the task container
    agent_url = a.agent_url or a.url
    if a.agent == "qwen-code":
        agent_args = ["--agent-import-path", "harbor_qwen_code_offline:OfflineQwenCode", "-m", a.model,
                      "--ak", f"base_url={agent_url}/v1", "--ak", "api_key=local"]
    elif a.agent == "dsh":
        agent_args = ["--agent-import-path", "harbor_dsh_offline:OfflineDeepSeekHarness", "-m", a.model,
                      "--ak", f"base_url={agent_url}/v1", "--ak", f"max_tokens={a.max_output}",
                      "--ak", f"context_window={a.context}"]
    else:
        import_path = "harbor_metaharness_write:WriteFileAgentHarness" if a.agent == "metaharness-write" else "agent:AgentHarness"
        agent_args = ["--agent-import-path", import_path, "-m", f"openai/{a.model}",
                      "--ak", f"api_base={agent_url}/v1", "--ak", f"temperature={a.temperature}",
                      "--ak", "model_info=" + json.dumps({"max_input_tokens": a.context, "max_output_tokens": a.max_output,
                                                          "input_cost_per_token": 0, "output_cost_per_token": 0})]
        if a.max_turns:
            agent_args += ["--ak", f"max_turns={a.max_turns}"]
    cmd = [a.harbor, "run", "-p", a.task, "--environment-import-path", a.environment, *agent_args,
           "-n", "1", "-k", "1", "-o", a.jobs_dir, "--job-name", job, "-q"]
    if a.agent_timeout:
        task_timeout = tomllib.loads((Path(a.task) / "task.toml").read_text())["agent"]["timeout_sec"]
        cmd += ["--agent-timeout-multiplier", str(a.agent_timeout / task_timeout)]
    env = {**os.environ, "PYTHONPATH": f"{a.agent_dir}:{SCRIPTS}", "OPENAI_API_KEY": "local",
           "QBENCH_MAX_TOKENS": str(a.max_output), "QBENCH_PRESENCE_PENALTY": str(a.presence_penalty)}
    before, t0 = scrape(a.url), time.time()
    with open(Path(a.jobs_dir) / f"{job}.log", "w") as log:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    wall, after = time.time() - t0, scrape(a.url)
    d = {k.split(":", 1)[1]: after[k] - before[k] for k in COUNTERS}
    trial = next(p for p in (Path(a.jobs_dir) / job).glob("*/result.json"))
    res = json.loads(trial.read_text())
    reward_json = trial.parent / "verifier" / "reward.json"
    agent = res.get("agent_result") or {}
    exc = res.get("exception_info") or {}
    return {"job": job, "harbor_exit": rc, "wall_s": wall,
            "reward": ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward"),
            "verifier": json.loads(reward_json.read_text()) if reward_json.is_file() else None,
            "exception": exc.get("exception_type"), "agent_input_tokens": agent.get("n_input_tokens"),
            "agent_output_tokens": agent.get("n_output_tokens"), "server_requests": d["request_success_total"],
            "server_prompt_tokens": d["prompt_tokens_total"], "server_cached_prompt_tokens": d["prompt_tokens_cached_total"],
            "server_generation_tokens": d["generation_tokens_total"],
            "decode_tok_s": d["generation_tokens_total"] / d["request_decode_time_seconds_sum"]
            if d["request_decode_time_seconds_sum"] else None,
            "prefill_tok_s": (d["prompt_tokens_total"] - d["prompt_tokens_cached_total"]) / d["request_prefill_time_seconds_sum"]
            if d["request_prefill_time_seconds_sum"] else None,
            "trial_dir": str(trial.parent), **take_screenshot(trial.parent)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8011", help="server as seen from this host (metrics)")
    ap.add_argument("--agent", choices=sorted(AGENTS), default="metaharness-write")
    ap.add_argument("--agent-url", default=None, help="server as seen by the agent; Qwen Code needs an address the task container reaches")
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", default=str(TASK), help="Harbor task directory")
    ap.add_argument("--agent-timeout", type=float, default=None, help="agent timeout in s; default the task.toml value")
    ap.add_argument("--label", required=True)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=None, help="omit to run until the agent announces it is finished")
    ap.add_argument("--temperature", type=float, default=1.0, help="checkpoint generation_config default")
    ap.add_argument("--context", type=int, default=262144)
    ap.add_argument("--max-output", type=int, default=65536, help="max_tokens of every agent request (metaharness-write, dsh)")
    ap.add_argument("--presence-penalty", type=float, default=1.0, help="presence_penalty of every agent request (metaharness-write)")
    ap.add_argument("--harbor", default=str(ROOT / ".venv-agent/bin/harbor"))
    ap.add_argument("--agent-dir", default=str(ROOT / "tmp/agent-bench/meta-harness-tbench2-artifact"))
    ap.add_argument("--environment", default="harbor_docker_api_env:DockerApiEnvironment")
    ap.add_argument("--jobs-dir", default=str(ROOT / "tmp/agent-bench/jobs"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.jobs_dir).mkdir(parents=True, exist_ok=True)
    if not (VENV / "bin/python").exists():
        print(f"no screenshots in this run: {MISSING}", flush=True)

    rec = {"label": a.label, "model": a.model, "url": a.url, "agent": AGENTS[a.agent], "task": a.task,
           "agent_timeout": a.agent_timeout,
           "environment": a.environment, "temperature": a.temperature, "max_turns": a.max_turns,
           "max_tokens": a.max_output, "presence_penalty": a.presence_penalty if a.agent == "metaharness-write" else None,
           "trials": []}
    for i in range(1, a.repeats + 1):
        t = one_trial(a, f"{a.label}-run{i}-{time.strftime('%Y%m%d-%H%M%S')}")
        rec["trials"].append(t)
        rec["pass_rate"] = sum(1 for x in rec["trials"] if x["reward"] == 1) / len(rec["trials"])
        rates = [x["decode_tok_s"] for x in rec["trials"] if x["decode_tok_s"]]
        rec["decode_tok_s_median"] = statistics.median(rates) if rates else None
        json.dump(rec, open(a.out, "w"), indent=1)
        print(f"[{a.label}] trial {i}: reward {t['reward']}  exception {t['exception']}  wall {t['wall_s']:.0f} s  "
              f"requests {t['server_requests']:.0f}  prompt {t['server_prompt_tokens']:.0f} "
              f"(cached {t['server_cached_prompt_tokens']:.0f})  gen {t['server_generation_tokens']:.0f}  "
              f"decode {t['decode_tok_s'] or 0:.1f} tok/s  prefill {t['prefill_tok_s'] or 0:.0f} tok/s", flush=True)
    print(f"[{a.label}] pass rate {rec['pass_rate']:.2f}, median decode {rec['decode_tok_s_median']} tok/s", flush=True)


if __name__ == "__main__":
    main()
