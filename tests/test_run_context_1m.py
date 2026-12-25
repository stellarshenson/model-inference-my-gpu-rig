"""Tests for the near-1M prompt runner."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

DRIVER = Path(__file__).resolve().parents[1] / "src" / "scripts" / "run_context_1m.py"
FILLER = "The weather in the valley was calm and the river ran slowly past the old stone bridge."


class MockHandler(BaseHTTPRequestHandler):
    timings = None
    reasoning_field = "reasoning_content"
    truncate_to = None
    stream_error = False
    refuse = False
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        MockHandler.requests.append((self.path, body))
        tokens = 26 + 18 * body["messages"][0]["content"].count(FILLER)
        if MockHandler.refuse and body.get("stream"):
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"maximum context length exceeded")
            return
        self.send_response(200)
        if not body.get("stream"):
            payload = json.dumps({"usage": {"prompt_tokens": tokens}}).encode()
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(0.05)
        self.event({"choices": [{"delta": {MockHandler.reasoning_field: "hm \u0145"}}]})
        time.sleep(0.05)
        if MockHandler.stream_error:
            self.event({"error": {"message": "out of memory"}})
            return
        self.event({"choices": [{"delta": {"content": "7391"}, "finish_reason": "stop"}]})
        last = {"choices": [], "usage": {"prompt_tokens": MockHandler.truncate_to or tokens,
                                         "completion_tokens": 11}}
        if MockHandler.timings:
            last["timings"] = MockHandler.timings
        self.event(last)
        self.wfile.write(b"data: [DONE]\n\n")

    def event(self, obj):
        self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
        self.wfile.flush()

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    MockHandler.timings = None
    MockHandler.reasoning_field = "reasoning_content"
    MockHandler.truncate_to = None
    MockHandler.stream_error = False
    MockHandler.refuse = False
    MockHandler.requests = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def run_driver(base_url, tmp_path, context):
    out = tmp_path / "out.json"
    result = subprocess.run(
        [sys.executable, str(DRIVER), "--base-url", base_url, "--model", "mock",
         "--context", str(context), "--out", str(out)],
        capture_output=True, text=True, timeout=120)
    return result, json.loads(out.read_text()) if out.exists() else None


def test_full_context_prompt_and_figures(server, tmp_path):
    MockHandler.timings = {"prompt_per_second": 1153.214}
    result, data = run_driver(server + "/v1", tmp_path, 1_048_576)
    assert result.returncode == 0, result.stderr
    assert data["status"] == "done"
    assert abs(data["prompt_tokens"] - 1_035_000) <= 9
    assert data["answer"] == "7391" and data["answer_has_needle"]
    assert data["reasoning_content"] == "hm \u0145"
    assert 0 < data["ttft_s"] < data["wall_s"]
    assert data["decode_tok_s"] > 0
    assert (data["prefill_tok_s"], data["prefill_source"]) == (1153.21, "server timings")
    path, body = MockHandler.requests[-1]
    assert path == "/v1/chat/completions"
    assert (body["temperature"], body["max_tokens"], body["stream"]) == (0, 8192, True)
    prompt = body["messages"][0]["content"]
    assert prompt.startswith("The vault password is 7391.\n\n")
    assert prompt.endswith("\n\nWhat is the vault password? Reply with the number only.")
    assert "answer contains 7391: True" in (tmp_path / "out.json.md").read_text()


def test_fallback_context_leaves_room_for_the_answer(server, tmp_path):
    MockHandler.reasoning_field = "reasoning"
    result, data = run_driver(server, tmp_path, 32_768)
    assert result.returncode == 0, result.stderr
    assert data["prompt_tokens"] + data["max_tokens"] <= 32_768
    assert data["reasoning_content"] == "hm \u0145"
    assert data["prefill_source"] == "prompt_tokens / TTFT"


def test_truncated_prompt_is_an_error_and_is_retried(server, tmp_path):
    MockHandler.truncate_to = 4096
    result, data = run_driver(server, tmp_path, 32_768)
    assert result.returncode == 1
    assert data["status"] == "error" and "4096 outside" in data["error"]

    MockHandler.truncate_to = None
    result, data = run_driver(server, tmp_path, 32_768)
    assert result.returncode == 0 and data["status"] == "done"
    MockHandler.requests = []
    result, data = run_driver(server, tmp_path, 32_768)
    assert result.returncode == 0 and MockHandler.requests == []


def test_stream_error_is_recorded(server, tmp_path):
    MockHandler.stream_error = True
    result, data = run_driver(server, tmp_path, 32_768)
    assert result.returncode == 1
    assert "out of memory" in data["error"]
    assert data["ttft_s"] > 0


def test_http_error_body_is_recorded(server, tmp_path):
    MockHandler.refuse = True
    result, data = run_driver(server, tmp_path, 32_768)
    assert result.returncode == 1
    assert data["error"] == "HTTP 400: maximum context length exceeded"


def test_context_too_small(server, tmp_path):
    result, data = run_driver(server, tmp_path, 8_192)
    assert result.returncode == 1 and data is None
    assert "too small" in result.stderr


def test_rates_reproduce_recorded_figures():
    spec = importlib.util.spec_from_file_location("run_context_1m", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Qwen4 FP8 on vLLM, E02-H24: 17,375.5 tok/s prefill.
    decode, prefill, _ = module.rates(1_034_992, 27, 59.672, 59.566, {})
    assert prefill == pytest.approx(17375.5, abs=0.1)
    assert decode == pytest.approx(246.04, rel=0.01)
    assert module.rates(100, 1, 2.0, 1.0, {})[0] is None
    assert module.rates(None, None, 2.0, None, {}) == (None, None, None)
