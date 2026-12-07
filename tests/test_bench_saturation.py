"""Tests for the concurrency saturation benchmark driver."""
import csv
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

DRIVER = Path(__file__).resolve().parents[1] / "src" / "scripts" / "bench_saturation.py"


class MockHandler(BaseHTTPRequestHandler):
    delay = 0.05
    completion_tokens = 5
    fail_first = 0
    reasoning_only = False
    json_body = False
    hits = 0
    auth = []
    lock = threading.Lock()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        with MockHandler.lock:
            MockHandler.hits += 1
            hit = MockHandler.hits
            MockHandler.auth.append(self.headers.get("Authorization"))
        if hit <= MockHandler.fail_first:
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if MockHandler.json_body:
            payload = b'{"choices":[{"message":{"content":"tok"}}],"usage":{"completion_tokens":7}}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(MockHandler.delay)
        for _ in range(MockHandler.completion_tokens):
            if MockHandler.reasoning_only:
                self.wfile.write(b'data: {"choices":[{"delta":{"reasoning_content":"tok"}}]}\n\n')
            else:
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"tok"}}]}\n\n')
            self.wfile.flush()
            time.sleep(0.005)
        # No usage chunk when reasoning_only, so the delta counter is what is exercised.
        if not MockHandler.reasoning_only:
            self.wfile.write(("data: {\"choices\":[],\"usage\":{\"completion_tokens\":%d}}\n\n"
                              % MockHandler.completion_tokens).encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    MockHandler.hits = 0
    MockHandler.fail_first = 0
    MockHandler.reasoning_only = False
    MockHandler.json_body = False
    MockHandler.auth = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def run_driver(base_url, tmp_path, levels="1", repeats="1", extra=(), env=None):
    csv_out = tmp_path / "out.csv"
    md_out = tmp_path / "out.md"
    result = subprocess.run(
        [sys.executable, str(DRIVER), "--base-url", base_url, "--model", "mock",
         "--levels", levels, "--repeats", repeats, "--max-tokens", "8", "--timeout", "30",
         "--csv-out", str(csv_out), "--md-out", str(md_out), *extra],
        capture_output=True, text=True, timeout=120, env=env)
    return result, csv_out, md_out


def test_single_request_records_tokens(server, tmp_path):
    result, csv_out, md_out = run_driver(server, tmp_path)
    assert result.returncode == 0, result.stderr
    rows = list(csv.DictReader(csv_out.open(encoding="utf-8")))
    assert len(rows) == 1
    assert float(rows[0]["completion_tokens"]) > 0
    assert float(rows[0]["tok_per_s"]) > 0
    assert rows[0]["error"] == ""
    assert "Maximum aggregate tok/s" in md_out.read_text(encoding="utf-8")


def test_error_row_does_not_abort_other_levels(server, tmp_path):
    MockHandler.fail_first = 1
    result, csv_out, md_out = run_driver(server, tmp_path, levels="1,2")
    assert result.returncode == 1, result.stderr
    assert "1/3 requests failed" in result.stdout
    rows = list(csv.DictReader(csv_out.open(encoding="utf-8")))
    errors = [row for row in rows if row["error"]]
    assert len(errors) == 1
    assert any(row["level"] == "2" and not row["error"] for row in rows)


def test_non_stream_json_usage_is_counted(server, tmp_path):
    MockHandler.json_body = True
    result, csv_out, md_out = run_driver(server, tmp_path)
    assert result.returncode == 0, result.stderr
    rows = list(csv.DictReader(csv_out.open(encoding="utf-8")))
    assert int(rows[0]["completion_tokens"]) == 7
    assert float(rows[0]["tok_per_s"]) > 0


def test_reasoning_deltas_count_as_tokens(server, tmp_path):
    MockHandler.reasoning_only = True
    result, csv_out, md_out = run_driver(server, tmp_path)
    assert result.returncode == 0, result.stderr
    rows = list(csv.DictReader(csv_out.open(encoding="utf-8")))
    assert int(rows[0]["completion_tokens"]) == MockHandler.completion_tokens
    assert float(rows[0]["tok_per_s"]) > 0
    assert rows[0]["ttft_s"] != ""


def test_api_key_env_sends_bearer_header(server, tmp_path):
    env = {**os.environ, "BENCH_TEST_KEY": "sk-test-secret"}
    result, csv_out, md_out = run_driver(server, tmp_path, extra=("--api-key-env", "BENCH_TEST_KEY"),
                                         env=env)
    assert result.returncode == 0, result.stderr
    assert MockHandler.auth == ["Bearer sk-test-secret"]
    written = result.stdout + result.stderr + csv_out.read_text() + md_out.read_text()
    assert "sk-test-secret" not in written
    MockHandler.auth = []
    result, csv_out, md_out = run_driver(server, tmp_path, env=env)
    assert result.returncode == 0, result.stderr
    assert MockHandler.auth == [None]
