"""Tests for the fixed quality set runner."""
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

DRIVER = Path(__file__).resolve().parents[1] / "src" / "scripts" / "run_quality.py"
ITEMS = [
    {"id": "q01", "kind": "arithmetic", "prompt": "one", "answer": "313"},
    {"id": "q02", "kind": "fact", "prompt": "two", "answer": "Au"},
    {"id": "q03", "kind": "fact", "prompt": "three", "answer": "Paris"},
]


class MockHandler(BaseHTTPRequestHandler):
    replies = {}
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        MockHandler.requests.append((self.path, self.headers.get("Authorization"), body))
        reply = MockHandler.replies.get(body["messages"][0]["content"].split("\n")[0])
        payload = json.dumps({"choices": [{"message": {"content": reply}, "finish_reason": "length"}],
                              "usage": {"prompt_tokens": 9, "completion_tokens": 4}}).encode()
        self.send_response(200 if reply is not None else 500)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    # q01 matches as a number after an earlier ANSWER line, q02 matches case-insensitively.
    MockHandler.replies = {"one": "ANSWER: 5\nno\nANSWER: 313.0", "two": "answer: au",
                           "three": "ANSWER: Rome"}
    MockHandler.requests = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()
    httpd.server_close()


def run_driver(base_url, tmp_path, *extra):
    items = tmp_path / "items.jsonl"
    items.write_text("\n".join(json.dumps(item) for item in ITEMS))
    out = tmp_path / "out.csv"
    result = subprocess.run(
        [sys.executable, str(DRIVER), "--base-url", base_url, "--model", "mock",
         "--api-key-env", "QUALITY_TEST_KEY", "--items", str(items), "--out", str(out), *extra],
        capture_output=True, text=True, timeout=60,
        env={**os.environ, "QUALITY_TEST_KEY": "sk-test"})
    assert result.returncode == 0, result.stderr
    return list(csv.DictReader(out.open())), (tmp_path / "out.csv.md").read_text()


def test_scores_and_request_body(server, tmp_path):
    rows, summary = run_driver(server, tmp_path)
    assert list(rows[0]) == ["id", "kind", "answer", "got", "correct", "latency_s",
                             "prompt_tokens", "completion_tokens", "finish_reason"]
    assert {r["finish_reason"] for r in rows} == {"length"}
    assert [(r["id"], r["got"], r["correct"]) for r in rows] == [
        ("q01", "313.0", "1"), ("q02", "au", "1"), ("q03", "Rome", "0")]
    assert summary.startswith("DONE mock 66.7% (2/3)")
    path, auth, body = MockHandler.requests[0]
    assert (path, auth) == ("/v1/chat/completions", "Bearer sk-test")
    assert body == {
        "model": "mock", "temperature": 0, "max_tokens": 8192, "stream": False,
        "messages": [{"role": "user", "content": "one\n\nEnd with a line \"ANSWER: <value>\" "
                      "containing only the final answer."}]}


def test_reasoning_effort_is_sent_only_when_given(server, tmp_path):
    run_driver(server, tmp_path, "--reasoning-effort", "high")
    assert {body["reasoning_effort"] for _, _, body in MockHandler.requests} == {"high"}


def test_resume_keeps_the_columns_of_an_older_csv(server, tmp_path):
    old = ["id", "kind", "answer", "got", "correct", "latency_s", "prompt_tokens", "completion_tokens"]
    (tmp_path / "out.csv").write_text(",".join(old) + "\nq01,arithmetic,313,313,1,0.1,9,4\n")
    rows, summary = run_driver(server, tmp_path)
    assert [list(r) for r in rows] == [old] * 3
    assert summary.startswith("DONE mock 66.7% (2/3)")


def test_failed_item_is_retried_on_resume(server, tmp_path):
    del MockHandler.replies["two"]
    rows, summary = run_driver(server, tmp_path)
    assert [r["id"] for r in rows] == ["q01", "q03"]
    assert summary.startswith("INCOMPLETE")

    MockHandler.replies["two"] = "ANSWER: Au"
    MockHandler.requests = []
    rows, summary = run_driver(server, tmp_path)
    assert len(MockHandler.requests) == 1
    assert sorted(r["id"] for r in rows) == ["q01", "q02", "q03"]
    assert summary.startswith("DONE")


def test_items_default_sits_beside_the_script(server, tmp_path):
    script = tmp_path / "run_quality.py"
    script.write_text(DRIVER.read_text())
    (tmp_path / "quality_items.jsonl").write_text(json.dumps(ITEMS[0]))
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    result = subprocess.run(
        [sys.executable, str(script), "--base-url", server, "--model", "mock",
         "--api-key-env", "QUALITY_TEST_KEY", "--out", "out.csv"],
        capture_output=True, text=True, timeout=60, cwd=cwd,
        env={**os.environ, "QUALITY_TEST_KEY": "sk-test"})
    assert "DONE mock 100.0% (1/1)" in result.stdout, result.stderr
