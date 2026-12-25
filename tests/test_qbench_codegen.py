"""Tests for the request body of the codegen benchmark."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading

DRIVER = Path(__file__).resolve().parents[1] / "src" / "scripts" / "qbench_codegen.py"
BODIES = []


class MockHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        BODIES.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.end_headers()
        for chunk in ({"choices": [{"delta": {"content": "a"}}]},
                      {"choices": [{"delta": {"content": "b"}, "finish_reason": "stop"}]},
                      {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2}}):
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()

    def log_message(self, *args):
        pass


def test_reasoning_effort_is_sent_and_recorded_only_when_given(tmp_path):
    httpd = HTTPServer(("127.0.0.1", 0), MockHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    out = tmp_path / "out.json"
    recorded = []
    for extra in ([], ["--reasoning-effort", "high"]):
        result = subprocess.run(
            [sys.executable, str(DRIVER), "--url", f"http://127.0.0.1:{httpd.server_address[1]}",
             "--model", "mock", "--label", "t", "--work-dir", str(tmp_path), "--out", str(out), *extra],
            capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
        recorded.append(json.loads(out.read_text())["sampling"])
    httpd.shutdown()
    httpd.server_close()
    plain, effort = BODIES
    assert set(plain) == {"model", "seed", "max_tokens", "stream", "stream_options", "messages"}
    assert effort == {**plain, "reasoning_effort": "high"}
    assert recorded == ["server default", {"reasoning_effort": "high"}]
