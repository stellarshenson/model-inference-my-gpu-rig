"""OpenAI-compatible relay for agent benchmarks whose agent runs inside a task container (E31-H145).

A task container reaches only the workstation, so both arms of an agent comparison send their requests here:
the relay forwards each request to --upstream (the hosted API, or a local server bound to 127.0.0.1), streaming
the reply back unchanged. It adds two things on the host side:
- the upstream API key, read from the environment variable --key-env, so the key never enters the container
- --temperature, written into every JSON request body, because the agent (dsh) sends no temperature
Clients must send 'Authorization: Bearer <value of --token-env>'; the relay listens on the shared workstation
network, so without this check any host on it could spend the upstream key.
One log line per request carries the sampling fields and the status only, never message content or a key.
Usage: DEEPSEEK_AUTH_TOKEN=... RELAY_TOKEN=... python3 openai_relay.py --listen <host-address>:8091 \
  --upstream https://api.deepseek.com --key-env DEEPSEEK_AUTH_TOKEN --token-env RELAY_TOKEN --temperature 0
"""
import argparse, http.client, json, os, sys, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "host", "authorization", "accept-encoding"}


def make_handler(a, key, token):
    up = urllib.parse.urlsplit(a.upstream)
    conn_cls = http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection

    class Relay(BaseHTTPRequestHandler):
        def log_message(self, *args):  # the per-request line below replaces the default access log
            pass

        def relay(self):
            t0 = time.time()
            if self.headers.get("Authorization") != f"Bearer {token}":
                self.send_error(401)
                return
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            info = {}
            if body and self.headers.get("Content-Type", "").startswith("application/json"):
                req = json.loads(body)
                info = {"model": req.get("model"), "client_temperature": req.get("temperature"),
                        "max_tokens": req.get("max_tokens", req.get("max_completion_tokens")), "stream": req.get("stream"),
                        "tools": len(req.get("tools") or [])}
                if a.temperature is not None:
                    req["temperature"] = a.temperature
                info["temperature"] = req.get("temperature")
                body = json.dumps(req).encode()
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            headers["Content-Length"] = str(len(body))
            if key:
                headers["Authorization"] = f"Bearer {key}"
            conn = conn_cls(up.netloc, timeout=a.timeout)
            status = None
            try:
                conn.request(self.command, up.path.rstrip("/") + self.path, body=body or None, headers=headers)
                resp = conn.getresponse()
                status = resp.status
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()
                while chunk := resp.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            finally:
                conn.close()
                line = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "method": self.command, "path": self.path,
                        "status": status, "s": round(time.time() - t0, 2), **info}
                with open(a.log, "a") as fh:
                    fh.write(json.dumps(line) + "\n")

        do_GET = do_POST = relay

    return Relay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", required=True, help="host:port the task container reaches")
    ap.add_argument("--upstream", required=True, help="base URL without /v1, e.g. https://api.deepseek.com")
    ap.add_argument("--key-env", default=None, help="environment variable holding the upstream API key")
    ap.add_argument("--token-env", required=True, help="environment variable holding the token clients must send")
    ap.add_argument("--temperature", type=float, default=None, help="written into every request body")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds without upstream data before a request fails")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    key = os.environ[a.key_env] if a.key_env else None
    token = os.environ[a.token_env]
    host, port = a.listen.rsplit(":", 1)
    print(f"relay {a.listen} -> {a.upstream} temperature={a.temperature} key={'yes' if key else 'no'}", file=sys.stderr, flush=True)
    ThreadingHTTPServer((host, int(port)), make_handler(a, key, token)).serve_forever()


if __name__ == "__main__":
    main()
