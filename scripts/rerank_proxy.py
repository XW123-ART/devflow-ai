"""Local adapter: translate OpenAI-compatible /reranks requests to DashScope native rerank API.

The app calls POST {RERANK_BASE_URL}/reranks with:
    {"model": ..., "query": ..., "documents": [...], "top_n": N, "instruct": ...}
DashScope native endpoint expects:
    {"model": ..., "input": {"query": ..., "documents": [...]},
     "parameters": {"top_n": N, "return_documents": true}}

DashScope's native response (output.results with index + relevance_score) is already
the shape the app parses, so it is passed through unchanged.

No project source files are modified. The API key is read from the project .env.
"""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

UPSTREAM = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
LISTEN_HOST = "127.0.0.1"
LISTEN_PORT = 8899


def load_dashscope_key() -> str:
    """Read DASHSCOPE_API_KEY from environment or the project .env (no source edits)."""
    env_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if env_key:
        return env_key
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line.startswith("DASHSCOPE_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


DASH_KEY = load_dashscope_key()


class RerankHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if not DASH_KEY:
            self._send(500, {"error": "DASHSCOPE_API_KEY not configured"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            query = payload.get("query", "")
            documents = payload.get("documents", [])
            top_n = payload.get("top_n", len(documents))
            model = payload.get("model", "qwen3-rerank")

            native = {
                "model": model,
                "input": {"query": query, "documents": documents},
                "parameters": {"top_n": top_n, "return_documents": True},
            }
            req = Request(
                UPSTREAM,
                data=json.dumps(native).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {DASH_KEY}",
                },
                method="POST",
            )
            with urlopen(req, timeout=60) as resp:
                body = resp.read()
            self._send(200, raw=body)
        except Exception as exc:  # noqa: BLE001 - surface upstream errors to the app
            self._send(502, {"error": f"{type(exc).__name__}: {exc}"})

    def do_GET(self):
        self._send(200, {"status": "ok", "service": "rerank-proxy", "upstream": UPSTREAM})

    def _send(self, status, obj=None, raw=None):
        if raw is None:
            raw = json.dumps(obj or {}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt, *args):
        pass  # keep logs quiet; app already records rerank trace


if __name__ == "__main__":
    print(f"rerank-proxy listening on http://{LISTEN_HOST}:{LISTEN_PORT}")
    print(f"key loaded: {bool(DASH_KEY)}")
    ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), RerankHandler).serve_forever()
