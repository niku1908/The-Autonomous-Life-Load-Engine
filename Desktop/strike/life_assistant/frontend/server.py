from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
AGENT_DIR = ROOT_DIR
HOST = "127.0.0.1"
PORT = 8080


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = str(raw_line or "").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        clean_key = key.strip()
        clean_value = value.strip().strip('"').strip("'").strip()
        if clean_key:
            os.environ[clean_key] = clean_value


_load_env_file(AGENT_DIR / ".env")

if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from agent import LifeAssistantAgent  # noqa: E402


AGENT = LifeAssistantAgent()
AGENT_LOCK = threading.Lock()


def ask_agent(message: str) -> str:
    text = str(message or "").strip()
    if not text:
        return "Please enter a message."

    # Suppress all backend logging/prints for UI cleanliness.
    AGENT._log = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    with AGENT_LOCK:
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            response = AGENT.respond(text)
    return str(response or "").strip() or "No response."


class ChatHandler(BaseHTTPRequestHandler):
    server_version = "LifeAssistantUI/1.0"

    def _json_response(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, filepath: Path) -> None:
        if not filepath.exists() or not filepath.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return

        suffix = filepath.suffix.lower()
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
        }.get(suffix, "application/octet-stream")

        data = filepath.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._serve_file(STATIC_DIR / "index.html")
            return

        if self.path.startswith("/static/"):
            local_path = self.path.replace("/static/", "", 1)
            self._serve_file(STATIC_DIR / local_path)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/chat":
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return

        length = int(self.headers.get("Content-Length", "0") or 0)
        raw_body = self.rfile.read(length)
        try:
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except json.JSONDecodeError:
            self._json_response({"error": "Invalid JSON payload."}, status=HTTPStatus.BAD_REQUEST)
            return

        message = str(payload.get("message", "")).strip()
        if not message:
            self._json_response({"error": "Message is required."}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            reply = ask_agent(message)
            self._json_response({"reply": reply}, status=HTTPStatus.OK)
        except Exception as exc:  # pragma: no cover
            self._json_response({"error": f"Server error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def run() -> None:
    server = ThreadingHTTPServer((HOST, PORT), ChatHandler)
    print(f"Life Assistant UI running at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    run()
