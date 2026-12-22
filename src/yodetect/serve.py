"""A small local server, so the website tool (or any page you trust) can use the BERT engine that lives on your computer.

    yo-detect serve                      # listens on 127.0.0.1:8765 only
    yo-detect serve --allow-origin https://example.org

Only your own computer can reach it (it binds to 127.0.0.1), and only pages from the allowed origins may read its answers. The text you send
never leaves your machine. The model is loaded the first time it is needed.

    GET  /health    -> {"ok": true, "version": ..., "model": ..., "bert_ready": bool}
    POST /analyze   {"text": "...", "engine": "signals" | "bert" | "both", "min_words": 80}  -> the same JSON as `yo-detect analyze --format json`
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional, Sequence

from . import __version__
from .bert import MODEL_ID, BertEngine, EngineUnavailable
from .models import MODEL_ENGINES
from .report import ENGINES, analyze, to_json

DEFAULT_ORIGINS = ("https://yogeshsn.com.np", "https://www.yogeshsn.com.np", "http://localhost:1316", "http://127.0.0.1:1316")
MAX_BODY = 2 * 1024 * 1024


def make_server(host: str = "127.0.0.1", port: int = 8765, origins: Sequence[str] = DEFAULT_ORIGINS,
                bert: Optional[BertEngine] = None, models: Optional[dict] = None) -> ThreadingHTTPServer:
    allowed = {o.rstrip("/") for o in origins}
    engine = bert or BertEngine()
    extra = models if models is not None else {n: MODEL_ENGINES[n]() for n in ("desklib", "e5")}
    state = {"bert_ready": False}

    class Handler(BaseHTTPRequestHandler):
        server_version = f"yo-detect/{__version__}"

        def log_message(self, fmt, *args):          # keep the console quiet; the text is private
            pass

        def _cors(self) -> None:
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if origin in allowed:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Allow-Private-Network", "true")
                self.send_header("Access-Control-Max-Age", "600")

        def _send(self, code: int, payload: object) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _origin_ok(self) -> bool:
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return origin == "" or origin in allowed       # no Origin: a command-line tool, not a web page

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path.split("?")[0] != "/health":
                return self._send(404, {"error": "Not found. Use /health or POST /analyze."})
            if not self._origin_ok():
                return self._send(403, {"error": "This page is not allowed to use the local detector."})
            self._send(200, {"ok": True, "version": __version__, "model": engine.model_name, "bert_ready": state["bert_ready"], "engines": list(ENGINES)})

        def do_POST(self) -> None:
            if self.path.split("?")[0] != "/analyze":
                return self._send(404, {"error": "Not found. Use /health or POST /analyze."})
            if not self._origin_ok():
                return self._send(403, {"error": "This page is not allowed to use the local detector."})
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._send(400, {"error": "Bad Content-Length."})
            if n <= 0 or n > MAX_BODY:
                return self._send(413 if n > MAX_BODY else 400, {"error": f"Send between 1 byte and {MAX_BODY // 1024 // 1024} MB of JSON."})
            try:
                data = json.loads(self.rfile.read(n).decode("utf-8"))
                text = data["text"]
                eng = data.get("engine", "bert")
                min_words = int(data.get("min_words", 80))
                if not isinstance(text, str) or eng not in ENGINES:
                    raise ValueError
            except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                return self._send(400, {"error": 'Send JSON like {"text": "...", "engine": "bert"}. Engines: ' + ", ".join(ENGINES) + "."})
            try:
                result = analyze(text, engine=eng, bert=engine, min_words=min_words, models=extra)
            except EngineUnavailable as exc:
                return self._send(503, {"error": str(exc)})
            if eng in ("bert", "both"):
                state["bert_ready"] = True
            self._send(200, result.to_dict())

    return ThreadingHTTPServer((host, port), Handler)


def serve(host: str = "127.0.0.1", port: int = 8765, origins: Sequence[str] = DEFAULT_ORIGINS, model: str = MODEL_ID,
          device: Optional[str] = None) -> None:
    server = make_server(host, port, origins, BertEngine(model_name=model, device=device),
                         {n: MODEL_ENGINES[n](device=device) for n in ("desklib", "e5")})
    print(f"Yo AI Detect is listening on http://{host}:{port}  (only this computer can connect)")
    print("Allowed web pages: " + ", ".join(sorted(origins)))
    print("Leave this window open while you use the website tool. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
