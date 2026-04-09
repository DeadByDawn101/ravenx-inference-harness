#!/usr/bin/env python3
"""
RavenX Local Inference Server
===============================
OpenAI-compatible API server for RavenX mlx-lm models with optional
TriAttention KV compression. Drop-in replacement for OpenAI endpoints.

Works with OpenClaw's custom provider feature — point it at this server.

Usage:
  # Start server
  python serve.py --model deadbydawn101/gemma-4-E4B-mlx-4bit

  # With TriAttention compression
  python serve.py --model deadbydawn101/gemma-4-E4B-mlx-4bit \\
    --triattention --kv-budget 2048

  # Point OpenClaw at it:
  # Add custom provider → http://localhost:8765/v1

  # Test it:
  curl http://localhost:8765/v1/chat/completions \\
    -H "Content-Type: application/json" \\
    -d '{"model":"ravenx","messages":[{"role":"user","content":"Hello"}]}'

Author: RavenX AI — April 2026
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Iterator


# ── global model state ────────────────────────────────────────────────────────
_model = None
_tokenizer = None
_model_id = None
_triattention_active = False


def load_model(model_id: str, triattention: bool, kv_budget: int, stats_path: str | None):
    global _model, _tokenizer, _model_id, _triattention_active
    try:
        import mlx_lm
    except ImportError:
        print("ERROR: mlx-lm not installed. Run: pip install mlx-lm", file=sys.stderr)
        sys.exit(1)

    print(f"[ravenx-serve] Loading {model_id} ...", file=sys.stderr)
    _model, _tokenizer = mlx_lm.load(model_id)
    _model_id = model_id

    if triattention:
        try:
            from triattention.mlx import apply_triattention_mlx
            apply_triattention_mlx(_model, stats_path=stats_path, kv_budget=kv_budget)
            _triattention_active = True
            print(f"[ravenx-serve] TriAttention active (budget={kv_budget})", file=sys.stderr)
        except Exception as e:
            print(f"[ravenx-serve] TriAttention unavailable: {e}", file=sys.stderr)

    print(f"[ravenx-serve] ✅ Ready — model: {model_id}", file=sys.stderr)


def stream_tokens(prompt: str, max_tokens: int, temp: float, top_p: float) -> Iterator[str]:
    import mlx_lm
    for token in mlx_lm.stream_generate(
        _model, _tokenizer, prompt=prompt,
        max_tokens=max_tokens, temp=temp, top_p=top_p,
    ):
        yield token.text if hasattr(token, "text") else str(token)


# ── HTTP handler ─────────────────────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # suppress default access log

    def send_json(self, data: dict, status: int = 200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_sse_chunk(self, data: dict):
        chunk = f"data: {json.dumps(data)}\n\n".encode()
        self.wfile.write(chunk)
        self.wfile.flush()

    def do_GET(self):
        if self.path == "/health":
            self.send_json({"status": "ok", "model": _model_id, "triattention": _triattention_active})
        elif self.path == "/v1/models":
            self.send_json({"object": "list", "data": [
                {"id": "ravenx", "object": "model", "created": int(time.time()), "owned_by": "ravenx-ai"}
            ]})
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))

        if self.path == "/v1/chat/completions":
            self._handle_chat(body)
        else:
            self.send_json({"error": "not found"}, 404)

    def _handle_chat(self, body: dict):
        messages = body.get("messages", [])
        max_tokens = body.get("max_tokens", 1024)
        temp = body.get("temperature", 0.6)
        top_p = body.get("top_p", 0.95)
        stream = body.get("stream", False)
        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        # Build prompt from messages
        if _tokenizer and hasattr(_tokenizer, "apply_chat_template"):
            prompt = _tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            for chunk_text in stream_tokens(prompt, max_tokens, temp, top_p):
                self.send_sse_chunk({
                    "id": request_id, "object": "chat.completion.chunk",
                    "created": created, "model": "ravenx",
                    "choices": [{"index": 0, "delta": {"content": chunk_text}, "finish_reason": None}]
                })
            self.send_sse_chunk({
                "id": request_id, "object": "chat.completion.chunk",
                "created": created, "model": "ravenx",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            })
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            result = "".join(stream_tokens(prompt, max_tokens, temp, top_p))
            self.send_json({
                "id": request_id, "object": "chat.completion",
                "created": created, "model": "ravenx",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": result}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": len(result.split()), "total_tokens": 0}
            })


def main():
    p = argparse.ArgumentParser(description="RavenX Local Inference Server")
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--triattention", action="store_true")
    p.add_argument("--kv-budget", type=int, default=2048)
    p.add_argument("--stats-path", default=None)
    args = p.parse_args()

    load_model(args.model, args.triattention, args.kv_budget, args.stats_path)

    server = HTTPServer((args.host, args.port), Handler)
    print(f"[ravenx-serve] 🚀 Listening on http://{args.host}:{args.port}/v1", file=sys.stderr)
    print(f"[ravenx-serve] Add to OpenClaw: http://localhost:{args.port}/v1", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[ravenx-serve] stopped", file=sys.stderr)


if __name__ == "__main__":
    main()
