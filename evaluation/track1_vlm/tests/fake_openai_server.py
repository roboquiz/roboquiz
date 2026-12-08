"""A local fake OpenAI-compatible server for client and harness tests."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeOpenAI:
    def __init__(self):
        self.responses = []
        self.requests = []
        self._server = None

    # Queue helpers -------------------------------------------------------
    def add_json(self, value, status=200):
        self.responses.append(("json", status, value))

    def add_status(self, status, text="error"):
        self.responses.append(("status", status, text))

    def add_sse(self, chunks, *, done=True):
        """chunks: dicts (serialised as data events) or raw strings."""
        self.responses.append(("sse", 200, (list(chunks), done)))

    def add_reply(
        self, content="ok", *, tool_calls=None, finish="stop", model="m", usage=None
    ):
        message = dict(role="assistant", content=content)
        if tool_calls is not None:
            message["tool_calls"] = tool_calls
        self.add_json(
            dict(
                model=model,
                choices=[dict(index=0, message=message, finish_reason=finish)],
                usage=usage
                or dict(prompt_tokens=3, completion_tokens=2, total_tokens=5),
            )
        )

    # Server ----------------------------------------------------------------
    @property
    def base_url(self):
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __enter__(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                owner.requests.append(
                    dict(path=self.path, headers=dict(self.headers), body=body)
                )
                if not owner.responses:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b"no scripted response")
                    return
                kind, status, value = owner.responses.pop(0)
                if kind == "json":
                    data = json.dumps(value).encode()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                elif kind == "status":
                    data = value.encode()
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    chunks, done = value
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for chunk in chunks:
                        text = chunk if isinstance(chunk, str) else json.dumps(chunk)
                        self.wfile.write(f"data: {text}\n\n".encode())
                        self.wfile.flush()
                    if done:
                        self.wfile.write(b"data: [DONE]\n\n")
                self.close_connection = True

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()


def sse_text_chunks(
    text, *, model="m", finish="stop", created=(100, 101), reasoning=None
):
    """Split text into a realistic chunk sequence with a usage trailer."""
    chunks = []
    if reasoning:
        chunks.append(
            dict(
                id="r1",
                model=model,
                created=created[0],
                choices=[
                    dict(
                        index=0,
                        delta=dict(role="assistant", reasoning_content=reasoning),
                    )
                ],
            )
        )
    half = len(text) // 2
    for i, part in enumerate((text[:half], text[half:])):
        chunks.append(
            dict(
                id="r1",
                model=model,
                created=created[min(i, len(created) - 1)],
                choices=[dict(index=0, delta=dict(content=part))],
            )
        )
    chunks.append(
        dict(
            id="r1",
            model=model,
            created=created[-1],
            choices=[dict(index=0, delta={}, finish_reason=finish)],
        )
    )
    chunks.append(
        dict(
            id="r1",
            model=model,
            choices=[],
            usage=dict(
                prompt_tokens=7,
                completion_tokens=4,
                total_tokens=11,
                completion_tokens_details=dict(reasoning_tokens=2),
            ),
        )
    )
    return chunks
