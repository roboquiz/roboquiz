"""Bounded OpenAI-compatible gateway access; credentials never enter audit logs."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
import urllib.error

import os
MODEL = os.environ.get("ROBOEXAM_VLM_MODEL", "deepseek-chat")
ENDPOINT = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions"
DEFAULT_RUN = Path("./runs/evaluation")
DEFAULT_KEY = Path("./runs/jobs")


class GatewayChat:
    def __init__(self, *, run=DEFAULT_RUN, key_file=DEFAULT_KEY, timeout=90):
        self.run, self.key_file, self.timeout = Path(run), Path(key_file), timeout
        self.run.mkdir(parents=True, exist_ok=True)

    def complete(self, messages, *, tools=None, tool_choice=None, max_tokens=512,
                 reasoning_effort="low", purpose="development"):
        key = os.environ.get("PYRUALEAN_ACWM_API_KEY") or self.key_file.read_text().strip()
        if not key or max_tokens > 4096:
            raise ValueError("Invalid credential or per-request token budget")
        payload = dict(model=MODEL, messages=messages, max_tokens=max_tokens,
                       reasoning_effort=reasoning_effort, stream=False)
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        encoded = json.dumps(payload).encode()
        with (self.run / "api_budget.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            budget_file = self.run / "api_usage.json"
            usage = json.loads(budget_file.read_text()) if budget_file.exists() else dict(
                requests=0, input_tokens=0, output_tokens=0, unknown_usage_requests=0)
            if usage["requests"] >= 200 or usage["input_tokens"] >= 2_000_000 or usage["output_tokens"] + max_tokens > 200_000:
                raise RuntimeError("Goal API budget exhausted")
            usage["requests"] += 1
            request_id = usage["requests"]
            budget_file.write_text(json.dumps(usage, indent=2) + "\n")
        request = urllib.request.Request(ENDPOINT, encoded, headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + key})
        started = time.monotonic()
        response, error, status = None, None, None
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=self.timeout) as stream:
                status = stream.status
                response = json.loads(stream.read())
        except urllib.error.HTTPError as exc:
            status = exc.code
            error = exc.read(16384).decode(errors="replace").replace(key, "[REDACTED]")
        except Exception as exc:
            error = (type(exc).__name__ + ": " + str(exc)).replace(key, "[REDACTED]")
        tokens = (response or {}).get("usage") or {}
        with (self.run / "api_budget.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            usage = json.loads((self.run / "api_usage.json").read_text())
            if "prompt_tokens" in tokens and "completion_tokens" in tokens:
                usage["input_tokens"] += int(tokens["prompt_tokens"])
                usage["output_tokens"] += int(tokens["completion_tokens"])
            else:
                usage["unknown_usage_requests"] += 1
            (self.run / "api_usage.json").write_text(json.dumps(usage, indent=2) + "\n")
            record = dict(id=request_id, purpose=purpose, requested_model=MODEL,
                          returned_model=(response or {}).get("model"), status=status,
                          seconds=round(time.monotonic() - started, 3), usage=tokens or None,
                          request_sha256=hashlib.sha256(encoded).hexdigest(),
                          request_bytes=len(encoded), error=error)
            with (self.run / "api_audit.jsonl").open("a") as out:
                out.write(json.dumps(record) + "\n")
        if error:
            raise RuntimeError(json.dumps(record))
        # A gateway-returned body can never echo its credential into artifacts.
        safe_response = json.loads(json.dumps(response).replace(key, "[REDACTED]"))
        folder = self.run / "api_responses"
        folder.mkdir(exist_ok=True)
        (folder / f"request_{request_id:04d}.json").write_text(json.dumps(safe_response, indent=2) + "\n")
        return safe_response


def message(response):
    return response["choices"][0]["message"]
