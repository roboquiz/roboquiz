"""``provider: "python"``: plug any model into the harness through one Python class.

Use this when a model is not reachable through an OpenAI-compatible endpoint (for
example an in-process ``transformers`` model, a research checkpoint behind a custom
RPC, or a vendor SDK). Models served by vLLM / SGLang / LMDeploy / Ollama, and most
hosted APIs, need no code: use ``provider: "openai-compatible"`` instead.

Profile (``configs/models/<slug>.json`` -> ``profile``)::

    {
      "name": "my-vlm", "model": "my-vlm-7b", "provider": "python",
      "python": {"class": "my_package.vlm:MyVLM", "kwargs": {"checkpoint": "/ckpt/my-vlm"}},
      "key_env": null, "image_quality": 90, "timeout_seconds": 900, "retries": 3
    }

``class`` is ``package.module:Class`` (importable from ``PYTHONPATH``) or
``path/to/file.py:Class`` (relative paths resolve from the repository root).

The class::

    class MyVLM:
        def __init__(self, *, model: str, api_key: str | None, **kwargs): ...

        def complete(self, messages, tools=None, tool_choice=None) -> dict:
            # messages / tools: OpenAI Chat Completions format. Images arrive as
            # {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
            # parts, JPEG-encoded exactly as they are for API models.
            return {"content": "...",                       # str or None
                    "tool_calls": [{"id": "call_0", "type": "function",
                                    "function": {"name": "robodojo_act", "arguments": "{...}"}}],
                    "reasoning_content": None,              # optional
                    "finish_reason": "tool_calls",          # "stop" | "tool_calls" | "length"
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0}}

An OpenAI-style response object (``{"choices": [{"message": ..., "finish_reason": ...}],
"usage": ...}``) is accepted as well. Exceptions are retried ``retries`` times; after that
the episode ends as ``model_unavailable`` (an infrastructure error, never a model failure).
The wrapper keeps the engine's request accounting, image audit and evidence archive, so
episodes of adapter models are recorded exactly like API episodes.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path

from ..compat import project_root
from .client import DEFAULT_BACKOFF, ChatClient, _Retryable, compact_wire


def load_adapter_class(target: str):
    module_name, _, class_name = target.rpartition(":")
    if not module_name or not class_name:
        raise ValueError(f"python.class must be 'module:Class' or 'file.py:Class', got {target!r}")
    if module_name.endswith(".py"):
        path = Path(module_name)
        if not path.is_absolute():
            path = project_root() / path
        name = f"e2rua_adapter_{path.stem}"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot import adapter file {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)
    try:
        return getattr(module, class_name)
    except AttributeError:
        raise ValueError(f"{module_name} has no class {class_name}") from None


class PythonAdapterClient(ChatClient):
    """ChatClient semantics (retries, JPEG transport, audit, Completion) over a user class."""

    response_format = "json"

    def __init__(self, profile, api_key=None, *, sleep=time.sleep, backoff=DEFAULT_BACKOFF):
        if profile.provider != "python":
            raise ValueError("PythonAdapterClient needs a python profile")
        settings = profile.python or {}
        cls = load_adapter_class(settings["class"])
        self.profile = profile
        self._key = api_key
        self._keys = [api_key]
        self.sleep = sleep
        self.backoff = tuple(backoff)
        self.quota_wait_seconds = 0.0
        self.quota_waits = []
        self.key_switches = []
        self.url = f"python:{settings['class']}"
        self.model = cls(model=profile.model, api_key=api_key, **(settings.get("kwargs") or {}))

    def payload(self, messages, *, tools=None, tool_choice=None) -> dict:
        body = dict(model=self.profile.model, messages=messages, stream=False)
        if tools:
            body.update(tools=tools, tool_choice=tool_choice or "auto")
        return body

    def _send_waiting_for_quota(self, prepared):
        body = prepared.body
        try:
            out = self.model.complete(body["messages"], tools=body.get("tools"),
                                      tool_choice=body.get("tool_choice"))
        except Exception as error:  # every adapter failure is retried, then becomes model_unavailable
            raise _Retryable("adapter_error", self._redact(f"{type(error).__name__}: {error}")[:2000]) from None
        if not isinstance(out, dict):
            raise _Retryable("malformed_response", "adapter.complete() must return a dict")
        if "choices" in out:
            value = dict(out)
        else:
            message = {k: out.get(k) for k in ("content", "tool_calls", "reasoning_content") if k in out}
            message["role"] = "assistant"
            finish = out.get("finish_reason") or ("tool_calls" if out.get("tool_calls") else "stop")
            value = dict(choices=[dict(index=0, message=message, finish_reason=finish)], usage=out.get("usage") or {})
        value.setdefault("model", self.profile.model)
        try:
            raw = compact_wire(value)
        except (TypeError, ValueError) as error:
            raise _Retryable("malformed_response", f"adapter output is not JSON: {error}") from None
        return json.loads(raw), raw, 200
