"""Template for ``provider: "python"``: an in-process VLM behind one ``complete()`` method.

Point a model config at it:

    "profile": {"name": "my-vlm", "provider": "python", "model": "my-vlm",
                "python": {"class": "examples/custom_model/my_vlm.py:MyVLM",
                           "kwargs": {"checkpoint": "/path/to/ckpt"}}}

``messages`` and ``tools`` follow the OpenAI Chat Completions format. Images arrive as
``{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`` content parts. Return the assistant
turn: text and/or tool calls. The harness needs tool calls to act; a reply without one is treated like an API reply
without one (the episode continues and the request counts against the budget).

Models that can be served with an OpenAI-compatible server (vLLM, SGLang, LMDeploy, Ollama) need no adapter:
use ``provider: "openai-compatible"``.
"""

from __future__ import annotations

import base64
import io
import json
import re
import uuid


def images_of(messages):
    """PIL images of every image part, in order (decoded from the JPEG data URLs)."""
    from PIL import Image

    out = []
    for message in messages:
        content = message.get("content")
        for part in content if isinstance(content, list) else []:
            if part.get("type") == "image_url":
                url = part["image_url"]["url"]
                out.append(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"))
    return out


class MyVLM:
    def __init__(self, *, model, api_key=None, checkpoint=None, max_new_tokens=4096, **kwargs):
        self.model_name, self.max_new_tokens = model, max_new_tokens
        # Load your checkpoint here, e.g. with transformers:
        #   self.processor = AutoProcessor.from_pretrained(checkpoint)
        #   self.model = AutoModelForImageTextToText.from_pretrained(checkpoint, device_map="auto")
        self.checkpoint = checkpoint

    def generate(self, messages, tools) -> str:
        """Your model's raw text for the conversation (apply the chat template with ``tools`` and generate)."""
        raise NotImplementedError("implement generate() for your model")

    def complete(self, messages, tools=None, tool_choice=None) -> dict:
        text = self.generate(messages, tools)
        calls = []
        # Example parser for <tool_call>{"name": ..., "arguments": {...}}</tool_call> (Hermes/Qwen style).
        for match in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S):
            try:
                call = json.loads(match.group(1))
            except ValueError:
                continue
            calls.append({"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                          "function": {"name": call["name"], "arguments": json.dumps(call.get("arguments", {}))}})
        content = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip() or None
        return {"content": content, "tool_calls": calls, "finish_reason": "tool_calls" if calls else "stop",
                "usage": {}}
