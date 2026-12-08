"""Reassemble one OpenAI-compatible chat completion from an SSE stream.

The collector is deliberately tolerant of metadata that some proxies vary
between chunks (``id``, ``created``, ``model``): it records what it saw instead
of failing. A stream is complete when the first choice reports a
``finish_reason`` or the ``[DONE]`` marker arrives; ending without either is an
interrupted stream, which the client treats as retryable.
"""

from __future__ import annotations

import codecs
import json


class StreamError(RuntimeError):
    """A stream that cannot yield a complete answer (retryable by the client)."""

    def __init__(self, category: str):
        super().__init__(category)
        self.category = category


class SSECollector:
    def __init__(self):
        self._decoder = codecs.getincrementaldecoder("utf-8-sig")("replace")
        self._buffer = ""
        self._data: list[str] = []
        self.done = False
        self.events = 0
        self.models: list[str] = []
        self.ids: list[str] = []
        self.created: list[int] = []
        self.usage = None
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.refusal: list[str] = []
        self.tools: dict[int, dict] = {}
        self.finish_reason = None

    def feed(self, raw: bytes) -> None:
        self._buffer += self._decoder.decode(raw)
        while True:
            cut = min(
                (
                    i
                    for i in (self._buffer.find("\n"), self._buffer.find("\r"))
                    if i >= 0
                ),
                default=-1,
            )
            if cut < 0:
                return
            width = 2 if self._buffer[cut : cut + 2] == "\r\n" else 1
            line, self._buffer = self._buffer[:cut], self._buffer[cut + width :]
            self._line(line)

    def close(self) -> None:
        self._buffer += self._decoder.decode(b"", final=True)
        if self._buffer:
            self._line(self._buffer)
            self._buffer = ""
        self._line("")

    def _line(self, line: str) -> None:
        if not line:
            if self._data:
                data, self._data = "\n".join(self._data), []
                self._event(data)
            return
        if line.startswith(":"):
            return
        field, _, value = line.partition(":")
        if field == "data":
            self._data.append(value[1:] if value.startswith(" ") else value)

    def _event(self, data: str) -> None:
        if data.strip() == "[DONE]":
            self.done = True
            return
        if self.done:
            return
        try:
            chunk = json.loads(data)
        except ValueError:
            raise StreamError("stream_invalid_json") from None
        if not isinstance(chunk, dict):
            raise StreamError("stream_invalid_json")
        if chunk.get("error"):
            raise StreamError("stream_provider_error")
        self.events += 1
        for key, seen in (
            ("model", self.models),
            ("id", self.ids),
            ("created", self.created),
        ):
            value = chunk.get(key)
            if value is not None and (not seen or seen[-1] != value):
                seen.append(value)
        if isinstance(chunk.get("usage"), dict):
            self.usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if isinstance(choice, dict) and choice.get("index", 0) == 0:
                self._choice(choice)

    def _choice(self, choice: dict) -> None:
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict):
            raise StreamError("stream_invalid_delta")
        for key, target in (
            ("content", self.content),
            ("reasoning_content", self.reasoning),
            ("reasoning", self.reasoning),
            ("refusal", self.refusal),
        ):
            value = delta.get(key)
            if isinstance(value, str):
                target.append(value)
        for position, call in enumerate(delta.get("tool_calls") or []):
            if not isinstance(call, dict):
                raise StreamError("stream_invalid_tool_call")
            index = call.get("index", position)
            if type(index) is not int or index < 0:
                raise StreamError("stream_invalid_tool_call")
            tool = self.tools.setdefault(index, dict(id="", name=[], arguments=[]))
            if isinstance(call.get("id"), str) and call["id"]:
                tool["id"] = call["id"]
            function = call.get("function") or {}
            if isinstance(function.get("name"), str):
                tool["name"].append(function["name"])
            if isinstance(function.get("arguments"), str):
                tool["arguments"].append(function["arguments"])
        if isinstance(choice.get("finish_reason"), str) and choice["finish_reason"]:
            self.finish_reason = choice["finish_reason"]

    def result(self) -> dict:
        """Return a chat.completion-shaped object, or raise if interrupted."""
        if self.finish_reason is None and not self.done:
            raise StreamError("stream_interrupted")
        if not self.events:
            raise StreamError("stream_empty")
        message = dict(role="assistant", content="".join(self.content) or None)
        if self.reasoning:
            message["reasoning_content"] = "".join(self.reasoning)
        if self.refusal:
            message["refusal"] = "".join(self.refusal)
        if self.tools:
            calls = []
            for order, (_, tool) in enumerate(sorted(self.tools.items())):
                name = "".join(tool["name"])
                if not name:
                    raise StreamError("stream_incomplete_tool_call")
                calls.append(
                    dict(
                        id=tool["id"] or f"call_{order}",
                        type="function",
                        function=dict(name=name, arguments="".join(tool["arguments"])),
                    )
                )
            message["tool_calls"] = calls
        result = dict(
            object="chat.completion",
            model=self.models[0] if self.models else None,
            choices=[
                dict(
                    index=0, message=message, finish_reason=self.finish_reason or "stop"
                )
            ],
            stream_metadata=dict(
                events=self.events,
                done_marker=self.done,
                models=self.models,
                ids=self.ids,
                created=self.created,
            ),
        )
        if self.usage is not None:
            result["usage"] = self.usage
        return result
