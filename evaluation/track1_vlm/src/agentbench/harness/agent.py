"""Harness agent: the v1 gpt_only policy driven by the unified model client.

The agent subclasses the pinned ``MiniMaxPolicy`` so tool dispatch, context
compaction v2, visual history, scoped analysis tools and the public early-stop
guards stay byte-identical. It owns what changed: the system prompt identity
and budget text, every model request (through ``ChatClient``, with retries and
an exact controller-context archive), output truncation handling, and the turn
and wall-clock budgets. The prompt and tool definitions are produced by the
same code path as v1 and are locked by golden-file tests.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from ..calls import (
    ControlDeadlineExceeded,
    completion_with_control_deadline,
    completion_with_heartbeat,
    defer_control_deadline,
)
from ..models.client import ChatClient
from ..compat import load
from ..context_capacity import context_capacity_scope
from ..controller_context import ControllerContextArchive
from ..resources import BudgetExceeded
from ..storage import write_new

CONTEXT_POLICY = dict(
    schema="agentbench.context-capacity.v1",
    revision="complete-transactions-capacity-v1",
    nonimage_hard_bytes=8388608,
)
PROVIDER = "user-supplied-openai-compatible-gateway"
REVISION = "agentbench.gateway-pure-vlm.v2"
TRUNCATION_LIMIT = 3
# User rule (2026-10-18): the stall guard stops after 30 requests without
# native-step progress instead of the pinned vendor default of 20. The vendor
# table is updated in place at harness load (so the guard and the recorded
# worker thresholds agree) and the prompt sentence states the same number.
STALL_REQUEST_LIMIT = 30
# User rule (2026-10-18): every model gets tool_choice="auto". Thinking modes
# such as DeepSeek's reject "required" (HTTP 400), so one common setting lets
# each model run at its highest thinking effort. The prompt still asks for one
# tool call per response; a reply without one is nudged, and the episode
# fails after three in a row (model_no_tool_call).
TOOL_CHOICE = "auto"
VENDOR_STALL_SENTENCE = "stop 20 requests without native-step progress"
JPEG_NOTE = (
    "Three camera views are attached at captured dimensions using the "
    "diagnostic JPEG transport. Original source PNGs remain in the "
    "observation archive; transmitted images are not lossless."
)
PACKING_NOTE = (
    "Issue each stateful or analysis tool call alone and follow next_call exactly. "
    "You may request two or three view_image calls together; the complete "
    "read-only pack is executed serially in your original order. "
)
COMMON_PROTOCOL = (
    "\nCommon function protocol: one tool call per response, except a pack of "
    "two or three view_image calls. Never combine robot, stop, file-write, "
    "Python or other tools in a pack. Include complete declared arguments "
    "and wait for all corresponding results before another response. "
    "The harness preserves your call order and original argument record. "
    "Only an explicitly declared numeric adapter may change the effective "
    "handler representation.\n"
)


class HarnessStop(Exception):
    """A budget or protocol limit ended the episode (a task failure)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def budget_paragraph(budgets) -> str:
    return (
        "\nThis episode has a shared control budget covering all control reasoning "
        "and auxiliary/correction requests: "
        f"max_model_requests={budgets.max_model_turns}, "
        f"max_elapsed_seconds={budgets.max_wall_seconds}. "
        "Use the declared goal-execution tools. Each command's steps is an "
        "upper ceiling shared by trajectory execution, settling and correction. "
        "All commands share the episode's acknowledged-control and planner quotas. "
        "Exhausting the budget ends the episode as a task failure. "
        "Do not invent object locations or grasp success."
    )


def edit_backend_prompt(prompt: str, model: str, reasoning_effort) -> str:
    """Identity and transport edits applied to the pinned backend prompt."""
    prompt = prompt.replace("MiniMax M3.1 Flash Preview", model).replace(
        "MiniMax backend and tool boundary", "Gateway backend and tool boundary"
    )
    prompt = prompt.replace(
        "using reasoning_effort=high",
        (
            f"using reasoning_effort={reasoning_effort}"
            if reasoning_effort
            else "using the declared provider generation settings"
        ),
    )
    prompt = prompt.replace(
        "Original three camera image bytes are attached without downscaling.",
        JPEG_NOTE,
    )
    prompt = prompt.replace(
        "Use one tool call at a time and follow next_call exactly. ", PACKING_NOTE
    )
    if prompt.count(VENDOR_STALL_SENTENCE) != 1:
        raise RuntimeError("Pinned early-stop sentence not found in the prompt")
    prompt = prompt.replace(
        VENDOR_STALL_SENTENCE,
        f"stop {STALL_REQUEST_LIMIT} requests without native-step progress",
    )
    return prompt + COMMON_PROTOCOL


@contextmanager
def identity_scope(model: str, reasoning_effort=None):
    """Process-local model identity for the pinned policy modules."""
    module = load("hybrid_rollout.robodojo.minimax_backend")
    modules = [
        module,
        load("hybrid_rollout.robodojo.settings"),
        load("hybrid_rollout.robodojo.robodojo_server.client"),
        load("hybrid_rollout.robodojo.robodojo_server.gpt_only_client"),
    ]
    saved = [
        (m, {k: getattr(m, k) for k in ("MODEL", "EFFORT", "PROVIDER")})
        for m in modules
    ]
    revision, adapted = module.REVISION, module.adapted_text

    def identity_text(value):
        return (
            adapted(value)
            .replace("MiniMax M3.1 Flash Preview", model)
            .replace("MiniMax tool agent", model + " tool agent")
        )

    try:
        for m in modules:
            m.MODEL, m.EFFORT, m.PROVIDER = (
                model,
                reasoning_effort or "provider_default",
                PROVIDER,
            )
        module.REVISION = REVISION
        module.adapted_text = identity_text
        yield module
    finally:
        for m, values in saved:
            for key, value in values.items():
                setattr(m, key, value)
        module.REVISION, module.adapted_text = revision, adapted


class _ArchiveObserver:
    def __init__(self, archive, snapshot, wire):
        self.archive, self.snapshot, self.wire = archive, snapshot, wire
        self.response_archived = self.failure_archived = False

    def dispatched(self):
        with defer_control_deadline():
            self.archive.mark_dispatched(self.snapshot, wire=self.wire)

    def responded(self, raw, status, response_model, response_format):
        with defer_control_deadline():
            self.archive.after_response(
                self.snapshot,
                raw=raw,
                http_status=status,
                complete=True,
                response_format=response_format,
                response_model=response_model,
            )
            self.response_archived = True

    def failed(self, category, status, raw):
        with defer_control_deadline():
            self.archive.after_error(self.snapshot, category=category, http_status=status)
            self.failure_archived = True


def _agent_class(module):
    from ..goal_protocol import configure_goal_policy
    from ..goal_tools import GOAL_VERSION

    early_stop = load("hybrid_rollout.robodojo.early_stop")
    early_stop.THRESHOLDS["requests_without_native_progress"] = STALL_REQUEST_LIMIT

    class HarnessAgent(module.MiniMaxPolicy):
        def __init__(
            self,
            output,
            client,
            profile,
            goal_config,
            budgets,
            *,
            capacity=None,
            heartbeat=None,
            clock=time.monotonic,
            secrets=(),
            overlay=None,
            task=None,
            variant=None,
        ):
            identity = dict(
                revision=module.REVISION,
                substituted=dict(
                    MODEL=profile.model, EFFORT=module.EFFORT, PROVIDER=PROVIDER
                ),
                scope="process-local identity; common goal executor and public geometry",
            )
            super().__init__(
                output,
                None,
                model_identity=identity,
                context_compaction_v2=True,
                host_action_interface_v3=True,
            )
            self.client, self.profile, self.budgets = client, profile, budgets
            self.heartbeat, self.clock = heartbeat, clock
            self.started = None
            self.quota_wait_at_start = 0.0
            self.end_reason = None
            self.truncations = 0
            self.last_completion = None
            self.request_records = []
            self.unsent_request = None
            from ..models.codex_app_server import CodexAppServerClient
            from ..models.openai_responses import OpenAIResponsesClient

            trusted = None
            if (profile.provider == "codex-app-server"
                    and isinstance(client, CodexAppServerClient)
                    and client.controller_context_provider == "codex-app-server"):
                trusted = "codex-app-server"
            elif (profile.provider == "openai-responses"
                    and isinstance(client, OpenAIResponsesClient)
                    and client.controller_context_provider == "openai-responses"):
                trusted = "openai-responses"
            self.archive = ControllerContextArchive(
                Path(output).parent / "private/controller_context",
                control_protocol=GOAL_VERSION,
                secrets=secrets,
                trusted_provider=trusted,
            )
            self.transport_shim = SimpleNamespace(
                controller_context_archive=self.archive,
                controller_context_snapshot=None,
                config=dict(
                    image_transport=dict(format="jpeg", quality=profile.image_quality)
                ),
            )
            self.context_capacity_policy = copy.deepcopy(capacity)
            self.prompt = edit_backend_prompt(
                self.prompt, profile.model, profile.reasoning_effort
            )
            self.messages[0]["content"] = self.prompt
            configure_goal_policy(self, goal_config)
            self.prompt += budget_paragraph(budgets)
            if overlay is not None:  # e²RUA evolution round: approved overlay on the shared base
                from ..e2rua.overlay import apply as apply_overlay

                self.prompt = apply_overlay(overlay["overlay"], self.prompt, task)
            self.e2rua_plugin = None
            if variant is not None:  # e²RUA code-level variant: prompt, tools and hooks from plugin.py
                from ..e2rua.variant import install as install_variant

                install_variant(self, variant, task)
            self.messages[0]["content"] = self.prompt
            self.prompt_sha256 = hashlib.sha256(self.prompt.encode()).hexdigest()
            (self.audit / "PROMPT.md").write_text(self.prompt)
            worker_path = self.audit / "worker.json"
            worker = json.loads(worker_path.read_text())
            worker.update(
                prompt_sha256=self.prompt_sha256,
                model_profile=profile.public(),
                budgets=dict(
                    max_model_turns=budgets.max_model_turns,
                    max_wall_seconds=budgets.max_wall_seconds,
                ),
                transport_attempts=profile.retries + 1,
                tool_choice=TOOL_CHOICE,
                parallel_tool_calls=False,
                replay_reasoning=profile.replay_reasoning,
                context_capacity_policy=copy.deepcopy(capacity),
                exposed_tool_names=[s["function"]["name"] for s in self.specs],
                **({"harness_overlay": {k: overlay[k] for k in ("sha256", "content_sha256", "family", "round")}}
                   if overlay is not None else {}),
                **({"harness_variant": dict(variant)} if variant is not None else {}),
            )
            worker_path.write_text(
                json.dumps(worker, ensure_ascii=False, indent=2) + "\n"
            )

        # -- model requests ------------------------------------------------
        def _anchor(self, rollout):
            request = getattr(rollout, "request", None) or {}
            episode_id = getattr(rollout, "episode", None)
            reset_path = Path(self.output).parent / "sim/reset.json"
            if episode_id is None and reset_path.is_file():
                episode_id = json.loads(reset_path.read_text()).get("episode_id")
            anchor = dict(
                episode_id=episode_id,
                native_tick=getattr(rollout, "tick", 0) or 0,
                decision=len(getattr(rollout, "history", []) or []),
                model_call=self.model_calls,
                tool_call=self.call_index,
                request_id=request.get("request_id"),
                phase=getattr(rollout, "phase", "unbound"),
            )
            images = []
            for image in request.get("images", []):
                known = self.image_sources.get(str(image.get("path")), {})
                images.append(dict(image, source_reference=copy.deepcopy(known)))
            current = dict(
                request_id=request.get("request_id"),
                native_tick=anchor["native_tick"],
                observation_path=request.get("observation_path"),
                images=images,
            )
            return anchor, current

        def _prepare(self, rollout):
            """Build and archive the next request; nothing is sent here."""
            payload = self._payload(rollout)
            if self.e2rua_plugin is not None:
                from ..e2rua.variant import before_model

                # Plugins edit the projected request only; the stored
                # conversation stays under the context window's control.
                before_model(self, rollout, payload["messages"])
            messages = payload["messages"]
            if not self.profile.replay_reasoning:
                messages = [
                    (
                        {
                            k: v
                            for k, v in m.items()
                            if k not in ("reasoning_content", "reasoning")
                        }
                        if m.get("role") == "assistant"
                        else m
                    )
                    for m in messages
                ]
            prepared = self.client.prepare(
                messages, tools=payload["tools"], tool_choice=TOOL_CHOICE
            )
            anchor, current = self._anchor(rollout)
            projection = dict(
                context_compaction=copy.deepcopy(self.last_context_audit),
                visual_history=copy.deepcopy(self.last_visual_audit),
            )
            if self.context_capacity_policy is not None:
                projection["context_capacity_policy"] = copy.deepcopy(
                    self.context_capacity_policy
                )
            snapshot = self.archive.before_dispatch(
                wire=prepared.wire,
                anchor=anchor,
                image_audit=prepared.image_audit,
                prepared_source_sha256=prepared.source_sha256,
                projection=projection,
                current_observation=current,
            )
            return payload, prepared, snapshot

        def _archive_unsent(self, rollout):
            """Archive the request the next turn would send, without sending it.

            A run that stops on a budget or an early-stop rule never shows the
            last executed motion's result to the model; this keeps that context
            for later process questions. No model call is made.
            """
            if getattr(rollout, "phase", None) == "done":
                return
            try:
                _, _, snapshot = self._prepare(rollout)
            except (
                module.ProviderFailure,
                ValueError,
                RuntimeError,
                KeyError,
                TypeError,
                OSError,
            ) as error:
                self.unsent_request = dict(
                    archived=False,
                    reason=getattr(error, "category", None) or type(error).__name__,
                )
                return
            self.unsent_request = dict(
                archived=True, snapshot_id=snapshot["snapshot_id"]
            )

        def _model(self, rollout=None):
            if self.e2rua_plugin is not None:
                from ..e2rua.variant import on_start

                on_start(self, rollout)  # once, before the first request (plugin sub-calls only)
            payload, prepared, snapshot = self._prepare(rollout)
            self.transport_shim.controller_context_snapshot = snapshot
            index = self.model_calls
            (self.audit / f"model_{index:05d}_request.json").write_text(
                json.dumps(
                    dict(
                        payload_sha256=module.digest(payload),
                        wire_sha256=hashlib.sha256(prepared.wire).hexdigest(),
                        wire_bytes=len(prepared.wire),
                        visual_history=self.last_visual_audit,
                        context_compaction=self.last_context_audit,
                        image_data_replaced_with_hashes=True,
                        request=module.public_copy(prepared.body),
                    ),
                    ensure_ascii=False,
                )
            )
            # Advance before the request: an uncertain call is never re-dispatched
            # by the loop itself; only the client's transport retries resend it.
            self.model_calls += 1
            observer = _ArchiveObserver(self.archive, snapshot, prepared.wire)
            if type(self.client) is ChatClient:
                try:
                    completion = completion_with_control_deadline(
                        lambda: self.client.send(prepared, observer),
                        remaining_seconds=self._remaining_wall_seconds,
                        heartbeat=self.heartbeat,
                    )
                except ControlDeadlineExceeded:
                    if not (observer.response_archived or observer.failure_archived):
                        observer.failed("wall_budget", None, None)
                    raise HarnessStop("wall_budget") from None
            else:
                completion = completion_with_heartbeat(
                    lambda: self.client.send(prepared, observer), heartbeat=self.heartbeat
                )
            self.last_completion = completion
            usage = completion.usage
            if type(usage.get("prompt_tokens")) is int:
                self.last_prompt_tokens = usage["prompt_tokens"]
            for key in self.token_usage:
                if isinstance(usage.get(key), int):
                    self.token_usage[key] += usage[key]
            record = dict(
                index=index,
                finish_reason=completion.finish_reason,
                usage=usage,
                response_model=completion.response_model,
                attempts=completion.attempts,
                latency_seconds=round(completion.latency_seconds, 3),
                warnings=completion.warnings,
            )
            self.request_records.append(record)
            (self.audit / f"model_{index:05d}_response.json").write_text(
                json.dumps(
                    dict(
                        transport=record,
                        private_reasoning_withheld=True,
                        response=module.public_copy(
                            dict(
                                choices=[
                                    dict(
                                        message=completion.message,
                                        finish_reason=completion.finish_reason,
                                    )
                                ]
                            )
                        ),
                    ),
                    ensure_ascii=False,
                )
            )
            (self.output / "token_usage.json").write_text(
                json.dumps(
                    dict(
                        model=self.profile.model,
                        requests=self.model_calls,
                        usage=self.token_usage,
                        provider_reported_per_request=True,
                    )
                )
            )
            assistant = copy.deepcopy(completion.message)
            assistant["role"] = "assistant"
            assistant.setdefault("content", None)
            if self.e2rua_plugin is not None:
                from ..e2rua.variant import after_model

                # The audit above keeps the agent's own reply; the plugin may veto calls or
                # edit text, never add or rewrite physical tool calls.
                assistant = after_model(self, rollout, assistant)
            return assistant, completion.finish_reason

        # -- dispatch with terminal capture ------------------------------------
        def dispatch(self, rollout, call):
            if self.e2rua_plugin is not None:
                from ..e2rua.variant import wrap_dispatch

                returned = wrap_dispatch(self, rollout, call, super().dispatch)
            else:
                returned = super().dispatch(rollout, call)
            if getattr(rollout, "phase", None) == "done":
                from ..controller_context import _private_write
                from ..snapshot_v3.terminal import capture_terminal_from_dispatch
                from ..storage import encoded

                try:
                    capture_terminal_from_dispatch(
                        self, self.transport_shim, rollout, call, returned
                    )
                except (ValueError, RuntimeError, KeyError, TypeError, OSError):
                    root = self.archive.root.parent / "controller_terminal"
                    if not (root / "unavailable.json").exists():
                        try:
                            _private_write(
                                root / "unavailable.json",
                                encoded(
                                    dict(
                                        schema="agentbench.terminal-delivery-unavailable.v3",
                                        reason="terminal_capture_incomplete",
                                        native_tick=getattr(rollout, "tick", None),
                                        physical_action_replayed=False,
                                    )
                                ),
                            )
                        except OSError:
                            pass
            return returned

        # -- loop --------------------------------------------------------------
        def _quota_wait(self) -> float:
            """Seconds this episode's control spent waiting for a usage reset."""
            waited = getattr(self.client, "quota_wait_seconds", None)
            if not isinstance(waited, (int, float)):
                return 0.0
            return waited - self.quota_wait_at_start

        def _remaining_wall_seconds(self):
            # Waiting for a login's usage limit to reset is not model time.
            elapsed = self.clock() - self.started - self._quota_wait()
            return self.budgets.max_wall_seconds - elapsed

        def _check_wall_budget(self):
            if self._remaining_wall_seconds() <= 0:
                raise HarnessStop("wall_budget")

        def _check_budgets(self):
            if self.model_calls >= self.budgets.max_model_turns:
                raise HarnessStop("turn_budget")
            self._check_wall_budget()

        def _status(self, rollout):
            (self.output / "minimax_status.json").write_text(
                json.dumps(
                    dict(
                        model=self.profile.model,
                        revision=REVISION,
                        phase=rollout.phase,
                        native_step_id=rollout.tick,
                        model_calls=self.model_calls,
                        tool_calls=self.call_index,
                        input_rejections=self.errors,
                        end_reason=self.end_reason,
                        rejection_statistics=self.early_stop.statistics(),
                    )
                )
            )

        def run(self, rollout):
            """Drive the episode; return the end reason (never raises a budget stop)."""
            self.started = self.clock()
            waited = getattr(self.client, "quota_wait_seconds", None)
            self.quota_wait_at_start = (
                waited if isinstance(waited, (int, float)) else 0.0
            )
            if type(self.client) is ChatClient:
                write_new(
                    self.output / "control_deadline.json",
                    dict(
                        schema="agentbench.control-deadline.v1",
                        started_monotonic=self.started,
                        deadline_monotonic=self.started + self.budgets.max_wall_seconds,
                        max_wall_seconds=self.budgets.max_wall_seconds,
                        quota_wait_excluded=True,
                    ),
                )
            self.messages.append(
                dict(
                    role="user",
                    content=(
                        "Operate the single authorized episode until native termination or "
                        "evidence-backed early stop. Use the function tools and keep useful "
                        "same-episode working notes. The control budget is stated in the "
                        "system prompt. First call: " + json.dumps(rollout.next_call())
                    ),
                )
            )
            try:
                self._loop(rollout)
                self.end_reason = "native_terminal"
            except early_stop.EarlyStopReached as stop:
                code = str(stop)
                self.end_reason = (
                    "model_abandoned:" + code[len("model_") :]
                    if code.startswith("model_")
                    else "early_stop:" + code
                )
                if not code.startswith("model_"):
                    self._archive_unsent(rollout)
            except HarnessStop as stop:
                self.end_reason = stop.reason
                self._archive_unsent(rollout)
                self._finish(rollout)
            except BudgetExceeded as error:
                # Goal-motion budgets (remaining native steps, planner calls)
                # are episode limits like the step limit: a task failure, never
                # infra_error, so --rerun-infra cannot repeat a finished episode.
                if not str(error.reason).startswith("goal_"):
                    raise
                self.end_reason = "goal_budget:" + error.reason[len("goal_") :]
                self._archive_unsent(rollout)
                self._finish(rollout)
            except module.ProviderFailure as error:
                if getattr(error, "category", None) not in (
                    "context_budget",
                    "request_size",
                ):
                    raise
                self.end_reason = "context_overflow"
                self._finish(rollout)
            self._status(rollout)
            return self.end_reason

        @staticmethod
        def _finish(rollout):
            if getattr(rollout, "sim", None) is not None and rollout.phase != "done":
                rollout.finish("decision_budget")

        def _loop(self, rollout):
            premature = 0
            while rollout.phase != "done":
                self._check_budgets()
                if (getattr(rollout, "rec24", None) or {}).get("phase") == "observation":
                    # unibench (user 2026-11-08): in REC the recorded failure replays before the model gets
                    # control; requests during the replay are not control, so the stall guard starts at takeover.
                    self.early_stop.idle_requests = 0
                    self.early_stop.last_tick = rollout.tick
                else:
                    self.early_stop.before_request(rollout)
                assistant, finish = self._model(rollout)
                # Check wall time only: the final permitted turn is still valid.
                self._check_wall_budget()
                calls = assistant.get("tool_calls") or []
                if finish == "length":
                    self.truncations += 1
                    assistant.pop("tool_calls", None)
                    self.messages.append(assistant)
                    if self.truncations >= TRUNCATION_LIMIT:
                        raise HarnessStop("output_truncated")
                    self.messages.append(
                        dict(
                            role="user",
                            content=(
                                "Your previous reply reached the output length limit before it "
                                "was complete, so nothing was executed. Reply again with one "
                                "complete tool call. Next call: "
                                + json.dumps(rollout.next_call())
                            ),
                        )
                    )
                    self.context_window.close_transaction(rollout)
                    continue
                self.truncations = 0
                if not calls:
                    self.messages.append(assistant)
                    premature += 1
                    if premature > 2:
                        raise HarnessStop("model_no_tool_call")
                    self.messages.append(
                        dict(
                            role="user",
                            content=(
                                "The same episode is unfinished. Continue using the listed tools. "
                                "Next call: " + json.dumps(rollout.next_call())
                            ),
                        )
                    )
                    self.context_window.close_transaction(rollout)
                    continue
                for call in calls:
                    if call["id"] in self.seen_call_ids:
                        call["id"] = f"{call['id']}_{self.model_calls}"
                    self.seen_call_ids.add(call["id"])
                self.messages.append(assistant)
                visual_batches = []
                for call in calls:
                    if rollout.phase == "done":
                        return
                    # Never execute a late response; an executing physical RPC
                    # itself is never asynchronously interrupted by this timer.
                    self._check_wall_budget()
                    result, attachments, references = self.dispatch(rollout, call)
                    self.messages.append(
                        dict(
                            role="tool",
                            tool_call_id=call["id"],
                            content=module.encoded(result).decode(),
                        )
                    )
                    if attachments:
                        visual_batches.append((attachments, references))
                    premature = 0
                if rollout.phase != "done":
                    for images, references in visual_batches:
                        self.visual_history.append(self.messages, images, references)
                self.context_window.close_transaction(rollout)
                self._status(rollout)

        def summary(self) -> dict:
            value = dict(
                end_reason=self.end_reason,
                model_calls=self.model_calls,
                tool_calls=self.call_index,
                input_rejections=self.errors,
                token_usage=dict(self.token_usage),
                requests=self.request_records,
                prompt_sha256=self.prompt_sha256,
                unsent_request=self.unsent_request,
            )
            if hasattr(self.client, "quota_wait_seconds") and self.started is not None:
                value["quota_wait_seconds"] = round(self._quota_wait(), 3)
            return value

    return HarnessAgent


@contextmanager
def harness_agent(
    output,
    client,
    profile,
    goal_config,
    budgets,
    *,
    heartbeat=None,
    clock=time.monotonic,
    secrets=(),
    overlay=None,
    task=None,
    variant=None,
):
    """Construct the agent inside the identity and context-capacity scopes."""
    with identity_scope(profile.model, profile.reasoning_effort) as module:
        with context_capacity_scope(module, CONTEXT_POLICY) as capacity:
            agent = _agent_class(module)(
                output,
                client,
                profile,
                goal_config,
                budgets,
                capacity=capacity,
                heartbeat=heartbeat,
                clock=clock,
                secrets=secrets,
                overlay=overlay,
                task=task,
                variant=variant,
            )
            yield agent
