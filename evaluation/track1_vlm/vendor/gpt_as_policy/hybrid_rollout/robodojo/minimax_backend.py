"""MiniMax M3.1 Flash Preview persistent tool agent using the released RoboDojo action services.

The model transport/analysis host and explicit visual-history window differ
from the upstream Codex backend; original robot action services are reused.
No automatic action repair, clipping, action replay, policy fallback or reset.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import time
import urllib.error
import urllib.parse
import urllib.request

from .io import InputError, PhysicalActionInputError, write_json
from .early_stop import EarlyStopGuard, EarlyStopReached, STOP_SPEC, PROMPT as STOP_PROMPT, THRESHOLDS, REVISION as STOP_REVISION
from .kimi_workspace import ScopedWorkspace, image_attachment
from .kimi_visual_history import (VisualHistory, image_reference, VISUAL_REVISION,
                                  VISUAL_BATCH_LIMIT, IMAGES_PER_BATCH)
from .minimax_context import (CONTEXT_REVISION, CONTEXT_CONFIG, ContextWindow,
                              ContextBudgetExceeded, nonimage_bytes)
from .method import evaluation_method
from .skill.run import rejected_input, tool_specs


MODEL = 'MiniMax-M3.1-Flash-Preview'
BASE_URL = 'https://api.minimax.cn/v1'
EFFORT = 'high'
PROVIDER = 'minimax-official-cn-chat-completions'
REVISION = 'minimax-m31-flash-direct-tools-early-stop-v1'
HOST_ACTION_REVISION = 'host-action-interface-v3'
MAX_TOKENS = 16384
MAX_WIRE_BYTES = 60000000
ROOT = Path(__file__).parent


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def public_copy(value):
    """Private reasoning is round-tripped in memory only, not exported to logs."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in ('reasoning_content', 'reasoning', 'reasoning_details'):
                result[key + '_withheld'] = dict(sha256=digest(item))
            elif key == 'url' and isinstance(item, str) and item.startswith('data:image/'):
                result[key] = dict(data_url_sha256=hashlib.sha256(item.encode()).hexdigest(), byte_count=len(item))
            elif key in ('content', 'text') and isinstance(item, str):
                # Some suppliers place private reasoning in content instead of
                # a separate field. Preserve it only in the in-memory history.
                result[key] = re.sub(r'<think\b[^>]*>(.*?)(?:</think\s*>|$)',
                    lambda match: '[private reasoning withheld; sha256=' +
                    hashlib.sha256(match.group(1).encode()).hexdigest() + ']',
                    item, flags=re.IGNORECASE | re.DOTALL)
            else: result[key] = public_copy(item)
        return result
    if isinstance(value, list): return [public_copy(item) for item in value]
    return value


class ProviderFailure(RuntimeError):
    """No retry is performed for provider errors or an ambiguous HTTP result."""
    def __init__(self, message, category='transport', *, public_error=None):
        super().__init__(message)
        self.category = category
        self.retryable = False
        self.stop_campaign = category in ('request_size', 'quota', 'authentication', 'configuration', 'context_budget')
        self.public_error = public_error or {}


def provider_error_category(raw, status=None, code=None):
    if status == 413: return 'request_size'
    lowered = raw.lower()
    quota_words = (b'quota', b'insufficient', b'credit', b'balance', '\u4f59\u989d'.encode(), '\u989d\u5ea6'.encode())
    if any(word in lowered for word in quota_words): return 'quota'
    # Official MiniMax error-code table; do not guess the meaning of other codes.
    code = str(code) if code is not None else None
    if code in ('1008', '2056'): return 'quota'
    if code in ('1004', '2049'): return 'authentication'
    if status in (401,403) or any(word in lowered for word in (b'authentication', b'invalid_api_key', b'unauthorized')):
        return 'authentication'
    if status in (400,404,422) or code in ('1039', '2013'):
        return 'configuration'
    if any(word in lowered for word in (b'invalid parameter', b'invalid_parameter', b'unsupported parameter')):
        return 'configuration'
    return 'transport'


def sanitized_text(value, credential):
    """Return bounded public diagnostics, never arbitrary response objects."""
    if value is None: return None
    if not isinstance(value, (str, int, float, bool)): return None
    text = str(value).replace(credential, '[credential withheld]')
    text = re.sub(r'\bBearer\s+[^\s"\x27<>]+', 'Bearer [credential withheld]', text, flags=re.IGNORECASE)
    text = re.sub(r'\bsk-[A-Za-z0-9_-]+', '[credential withheld]', text)
    return public_copy({'content': text})['content'][:1024]


def error_evidence(raw, credential, status=None, parsed=None, *, body_complete=True):
    """Extract only documented public diagnostics and an exact body digest."""
    if parsed is None:
        try: parsed = json.loads(raw)
        except (ValueError, UnicodeError): parsed = {}
    parsed = parsed if isinstance(parsed, dict) else {}
    error = parsed.get('error')
    base = parsed.get('base_resp')
    record = error if isinstance(error, dict) else base if isinstance(base, dict) else {}
    code = record.get('code', record.get('status_code'))
    if not isinstance(code, (str, int)): code = None
    if isinstance(code, str): code = sanitized_text(code, credential)
    message = record.get('message', record.get('status_msg'))
    if message is None and isinstance(error, str): message = error
    trace = record.get('trace_id', parsed.get('trace_id'))
    checksum = hashlib.sha256(raw).hexdigest()
    return dict(http_status=status, code=code, message=sanitized_text(message, credential),
        trace_id=sanitized_text(trace, credential), body_sha256=checksum if body_complete else None,
        captured_prefix_sha256=None if body_complete else checksum,
        body_complete=body_complete, captured_bytes=len(raw))


def provider_failure(raw, credential, status=None, parsed=None, *, body_complete=True):
    evidence = error_evidence(raw, credential, status, parsed, body_complete=body_complete)
    category = provider_error_category(raw, status, evidence['code'])
    return ProviderFailure('MiniMax provider error; category=' + category + '; public_error=' +
        encoded(evidence).decode(), category, public_error=evidence)


class ChatCompletions:
    def __init__(self, base_url, api_key, account_lock, *, timeout=600, opener=None):
        parsed = urllib.parse.urlparse(base_url)
        if base_url.rstrip('/') != BASE_URL or parsed.scheme != 'https':
            raise ValueError('Only the approved official MiniMax endpoint is permitted')
        if not api_key: raise ValueError('MiniMax credential is missing')
        self.url = base_url.rstrip('/')
        if not self.url.endswith('/chat/completions'): self.url += '/chat/completions'
        self._api_key = api_key
        self.lock = Path(account_lock)
        if not self.lock.parent.is_dir(): raise ValueError('Shared account-lock parent must already exist')
        self.timeout = timeout
        # No environment proxy, no redirection to another endpoint, TLS verifies normally.
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs): return None
        self.opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def complete(self, payload):
        wire = encoded(payload)
        if len(wire) > MAX_WIRE_BYTES:
            raise ProviderFailure(f'Local request-size guard: {len(wire)} bytes exceeds '
                                  f'{MAX_WIRE_BYTES}; no HTTP request sent', 'request_size')
        request = urllib.request.Request(self.url, data=wire, method='POST', headers={
            'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self._api_key})
        started = time.monotonic()
        try:
            with self.lock.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                acquired = time.monotonic()
                with self.opener.open(request, timeout=self.timeout) as response:
                    raw = response.read(32*1024*1024 + 1)
                    if len(raw) > 32*1024*1024: raise ProviderFailure('Provider response exceeded32MiB')
                    status = response.status
                finished = time.monotonic()
        except urllib.error.HTTPError as error:
            # Do not print arbitrary error bodies, which may contain credential echoes.
            raw = error.read(16385)
            raise provider_failure(raw[:16384], self._api_key, error.code,
                                   body_complete=len(raw) <= 16384) from None
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise ProviderFailure('HTTP transport failed; no retry: ' + type(error).__name__) from None
        try: result = json.loads(raw)
        except (ValueError, UnicodeError): raise ProviderFailure('Provider returned invalid JSON; no retry') from None
        if isinstance(result, dict) and result.get('error'):
            raise provider_failure(raw, self._api_key, status, result)
        base = result.get('base_resp') if isinstance(result, dict) else None
        if base is not None:
            if not isinstance(base, dict):
                raise ProviderFailure('Malformed MiniMax base_resp', 'configuration',
                    public_error=error_evidence(raw, self._api_key, status, result))
            if base.get('status_code') not in (0, '0'):
                raise provider_failure(raw, self._api_key, status, result)
        if self._api_key.encode() in raw:
            raise ProviderFailure('Provider response contains credential material; refusing to expose or persist it',
                'authentication', public_error=dict(http_status=status, code='credential_echo',
                    body_sha256=hashlib.sha256(raw).hexdigest()))
        if isinstance(result, dict) and result.get('model') not in (None, MODEL):
            raise ProviderFailure('Supplier returned an unapproved model identity', 'configuration',
                public_error=dict(http_status=status, code='model_identity_mismatch',
                    body_sha256=hashlib.sha256(raw).hexdigest()))
        if not isinstance(result, dict) or not result.get('choices'):
            raise ProviderFailure('Provider returned no choices; no retry', 'model_output')
        return result, dict(http_status=status, transport_attempts=1, timeout_seconds=self.timeout,
            lock_wait_seconds=acquired-started, provider_seconds=finished-acquired,
            payload_sha256=hashlib.sha256(wire).hexdigest(), response_sha256=hashlib.sha256(raw).hexdigest(),
            wire_bytes=len(wire), local_wire_byte_limit=MAX_WIRE_BYTES,
            credential_label='minimax-user-provided')


def inject_model_identity():
    """Explicit process-local metadata substitution; validators/control code unchanged."""
    from . import settings
    from .robodojo_server import client, gpt_only_client
    original = {}
    for module in (settings, client, gpt_only_client):
        original[module.__name__] = {name: getattr(module, name, None) for name in ('MODEL','EFFORT','PROVIDER')}
        module.MODEL, module.EFFORT, module.PROVIDER = MODEL, EFFORT, PROVIDER
    return dict(revision=REVISION, original=original, substituted=dict(MODEL=MODEL,EFFORT=EFFORT,PROVIDER=PROVIDER),
                scope='process-local metadata globals only; original source and action validators unchanged')


def adapted_text(value):
    # Retain all action, gate, task and evidence instructions, changing host/model names only.
    for old, new in (('GPT-6/xhigh', 'MiniMax M3.1 Flash Preview/high'),
                     ('GPT-6', 'MiniMax M3.1 Flash Preview'), ('GPT 6 Astra', 'MiniMax M3.1 Flash Preview'), ('GPT + pi05', 'MiniMax + pi05'),
                     ('autonomous GPT policy', 'autonomous MiniMax policy'), ('Codex', 'MiniMax tool agent')):
        value = value.replace(old, new)
    return value


class MiniMaxPolicy:
    def __init__(self, output, transport, *, method='gpt_only', model_identity=None,
                 analysis_factory=ScopedWorkspace, context_compaction_v2=False,
                 host_action_interface_v3=False):
        self.output = Path(output).resolve()
        self.method = evaluation_method(method)
        if self.method != 'gpt_only': raise ValueError('MiniMax campaign only permits gpt_only')
        self.host_action_interface_v3 = bool(host_action_interface_v3)
        self.transport = transport
        self.audit = self.output/'minimax_workspace'
        self.audit.mkdir(exist_ok=False)
        self.agent = self.audit/'agent'
        self.agent.mkdir()
        (self.agent/'scratch').mkdir()
        (self.agent/'context').mkdir()
        (self.agent/'NOTES.md').write_text('# Episode notes\n\nNo observations yet. Record only this episode\'s visible evidence.\n')
        skill_root = ROOT/'robodojo-gpt-only-rollout'
        names = ['SKILL.md', 'context/teacher_context.md', 'context/eef_control.md']
        source_records, sections = {}, []
        for name in names:
            source = skill_root/name
            original = source.read_text()
            adapted = adapted_text(original)
            if self.host_action_interface_v3:
                adapted = '\n'.join(line for line in adapted.splitlines()
                    if 'output_dir' not in line) + '\n'
                adapted = adapted.replace(
                    'Call `robodojo_start` once for the requested task and exact fresh output path.',
                    'Call `robodojo_start` once with the requested task; the host allocates its output directory.')
                adapted = adapted.replace(
                    'action and the exact fresh output directory. There is no proposal to approve.',
                    'action. The host allocates its output directory. There is no proposal to approve.')
            (self.agent/name).write_text(adapted)
            source_records[str(source)] = dict(original_sha256=hashlib.sha256(original.encode()).hexdigest(),
                adapted_sha256=hashlib.sha256(adapted.encode()).hexdigest())
            sections.append(adapted)
        self.analysis = analysis_factory(self.output, self.agent)
        history_description = (
            'The context-compaction-v2 protocol retains complete recent assistant/tool transactions '
            'and the latest three original image batches. Older private reasoning and tool text '
            'are retired from model context; a deterministic public state card preserves the '
            'current observation/request_id, exact next_call, initial task semantics and guard '
            'counters. Full public history and original images remain available through the '
            'existing scoped file/image tools. The public state card contains observed robot '
            'state and recorded commands, not inferred grasp or task success. Compaction never '
            'resets the physical episode or replays any action. Continue from the latest '
            'observation and next_call, using NOTES.md for useful strategy notes. '
            if context_compaction_v2 else
            'Earlier images become original-path, camera and SHA256 references; use view_image on their '
            'view_path when you need to inspect them again. All text, action, state and tool history remains. ')
        self.prompt = '\n\n'.join(sections) + (
            '\n\n# MiniMax backend and tool boundary\n'
            'You are MiniMax M3.1 Flash Preview, using reasoning_effort=high, as the autonomous policy. '
            'You have persistent same-episode conversation history and the listed function tools. '
            'Read files and view/crop images, calculate geometry and maintain NOTES.md/scratch as useful. '
            'Only listed tools exist; do not assume Codex shell or web tools. '
            'File access is limited to this episode\'s public observations/proposals/history and your workspace. '
            'No simulator source, private scene truth, reward queries, credentials or other episodes are accessible. '
            'Original three camera image bytes are attached without downscaling. '
            'The explicit visual-history protocol keeps only the most recent three image-attachment '
            'batches inline, with at most three images per batch, including images you request with view_image. '
            + history_description +
            'Use one tool call at a time and follow next_call exactly. '
            'Do not describe a desired action instead of calling its service. '
            'Native completion ends the episode without requiring a further model reply. '
            'Malformed tool input is rejected before execution and may be corrected in the same episode. '
            'A transport/physics error aborts this attempt; never replay an uncertain action. '
            f'Agent workspace: {self.agent}\n'
            f'Python analysis sandbox: {self.analysis.sandbox_reason}\n')
        if self.host_action_interface_v3:
            from .early_stop import CATEGORIZED_PROMPT
            self.prompt += ('\n# Host-managed action interface v3\n'
                'The host alone allocates and writes output directories for robodojo_start and robodojo_act. '
                'Do not supply output_dir. Follow the listed schema and current next_call: use the current '
                'observation_path and response.request_id for actions. A directory shown in an observation '
                'is evidence for reading, not a model-controlled output parameter. '
                'Tool-format errors execute nothing; correct the indicated fields. Physical-action '
                'constraint rejections also execute nothing; correct the target or step budget. '
                'Neither rejection proves a grasp attempt or scene failure.\n' + CATEGORIZED_PROMPT)
        else:
            self.prompt += STOP_PROMPT
        self.prompt_sha256 = hashlib.sha256(self.prompt.encode()).hexdigest()
        self.specs = [dict(type='function', function=dict(name=item['name'], description=item['description'],
            parameters=item['inputSchema'])) for item in tool_specs(self.method,
                host_managed_output_dir=self.host_action_interface_v3)] + self.analysis.specs()
        self.specs.append(STOP_SPEC)
        self.early_stop = EarlyStopGuard(self, categorized_rejections=self.host_action_interface_v3)
        self.messages = [dict(role='system', content=self.prompt)]
        self.visual_history = VisualHistory()
        self.context_payload_metadata = dict(model=MODEL,reasoning_effort=EFFORT,temperature=1,
            max_completion_tokens=MAX_TOKENS,stream=False,tool_choice='auto')
        self.context_window = ContextWindow(self) if context_compaction_v2 else None
        self.last_context_audit = None
        self.last_prompt_tokens = 0
        self.image_sources = {}
        self.last_visual_audit = None
        self.seen_call_ids = set()
        self.errors = self.call_index = self.model_calls = 0
        self.token_usage = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        (self.audit/'PROMPT.md').write_text(self.prompt)
        write_json(self.audit/'tools.json', self.specs)
        workspace = dict(controller_output=str(self.output), agent_workspace=str(self.agent),
            observations_path=str(self.output/'observations'), history_path=str(self.output/'history.json'),
            notes_path=str(self.agent/'NOTES.md'), scratch=str(self.agent/'scratch'),
            evidence_read_only=True, source_access=False, private_truth_access=False)
        write_json(self.agent/'workspace.json', workspace)
        write_json(self.audit/'worker.json', dict(revision=REVISION, model=MODEL, reasoning_effort=EFFORT,
            temperature=1, temperature_sent=True, max_completion_tokens=MAX_TOKENS, max_completion_tokens_applies_to='every model request including analysis and tool-input corrections',
            evaluation_method=self.method, credential_label='minimax-user-provided', prompt_sha256=self.prompt_sha256,
            prompt_sources=source_records, model_identity_substitution=model_identity,
            persistent_same_episode_text_history=True, text_history_truncation=bool(context_compaction_v2),
            context_compaction_revision=CONTEXT_REVISION if context_compaction_v2 else None,
            context_compaction_config=CONTEXT_CONFIG if context_compaction_v2 else None,
            bounded_visual_history=True, visual_history_revision=CONTEXT_REVISION if context_compaction_v2 else VISUAL_REVISION,
            visual_attachment_batch_limit=VISUAL_BATCH_LIMIT, max_images_per_batch=IMAGES_PER_BATCH,
            local_wire_byte_limit=MAX_WIRE_BYTES, wire_limit_is_provider_claim=False,
            provider_documented_request_limit='64MB',
            physical_action_replay=False, early_stop_revision=self.early_stop.revision,
            action_interface_revision=HOST_ACTION_REVISION if self.host_action_interface_v3 else None,
            host_managed_output_dir=self.host_action_interface_v3,
            categorized_input_rejections=self.host_action_interface_v3,
            early_stop_thresholds=THRESHOLDS, early_stop_truth_source='public observations and tool audit only',
            image_resize=False, model_images='original captured bytes',
            transport_timeout_seconds=600, transport_attempts=1,
            reasoning_content_handling='memory-only round trip; withheld from saved/public records',
            analysis_sandbox=dict(enabled=self.analysis.sandbox_ready, status=self.analysis.sandbox_reason),
            analysis_tools=[item['function']['name'] for item in self.analysis.specs()],
            upstream_native_tools_replaced_by='scoped file/image/notes/calculate plus verified sandboxed Python when available'))

    def _payload(self, rollout=None):
        if self.context_window is None:
            messages, self.last_visual_audit = self.visual_history.project(self.messages)
        else:
            try:
                messages, self.last_context_audit = self.context_window.project(rollout)
            except ContextBudgetExceeded as error:
                raise ProviderFailure(str(error), 'context_budget',
                    public_error=error.public_evidence) from None
            self.last_visual_audit = self.last_context_audit['visual_history']
        messages = copy.deepcopy(messages)
        # The accepted MiniMax visual diagnostic used detail=high. Projected
        # payload metadata changes only; original image bytes/provenance do not.
        for message in messages:
            if isinstance(message.get('content'), list):
                for item in message['content']:
                    if isinstance(item, dict) and item.get('type') == 'image_url':
                        item['image_url']['detail'] = 'high'
        payload = dict(model=MODEL, reasoning_effort=EFFORT, temperature=1, max_completion_tokens=MAX_TOKENS,
            stream=False, tool_choice='auto', tools=self.specs, messages=messages)
        if self.context_window is not None:
            actual = nonimage_bytes(payload)
            if actual > CONTEXT_CONFIG['nonimage_hard_bytes']:
                raise ProviderFailure('Full outbound payload exceeds the local nonimage context budget',
                    'context_budget',public_error=dict(local_nonimage_bytes=actual,
                        local_nonimage_byte_limit=CONTEXT_CONFIG['nonimage_hard_bytes'],http_request_sent=False))
            self.last_context_audit['actual_full_payload_nonimage_bytes'] = actual
        return payload

    def persist_rejection_statistics(self):
        if self.host_action_interface_v3:
            write_json(self.output/'input_rejection_statistics.json', dict(
                action_interface_revision=HOST_ACTION_REVISION, **self.early_stop.statistics()))

    def _model(self, rollout=None):
        payload = self._payload(rollout)
        index = self.model_calls
        wire_bytes = len(encoded(payload))
        write_json(self.audit/f'model_{index:05d}_request.json', dict(
            payload_sha256=digest(payload), credential_label='minimax-user-provided', private_reasoning_withheld=True,
            wire_bytes=wire_bytes, local_wire_byte_limit=MAX_WIRE_BYTES,
            local_size_check_passed=wire_bytes <= MAX_WIRE_BYTES,
            visual_history=self.last_visual_audit,
            context_compaction=self.last_context_audit,
            image_data_replaced_with_hashes=True, request=public_copy(payload)))
        if wire_bytes > MAX_WIRE_BYTES:
            # Keep the full textual history: fail locally instead of secretly dropping it.
            raise ProviderFailure(f'Local request-size guard: {wire_bytes} bytes exceeds '
                                  f'{MAX_WIRE_BYTES}; no HTTP request sent', 'request_size')
        # Advance before the request: an uncertain call must never be silently replayed.
        self.model_calls += 1
        response, transport = self.transport.complete(payload)
        write_json(self.audit/f'model_{index:05d}_response.json', dict(
            transport=transport, private_reasoning_withheld=True, response=public_copy(response)))
        usage = response.get('usage') or {}
        if type(usage.get('prompt_tokens')) is int:
            self.last_prompt_tokens = usage['prompt_tokens']
        for key in self.token_usage:
            value = usage.get(key)
            if isinstance(value, int): self.token_usage[key] += value
        write_json(self.output/'token_usage.json', dict(model=MODEL, requests=self.model_calls,
            usage=self.token_usage, provider_reported_per_request=True))
        choices = response.get('choices')
        if not isinstance(choices, list) or len(choices) != 1:
            raise ProviderFailure('Exactly one provider choice is required', 'model_output')
        message = choices[0].get('message')
        if not isinstance(message, dict) or message.get('role', 'assistant') != 'assistant':
            raise ProviderFailure('Invalid provider assistant message', 'model_output')
        # Preserve reasoning_content exactly for providers requiring it in tool conversations.
        assistant = copy.deepcopy(message)
        assistant['role'] = 'assistant'
        if 'content' not in assistant: assistant['content'] = None
        return assistant, choices[0].get('finish_reason')

    def _handlers(self, rollout):
        handlers = dict(robodojo_start=rollout.start, robodojo_stop=lambda reason,cause,evidence_paths: self.early_stop.voluntary(rollout,reason,cause,evidence_paths))
        handlers['robodojo_act'] = rollout.act
        for spec in self.analysis.specs():
            name = spec['function']['name']
            handlers[name] = getattr(self.analysis, name)
        return handlers

    def dispatch(self, rollout, call):
        index = self.call_index
        self.call_index += 1
        name = call['function']['name']
        raw_arguments = call['function']['arguments']
        write_json(self.audit/f'call_{index:05d}_request.json', dict(call_id=call['id'],
            tool=name, arguments=raw_arguments, phase=rollout.phase, step_id=rollout.tick))
        arguments = raw_arguments
        rejection_category = None
        try:
            if isinstance(arguments, str):
                try: arguments = json.loads(arguments)
                except ValueError as error: raise InputError('Tool arguments must be a JSON object') from error
            if not isinstance(arguments, dict): raise InputError('Tool arguments must be a JSON object')
            handlers = self._handlers(rollout)
            if name not in handlers: raise InputError('Unknown or unavailable tool')
            # Signature mismatches are rejected BEFORE calling any handler.
            import inspect
            try: inspect.signature(handlers[name]).bind(**arguments)
            except TypeError as error: raise InputError('Tool arguments do not match the tool schema') from error
            packet = handlers[name](**arguments)
            success = True
        except InputError as error:
            self.errors += 1
            if self.host_action_interface_v3:
                rejection_category = 'physical_action' if isinstance(error, PhysicalActionInputError) else 'tool_format'
            packet = rejected_input(error, rollout, arguments, self.errors)
            if rejection_category is not None:
                packet['rejection_category'] = rejection_category
                packet['action_interface_revision'] = HOST_ACTION_REVISION
            attachments, success = [], False
        except EarlyStopReached:
            raise
        except BaseException as error:
            # No fallback, no re-invocation, no synthetic response after uncertain physical IO.
            write_json(self.audit/f'call_{index:05d}_fatal.json', dict(call_id=call['id'], tool=name,
                exception_type=type(error).__name__, phase=rollout.phase, step_id=rollout.tick,
                replay_permitted=False, handler_invocations=1))
            raise
        if success:
            attachments = []
            if name == 'view_image': packet, attachments = packet
            elif name in ('robodojo_start','robodojo_act'):
                # This is AFTER the physical handler. An attachment failure is fatal,
                # never a recoverable rejection which could encourage action replay.
                try:
                    for item in packet.get('images', []):
                        source = self.analysis.path(item['path'])
                        attachments.append(image_attachment(source))
                except Exception as error:
                    raise RuntimeError('Post-service image preparation failed; action must not be replayed') from error
        references = []
        if attachments:
            try:
                descriptors = ([dict(path=packet['path'])] if name == 'view_image' else packet['images'])
                if len(descriptors) != len(attachments):
                    raise ValueError('Image descriptors do not match attached images')
                for item, attachment in zip(descriptors, attachments):
                    source = self.analysis.path(item['path'])
                    known = self.image_sources.get(str(source), {})
                    camera = item.get('camera', known.get('camera'))
                    step_id = (known.get('step_id') if name == 'view_image' else rollout.tick)
                    view_path = source
                    if source.is_relative_to(self.agent):
                        # Agent scratch images can be overwritten. Preserve the bytes in the
                        # already-scoped, agent-read-only observation area for future re-view.
                        data = source.read_bytes()
                        archive = self.output/'observations/_minimax_visual_history'
                        archive.mkdir(parents=True, exist_ok=True)
                        view_path = archive/(hashlib.sha256(data).hexdigest() + source.suffix.lower())
                        try:
                            with view_path.open('xb') as stream: stream.write(data)
                        except FileExistsError:
                            if view_path.read_bytes() != data: raise ValueError('Image archive collision')
                    reference = image_reference(attachment, source, camera=camera, step_id=step_id,
                        tool=name, tool_call_id=call['id'], view_path=view_path)
                    self.image_sources[str(source)] = reference
                    self.image_sources[str(view_path)] = reference
                    references.append(reference)
            except Exception as error:
                raise RuntimeError('Post-service image provenance failed; action must not be replayed') from error
        write_json(self.audit/f'call_{index:05d}_result.json', dict(success=success, result=packet,
            attached_images=len(attachments), image_references=references,
            phase=rollout.phase, step_id=rollout.tick, rejection_category=rejection_category,
            host_output_dir=str(getattr(rollout, 'last_host_output_dir', '')) if
                self.host_action_interface_v3 and success and name in ('robodojo_start','robodojo_act') else None))
        try:
            self.early_stop.after_tool(rollout, name, success, rejection_category=rejection_category)
        finally:
            self.persist_rejection_statistics()
        return dict(success=success, result=packet), attachments, references

    def run(self, rollout):
        self.messages.append(dict(role='user', content=(
            'Operate the single authorized episode until native termination or evidence-backed early stop. '
            'Use the function tools and keep useful same-episode working notes. '
            'No decision-count limit is imposed. First call: ' + json.dumps(rollout.next_call()))))
        premature_endings = 0
        while rollout.phase != 'done':
            self.early_stop.before_request(rollout)
            assistant, finish = self._model(rollout)
            calls = assistant.get('tool_calls') or []
            if not calls:
                self.messages.append(assistant)
                premature_endings += 1
                if premature_endings > 2:
                    raise ProviderFailure('Model ended repeatedly without a required tool call; episode incomplete', 'model_output')
                self.messages.append(dict(role='user', content='The same episode is unfinished. Continue using the listed tools. Next call: ' + json.dumps(rollout.next_call())))
                if self.context_window is not None:
                    self.context_window.close_transaction(rollout)
                continue
            if not isinstance(calls, list): raise ProviderFailure('tool_calls must be a list', 'model_output')
            # Validate call identities and wire shape before any call has side effects.
            current_ids = set()
            for call in calls:
                if (not isinstance(call, dict) or call.get('type') != 'function' or
                        not isinstance(call.get('id'), str) or not call['id'] or
                        not isinstance(call.get('function'), dict) or
                        not isinstance(call['function'].get('name'), str) or
                        not isinstance(call['function'].get('arguments'), str)):
                    raise ProviderFailure('Malformed provider function call', 'model_output')
                if call['id'] in self.seen_call_ids or call['id'] in current_ids:
                    raise ProviderFailure('Duplicate tool-call identity; refusing action replay', 'model_output')
                current_ids.add(call['id'])
            self.seen_call_ids.update(current_ids)
            self.messages.append(assistant)
            visual_batches = []
            for call in calls:
                if rollout.phase == 'done':
                    write_json(self.audit/f'terminal_skipped_{self.call_index:05d}.json', dict(
                        call_id=call['id'], reason='native terminal already reached; no execution'))
                    return
                result, attachments, references = self.dispatch(rollout, call)
                self.messages.append(dict(role='tool', tool_call_id=call['id'], content=encoded(result).decode()))
                if attachments: visual_batches.append((attachments, references))
                premature_endings = 0
            # Chat Completions tool content is text. Images go in a legal user message
            # AFTER all corresponding tool results, maintaining the assistant-tool adjacency.
            if rollout.phase != 'done':
                for images, references in visual_batches:
                    self.visual_history.append(self.messages, images, references)
            if self.context_window is not None:
                self.context_window.close_transaction(rollout)
            write_json(self.output/'minimax_status.json', dict(model=MODEL, revision=REVISION,
                phase=rollout.phase, native_step_id=rollout.tick, model_calls=self.model_calls,
                tool_calls=self.call_index, input_rejections=self.errors,
                context_compaction_revision=CONTEXT_REVISION if self.context_window else None,
                action_interface_revision=HOST_ACTION_REVISION if self.host_action_interface_v3 else None,
                rejection_statistics=self.early_stop.statistics() if self.host_action_interface_v3 else None))
        # Never spend one extra request asking the model to summarize a terminal result.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--evaluation-method', choices=('gpt_only',), default='gpt_only')
    parser.add_argument('--sim-port', type=int, default=19113)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-decisions', type=int, default=0)
    parser.add_argument('--base-url', default=BASE_URL)
    parser.add_argument('--account-lock', type=Path, required=True)
    parser.add_argument('--credential-env', default='MINIMAX_API_KEY')
    parser.add_argument('--context-compaction-v2', action='store_true')
    parser.add_argument('--host-action-interface-v3', action='store_true')
    args = parser.parse_args()
    if args.max_decisions != 0:
        parser.error('This authorized evaluation uses native termination only: --max-decisions must be0')
    if args.credential_env != 'MINIMAX_API_KEY':
        parser.error('Only the independent MINIMAX_API_KEY credential is permitted')
    if args.base_url.rstrip('/') != BASE_URL:
        parser.error('Only the approved official MiniMax endpoint is permitted')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    # Remove from environment so even an accidental child cannot inherit the credential.
    secret = os.environ.pop(args.credential_env, None)
    if not secret: raise ValueError('Credential environment variable is missing')
    identity = inject_model_identity()
    write_json(args.output/'model_identity_substitution.json', identity)
    rollout = worker = None
    def terminate(signum, frame): raise KeyboardInterrupt('Owned MiniMax rollout interrupted')
    signal.signal(signal.SIGTERM, terminate)
    try:
        transport = ChatCompletions(args.base_url, secret, args.account_lock, timeout=600)
        worker = MiniMaxPolicy(args.output, transport, method=args.evaluation_method, model_identity=identity,
            context_compaction_v2=args.context_compaction_v2,
            host_action_interface_v3=args.host_action_interface_v3)
        from .robodojo_server.gpt_only_client import GPTOnlyTools
        rollout = GPTOnlyTools(args.output, args.task, sim_port=args.sim_port,
            seed=args.seed, max_decisions=0, prompt_sha256=worker.prompt_sha256,
            host_managed_output_dir=args.host_action_interface_v3)
        worker.run(rollout)
    except EarlyStopReached:
        pass
    except BaseException as error:
        # Exception messages from untrusted provider/model text are not public log input.
        category = ('interrupted' if isinstance(error, KeyboardInterrupt) else
                    error.category if isinstance(error, ProviderFailure) else 'infrastructure')
        write_json(args.output/'failure.json', dict(revision=REVISION, model=MODEL, category=category,
            exception_type=type(error).__name__, completed=False,
            retryable=False, stop_campaign=getattr(error, 'stop_campaign', False),
            error=str(error).replace(secret,'[credential withheld]') if isinstance(error, ProviderFailure) else 'Controller failure; inspect scoped call audit',
            provider_error=error.public_error if isinstance(error, ProviderFailure) else None,
            episode_id=rollout.episode if rollout else None, step_id=rollout.tick if rollout else 0,
            physical_replay_permitted=False))
        if rollout is not None and rollout.episode is not None and rollout.phase != 'done':
            try: rollout.finish('controller_error')
            except Exception: pass
        raise RuntimeError('MiniMax episode stopped; inspect failure.json and owned service logs') from None
    finally:
        if worker is not None:
            worker.persist_rejection_statistics()
        if rollout is not None: rollout.close()
        secret = None


if __name__ == '__main__':
    main()
