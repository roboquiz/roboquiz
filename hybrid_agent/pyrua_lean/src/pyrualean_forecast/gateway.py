"""Literal Chat requests with credential isolation and cumulative reservations.

No model substitution, image compaction, effort override or episode request cap.
Use the original shared API usage ledger; the separate historical local-model
ledger contributes only its NEW counters (its embedded prior is not added twice).

Routes (2026-11-07 ~23:40 Beijing, user decision relayed by the fork session): besides the
internal gateway (``gateway``), a second DeepSeek deployment on Volcano Ark (``ark``) with its
own credential file, inflight slots, usage ledger and audit log.  The two deployments differ
(returned model ``deepseek-v4-1-flash-economy-261017`` vs ``deepseek-v4.1-flash``), so
every unit records its route and the analysis stratifies by route.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

MODEL = os.environ.get("ROBOEXAM_VLM_MODEL", "deepseek-v4.1-flash")
ENDPOINT = os.environ.get("ROBOEXAM_GATEWAY_ENDPOINT", "http://127.0.0.1:8000/v1/chat/completions")
KEY_FILE_LEGACY = "./runs/pyrualean_acwm_20261102_v1/gateway.key"
KEY_FILE = os.environ.get("ROBOEXAM_GATEWAY_KEY_FILE", "./runs/jobs/gateway_deepseek_v2.env")
ADAPTIVE_JOB = "./runs/jobs"
#: API routes.  ``key_format`` ``plain`` = the file holds the key; ``env`` = KEY=VALUE lines whose key variable is
#: ``key_var`` (optional <PREFIX>_BASE_URL / <PREFIX>_MODEL lines are checked against the route; nothing is printed).
#: The gateway route keeps its legacy plain key path in ``legacy_key_file`` for audit only.
ROUTES = {
    "gateway": dict(endpoint=ENDPOINT, model=MODEL, key_file=KEY_FILE, key_format="env", key_var="GATEWAY_API_KEY", legacy_key_file=KEY_FILE_LEGACY,
                    # 2026-11-08 22:15: a separate slot directory with its own limit for exports from this commit on.  The running
                    # b37bb11 and earlier processes keep http_slots (cap 12); raising its limit above 12 stalled them (21:35-22:11).
                    slot_dir="./runs/jobs",
                    inflight_cap=32, initial_inflight=1, usage_file="api_usage.json", audit_file="api_audit.jsonl",
                    local_usage=True, expected_model_prefix=None, purpose="native_deepseek_optional_acwm_v1"),
    "ark": dict(endpoint="https://ark.cn-beijing.volces.com/api/v3/chat/completions", model="ep-20261104152454-pqwh6",
                key_file=ADAPTIVE_JOB + "/ark_deepseek.env", key_format="env", key_var="ARK_API_KEY", slot_dir=ADAPTIVE_JOB + "/http_slots_ark",
                inflight_cap=16, initial_inflight=6, usage_file="api_usage_ark.json", audit_file="api_audit_ark.jsonl",
                local_usage=False, expected_model_prefix="deepseek-v4-1-flash", purpose="native_deepseek_ark_v14_3"),
}
EMPTY_USAGE = dict(requests=0, development_requests=0, input_tokens=0, output_tokens=0, pending_input=0, pending_output=0,
                   unknown_usage_requests=0, unreported_input_reserve=0, unreported_output_reserve=0, rate_limited_requests=0)
OLD = Path("./runs/evaluation")
LOCAL_USAGE = Path("./runs/evaluation")
# v14 only: the user extended the original 1794043752 (2026-11-07 17:29:12 Beijing) deadline on
# 2026-11-07 ~16:36 Beijing ('延长并授权'); GPU-hour caps (100 total / 30 development) are unchanged.
DEADLINE_ORIGINAL = 1794043752
DEADLINE = 1794268800   # 2026-11-10 08:00:00 Beijing (2026-11-08 16:10 decision; accounting.DEADLINE)
#: 2026-11-08 16:10 Beijing (user decision, relayed): 网关路由累计输入 token 上限取消（账本照记，只去掉拒绝）; the same holds for our
#: other cumulative caps (output tokens, requests, development requests): the ledger keeps counting and marks requests sent past a
#: former cap in ``over_former_cap``; nothing is refused for it any more.
USAGE_CAPS_ENFORCED = False
#: 2026-11-09 user decision (relayed): the gateway's upstream content filter (HTTP 400 ``DataInspectionFailed``, "Input image data
#: may contain inappropriate content") is recovered inside the request instead of ending the episode, for B and C alike:
#: (a) the identical request is resent up to CONTENT_FILTER_RESENDS times with the runtime's short transient backoff;
#: (b) still refused: the images new in this request (not in any accepted request) are replaced, in this and every later request of
#:     the episode, by CONTENT_FILTER_TEXT, and the request is resent once;
#: (c) still refused: the actual 400 reaches the runtime (planner_error) and ``provider_content_filter.json`` marks the episode
#:     exhausted; the pool slot reruns the unit once under a new identity (infra reason provider_content_filter).
#: Prompt, policy and forecast delivery are untouched; each step is an ``openai_events.jsonl`` event of type content_filter_recovery.
CONTENT_FILTER_MARK = "DataInspectionFailed"
CONTENT_FILTER_RESENDS = 3
CONTENT_FILTER_TEXT = "[image not shown: the API provider rejected this image] 该图像被服务端拒绝，无法显示"


def image_sha(part):
    url = part["image_url"]["url"]
    return hashlib.sha256(base64.b64decode(url.split(";base64,", 1)[1], validate=True)).hexdigest()


def substitute_images(body, refused):
    """Replace every image part whose bytes are in ``refused`` by the CONTENT_FILTER_TEXT text part (in place); the replaced hashes."""
    replaced = []
    def visit(value):
        if isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, dict) and item.get("type") == "image_url" and refused:
                    sha = image_sha(item)
                    if sha in refused:
                        value[i] = dict(type="text", text=CONTENT_FILTER_TEXT); replaced.append(sha); continue
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
    visit(body.get("messages", []))
    return replaced


def audit_body(body, blobs):
    images = []
    def visit(value):
        if isinstance(value, dict):
            if value.get("type") == "image_url":
                url = value["image_url"]["url"]
                if not url.startswith("data:image/") or ";base64," not in url:
                    raise ValueError("Only literal image bytes may be sent")
                raw = base64.b64decode(url.split(";base64,", 1)[1], validate=True)
                sha = hashlib.sha256(raw).hexdigest(); path = blobs/(sha+".png")
                if not path.exists():
                    path.write_bytes(raw)
                item = dict(sha256=sha, bytes=len(raw), path=str(path))
                images.append(item)
                return dict(type="image_ref", **item)
            return {k:visit(v) for k,v in value.items()}
        if isinstance(value, list):
            return [visit(x) for x in value]
        return value
    return visit(body), images


def assistant_key(message):
    # Match the native runtime's normalization, including reasoning-only turns.
    calls=message.get('tool_calls') or []
    content=message.get('content')
    if not calls and not isinstance(content,str):content=''
    return json.dumps([content,[x.get('id') for x in calls]],ensure_ascii=False)


def read_credential(path, key_format, route):
    """The bearer key from ``path``; for ``env`` files also check base URL and model against the route."""
    text = Path(path).read_text()
    if key_format == "plain":
        key = text.strip()
    else:
        values = {}
        for line in text.splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                name, value = line.split("=", 1); values[name.strip()] = value.strip().strip('"').strip("'")
        var = route.get("key_var", "ARK_API_KEY"); prefix = var.rsplit("_API_KEY", 1)[0]
        key = values.get(var, "")
        base = values.get(prefix + "_BASE_URL", "").rstrip("/")
        if base and base + "/chat/completions" != route["endpoint"]:
            raise ValueError("Credential file base URL does not match the route endpoint")
        if values.get(prefix + "_MODEL") and values[prefix + "_MODEL"] != route["model"]:
            raise ValueError("Credential file model does not match the route model")
    if not key:
        raise ValueError("Empty API credential")
    return key


class GatewayTransport:
    def __init__(self, out, *, split="development", route="gateway", key_file=None,
                 usage_root=OLD, local_usage=LOCAL_USAGE, deadline=DEADLINE, slot_dir=None):
        if route not in ROUTES:
            raise ValueError(f"Unknown API route {route!r}; known: {tuple(ROUTES)}")
        self.route = route; self.config = dict(ROUTES[route])
        self.endpoint = self.config["endpoint"]; self.model = self.config["model"]
        self.out = Path(out); self.out.mkdir(parents=True, exist_ok=True)
        self.blobs = self.out/"image_blobs"; self.blobs.mkdir(exist_ok=True)
        self.key = read_credential(key_file or self.config["key_file"], self.config["key_format"], self.config)
        self.root = Path(usage_root)
        self.local_usage = Path(local_usage) if (self.config["local_usage"] and local_usage) else None
        self.usage_file = self.root/self.config["usage_file"]; self.audit_file = self.root/self.config["audit_file"]
        self.split = split; self.deadline = deadline; self.requests = 0; self.reasoning = {}
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.parameter_error_streak=0; self.rate_limit_streak=0
        self.content_filter_streak=0; self.refused_images=set(); self.accepted_images=set(); self.content_filter_events=[]
        self.slot_dir=Path(slot_dir or self.config["slot_dir"])
        self.slot_dir.mkdir(parents=True,exist_ok=True)
        try:
            with (self.slot_dir/'limit.json').open('x') as stream:json.dump(dict(max_inflight=self.config["initial_inflight"]),stream)
        except FileExistsError:pass

    def _ledger(self):
        """The route's usage ledger (created with zero counters under the lock when missing)."""
        if not self.usage_file.exists():
            if self.route == "gateway":
                raise FileNotFoundError(str(self.usage_file))
            self.usage_file.write_text(json.dumps(dict(EMPTY_USAGE, route=self.route, created_unix=time.time()), indent=2)+"\n")
        return json.loads(self.usage_file.read_text())

    def _local(self):
        if self.local_usage is None:
            return dict(EMPTY_USAGE, pending={})
        return json.loads(self.local_usage.read_text())

    @contextmanager
    def _slot(self,timeout_s):
        started=time.monotonic();handle=None;chosen=None
        while handle is None:
            if time.monotonic()-started>=timeout_s:raise TimeoutError('Shared API inflight queue deadline')
            requested=int(json.loads((self.slot_dir/'limit.json').read_text())['max_inflight'])
            # An out-of-range limit is clamped and recorded, never raised: a raise here is waited out as a transient provider
            # error and stalls every episode on the route (2026-11-08 21:35-22:11).
            count=min(max(requested,1),self.config["inflight_cap"])
            for i in range(count):
                stream=(self.slot_dir/f'slot_{i}.lock').open('a+')
                try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:stream.close();continue
                handle=stream;chosen=i;break
            if handle is None:time.sleep(.2)
        wait=time.monotonic()-started
        with (self.out/'slot_wait.jsonl').open('a') as stream:stream.write(json.dumps(dict(wait_s=wait,slot=chosen,cap=count,
            **({'requested_limit_clamped':requested} if requested!=count else {})))+'\n')
        try:yield max(1.,timeout_s-wait)
        finally:handle.close()

    def _reserve(self, inputs, outputs):
        with (self.root/"api_budget.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            d = self._ledger()
            local = self._local()
            if time.time() >= self.deadline:
                raise RuntimeError("Original cumulative wall deadline reached")
            over = []
            if d["requests"] + local["requests"] >= 20000:
                over.append("requests")
            if self.split == "development" and d["development_requests"] + local["development_requests"] >= 4000:
                over.append("development_requests")
            for metric, amount, limit in (("input", inputs, 1_000_000_000), ("output", outputs, 50_000_000)):
                used = sum(d.get(k, 0) for k in (metric+"_tokens", "unreported_"+metric+"_reserve", "pending_"+metric))
                used += local.get(metric+"_tokens", 0)+local.get("unreported_"+metric+"_reserve", 0)
                used += sum(x.get(metric, 0) for x in local.get("pending", {}).values())
                if used+amount > limit:
                    over.append(metric+"_tokens")
            if over and USAGE_CAPS_ENFORCED:
                raise RuntimeError("Cumulative " + ", ".join(over) + " limit")
            if over:
                counts = d.setdefault("over_former_cap", {})
                for name in over:
                    counts[name] = counts.get(name, 0) + 1
            d["requests"] += 1
            if self.split == "development":
                d["development_requests"] += 1
            d["pending_input"] += inputs; d["pending_output"] += outputs
            self.usage_file.write_text(json.dumps(d, indent=2)+"\n")
            return d["requests"]

    #: HTTP statuses the provider returns before any token is processed: nothing is billed, so nothing is reserved.
    UNBILLED_STATUSES = (400, 401, 403, 404, 413, 422, 429)

    def _settle(self, inputs, outputs, usage, status=None):
        with (self.root/"api_budget.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            d = self._ledger()
            d["pending_input"] -= inputs; d["pending_output"] -= outputs
            if {"prompt_tokens", "completion_tokens"} <= set(usage):
                d["input_tokens"] += int(usage["prompt_tokens"]); d["output_tokens"] += int(usage["completion_tokens"])
            elif status in self.UNBILLED_STATUSES:
                # 2026-11-08: a rate limit (429) or a request refused before processing bills no tokens; reserving its bound
                # let 1163 Ark 429s exhaust the 1e9 input cap and end five batch-06 episodes (ledger amendment recorded).
                d["rate_limited_requests"] = d.get("rate_limited_requests", 0) + (1 if status == 429 else 0)
            else:
                d["unknown_usage_requests"] += 1
                d["unreported_input_reserve"] += inputs; d["unreported_output_reserve"] += outputs
            self.usage_file.write_text(json.dumps(d, indent=2)+"\n")

    def _content_filter_event(self, stage, request_id, status, runtime_status, shas, refused, substituted):
        """One content_filter_recovery event in the episode's openai_events.jsonl and the episode summary file."""
        event = dict(t=round(time.time(), 3), type="content_filter_recovery", stage=stage, request_id=request_id, status=status,
                     runtime_status=runtime_status, streak=self.content_filter_streak, images_in_request=len(shas),
                     images_refused_now=refused, images_substituted=substituted, refused_images_total=sorted(self.refused_images))
        self.content_filter_events.append(event)
        episode = self.out.parent
        with (episode / "openai_events.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        summary = dict(schema="pyrualean.provider_content_filter.v1", route=self.route, exhausted=stage == "exhausted",
                       resends_allowed=CONTENT_FILTER_RESENDS, replacement_text=CONTENT_FILTER_TEXT, events=self.content_filter_events)
        tmp = episode / ".provider_content_filter.json.tmp"; tmp.write_text(json.dumps(summary, indent=2) + "\n")
        tmp.replace(episode / "provider_content_filter.json")

    def __call__(self, url, body, timeout_s):
        with self._slot(timeout_s) as remaining:
            return self._post(url,body,remaining)

    def _post(self,url,body,timeout_s):
        if url != self.endpoint or body.get("model") != self.model:
            raise ValueError("Frozen DeepSeek model/endpoint mismatch for route " + self.route)
        body = copy.deepcopy(body)
        # Native runtime excludes provider-specific fields. Restore every actual
        # assistant turn, including empty reasoning and turns without tool calls.
        # Empty structural fields do not invent reasoning omitted by upstream.
        occurrences={}
        for message in body["messages"]:
            if message.get('role')!='assistant':continue
            key=assistant_key(message);index=occurrences.get(key,0);occurrences[key]=index+1
            values=self.reasoning.get(key,[])
            if index<len(values):message['reasoning_content']=values[index]
            else:message.setdefault('reasoning_content','')
        substituted = substitute_images(body, self.refused_images)
        audit, images = audit_body(body, self.blobs)
        text = json.dumps(audit, ensure_ascii=False)
        bound = max(128000, len(text.encode())+16384*len(images))
        maximum = int(body.get("max_tokens", 8192))
        request_id = self._reserve(bound, maximum)
        raw = json.dumps(body, ensure_ascii=False).encode(); started = time.monotonic()
        self.requests += 1
        def safe(value):
            return json.loads(json.dumps(value).replace(self.key, "[REDACTED]"))
        path = self.out/f"request_{request_id:05d}.json"
        path.write_text(json.dumps(safe(dict(request=audit, images=images, id=request_id,
                    request_sha256=hashlib.sha256(raw).hexdigest(), split=self.split,
                    accounting_input_bound=bound, input_reasoning_restored=True)), ensure_ascii=False)+"\n")
        req = urllib.request.Request(url, raw, headers={"Content-Type":"application/json", "Authorization":"Bearer "+self.key})
        status = None; answer = None; error = None
        try:
            with self.opener.open(req, timeout=min(timeout_s, max(1., self.deadline-time.time()))) as response:
                status = response.status; answer = json.load(response)
        except urllib.error.HTTPError as exc:
            status = exc.code; error = exc.read(16384).decode(errors="replace").replace(self.key, "[REDACTED]")
        except Exception as exc:
            error = (type(exc).__name__+": "+str(exc)).replace(self.key, "[REDACTED]")
        returned = (answer or {}).get("model")
        prefix=self.config.get("expected_model_prefix")
        model_mismatch=bool(status==200 and prefix and returned and not str(returned).startswith(prefix))
        answer = safe(answer)
        usage = (answer or {}).get("usage") or {}
        self._settle(bound, maximum, usage, status)
        # A byte-identical 8192-token request that this gateway rejected was
        # accepted twice on replay. Retry this one diagnosed mixed-route error,
        # at most twice consecutively, preserving the actual HTTP400 and body.
        conflict=status==400 and maximum==8192 and all(x in (error or '') for x in
            ('max_tokens','4096','8192','4000008'))
        if conflict:self.parameter_error_streak+=1
        else:self.parameter_error_streak=0
        runtime_status=503 if conflict and self.parameter_error_streak<=2 else status
        shas = [x["sha256"] for x in images]
        refused_now = status == 400 and CONTENT_FILTER_MARK in (error or "")
        if refused_now:
            self.content_filter_streak += 1
            stage = "resend" if self.content_filter_streak <= CONTENT_FILTER_RESENDS else "exhausted"
            fresh = []
            if self.content_filter_streak == CONTENT_FILTER_RESENDS + 1:
                fresh = [x for x in dict.fromkeys(shas) if x not in self.accepted_images and x not in self.refused_images]
                if fresh:
                    self.refused_images.update(fresh); stage = "image_substituted"
            if stage != "exhausted":
                runtime_status = 503          # waited out by the runtime's transient backoff, then resent
            self._content_filter_event(stage, request_id, status, runtime_status, shas, fresh, substituted)
        elif status == 200:
            if self.content_filter_streak:
                self._content_filter_event("recovered", request_id, status, status, shas, [], substituted)
            self.content_filter_streak = 0; self.accepted_images.update(shas)
        # A deployment other than the one the route names is a mismatch, never silently accepted.
        if status==429:self.rate_limit_streak+=1     # the native runtime waits a rate limit out (not a retry)
        else:self.rate_limit_streak=0
        record = dict(id=request_id, status=status,runtime_status=runtime_status,
                      content_filter_streak=self.content_filter_streak if refused_now else 0, images_substituted=substituted,
                      bounded_same_parameter_route_retry=runtime_status!=status, route=self.route,
                      model_mismatch=model_mismatch, rate_limit_streak=self.rate_limit_streak,
                      response=answer, error=error,
                      elapsed_s=time.monotonic()-started, returned_model=(answer or {}).get("model"),
                      usage=usage, API_USD=None, cost_status="gateway billing/rate unverified; usage retained, never assumed free")
        (self.out/f"response_{request_id:05d}.json").write_text(json.dumps(record, ensure_ascii=False)+"\n")
        with (self.root/'api_budget.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with self.audit_file.open("a") as stream:
                stream.write(json.dumps(dict(id=request_id, episode=str(self.out.parent), split=self.split,
                       purpose=self.config["purpose"], route=self.route, status=status,
                       seconds=record["elapsed_s"], requested_model=self.model, returned_model=record["returned_model"],
                       usage=usage or None, error=error, request_file=str(path),
                       runtime_status=runtime_status,
                       API_USD=None, image_hashes=[x["sha256"] for x in images]), ensure_ascii=False)+"\n")
        # The native loop consumes only choices[0]. Retain repetitions in order
        # rather than merging distinct reasoning-only replies with empty content.
        for choice in (answer or {}).get("choices", [])[:1]:
            message = choice.get("message") or {}
            reasoning=message.get('reasoning_content')
            if reasoning is None:reasoning=message.get('reasoning')
            if reasoning is None:reasoning=''
            self.reasoning.setdefault(assistant_key(message),[]).append(reasoning)
        if error and status is None:
            raise RuntimeError(error)
        if model_mismatch:
            raise RuntimeError(f"Route {self.route} answered from an unexpected deployment: {returned}")
        return runtime_status, answer if answer is not None else dict(error=dict(message=error))
