"""Development-only Responses bridge and a cash ceiling; never changes the primary model.

Pricing checked 2026-11-03 at https://developers.openai.com/api/docs/pricing.
No hosted tools, no automatic retry, no implicit cache writes, standard processing.
"""
import base64
import copy
import fcntl
import hashlib
import json
import math
import stat
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .config import RUN, JOB, LIMITS
from .transport import BudgetExceeded

OPENAI_ROOT = "https://api.openai.com/v1"
PILOT = "openai_development_pilot_20261103_v1"
PRICES = {
    "gpt-6.1-sol": dict(input=2., cached=.10, write=2.50, output=10.),
    "gpt-6-astra": dict(input=10., cached=1., write=12.50, output=50.),
}
POLICY = dict(schema=10, user_reported_credit_usd=68., pilot_cap_usd=None,
    max_generations=10000, max_http_requests=20000, max_output_tokens=8192,
    max_input_tokens=1041808, reasoning_effort="low", service_tier="default",
    prices_per_million=PRICES, price_date="2026-11-03",
    price_source="https://developers.openai.com/api/docs/pricing",
    account_balance_verified=False, historical_goal_budget_reset=False,
    long_context_pricing={"gpt-6.1-sol": dict(threshold_input_tokens=272000, input_cache_multiplier=2., output_multiplier=1.5)},
    input_reservation="Official input-count preflight before every request; same model-visible native full history",
    scope="Preserve all history; user-authorized initial5 then up to20 fixed evaluation24 ID cases across tasks, adaptive only, no extra arms or frozen score replays; API cash ceiling waived for this scope",
    missing_usage="retain full reservation; never assume a failed generation cost zero",
    accounting="API token usage times published prices is an estimate, not an invoice; credit remaining excludes unrelated account activity")


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def empty_budget():
    return dict(policy=copy.deepcopy(POLICY), http_requests=0, generations=0, estimated_spent_usd=0.,
        unknown_reserved_usd=0., pending={}, accounted_upper_usd=0.,
        task_only_remaining_credit_usd=POLICY['user_reported_credit_usd'])


def initialize_budget():
    root = RUN/PILOT; root.mkdir(exist_ok=True)
    with (RUN/'api_budget.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path = root/'budget.json'
        if not path.exists(): save(path,empty_budget())
        elif json.loads(path.read_text())['policy'] != POLICY:
            raise ValueError('Existing pilot budget has a different policy; never reset it')


def message_key(message):
    return tuple(c["id"] for c in message.get("tool_calls", [])) or (
        "text", json.dumps(message.get("content"), sort_keys=True))


def to_responses(body, model, previous_outputs=None, *, reasoning_effort='low',parallel_tool_calls=False,cache_policy='explicit'):
    """Preserve literal images, function arguments and call IDs. No DeepSeek fields."""
    if model not in PRICES:
        raise ValueError("Model not allowed in this bounded pilot")
    if reasoning_effort not in ('low','medium','high'):raise ValueError('Unqualified reasoning effort')
    result = dict(model=model, input=[], store=False, stream=False,
        include=["reasoning.encrypted_content"], reasoning=dict(effort=reasoning_effort),
        service_tier="default", parallel_tool_calls=False,
        # With no breakpoints this disables cache reads/writes and simplifies accounting.
        prompt_cache_options=dict(mode="explicit"),
        max_output_tokens=body.get("max_tokens", 8192))
    if parallel_tool_calls is None:result.pop('parallel_tool_calls')
    else:result['parallel_tool_calls']=parallel_tool_calls
    if cache_policy=='provider_default':result.pop('prompt_cache_options')
    elif cache_policy!='explicit':raise ValueError('Unknown prompt cache policy')
    previous_outputs = previous_outputs or {}
    for message_index, message in enumerate(body["messages"]):
        role = message["role"]
        if role == "tool":
            result["input"].append(dict(type="function_call_output",
                call_id=message["tool_call_id"], output=message.get("content") or ""))
            continue
        if role == "assistant":
            replay_key = ("message_index", message_index) if ("message_index", message_index) in previous_outputs else message_key(message)
            if replay_key in previous_outputs:
                # Reasoning items must accompany function calls across turns under store:false.
                result["input"].extend(copy.deepcopy(previous_outputs[replay_key]))
                continue
        if role not in ("system", "developer", "user", "assistant"):
            raise ValueError("Unsupported message role")
        content = message.get("content")
        if content:
            if isinstance(content, str):
                result["input"].append(dict(role=role, content=content))
            else:
                parts = []
                for part in content:
                    if part["type"] == "text":
                        parts.append(dict(type="output_text" if role == "assistant" else "input_text", text=part["text"]))
                    elif part["type"] == "image_url" and role == "user":
                        parts.append(dict(type="input_image", image_url=part["image_url"]["url"],
                            detail=part["image_url"].get("detail", "auto")))
                    else:
                        raise ValueError("Unsupported content block; nothing silently discarded")
                result["input"].append(dict(role=role, content=parts))
        for call in message.get("tool_calls", []):
            fn = call["function"]
            result["input"].append(dict(type="function_call", call_id=call["id"],
                name=fn["name"], arguments=fn["arguments"]))
    tools = []
    for tool in body.get("tools", []):
        if tool["type"] != "function":
            raise ValueError("Only local function tools allowed")
        fn = tool["function"]
        tools.append(dict(type="function", name=fn["name"],
            description=fn.get("description", ""), parameters=fn["parameters"], strict=False))
    if tools:
        result["tools"] = tools
        choice = body.get("tool_choice", "auto")
        result["tool_choice"] = dict(type="function", name=choice["function"]["name"]) if isinstance(choice, dict) else choice
    maximum = result["max_output_tokens"]
    if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= POLICY["max_output_tokens"]:
        raise ValueError("Invalid output token limit")
    return result


def chat_response(response):
    calls, text = [], []
    for item in response.get("output", []):
        if item["type"] == "function_call":
            calls.append(dict(id=item["call_id"], type="function",
                function=dict(name=item["name"], arguments=item["arguments"])))
        elif item["type"] == "message":
            for part in item.get("content", []):
                if part["type"] == "output_text":
                    text.append(part["text"])
                elif part["type"] == "refusal":
                    text.append(part["refusal"])
    message = dict(role="assistant", content="\n".join(text) or None)
    if calls:
        message["tool_calls"] = calls
    tokens = response.get("usage") or {}
    usage = dict(prompt_tokens=tokens.get("input_tokens"), completion_tokens=tokens.get("output_tokens"),
        prompt_tokens_details=tokens.get("input_tokens_details", {}),
        completion_tokens_details=tokens.get("output_tokens_details", {}))
    return dict(id=response.get("id"), model=response.get("model"), usage=usage,
        choices=[dict(message=message, finish_reason="tool_calls" if calls else "stop")])


def static_prompt_cache(body):
    """Mark the existing instruction prefix; do not change its text or images."""
    result=copy.deepcopy(body)
    for message in result['input']:
        if message.get('role')!='user' or not isinstance(message.get('content'),list):continue
        for part in message['content']:
            if part.get('type')=='input_text':
                part['prompt_cache_breakpoint']={'mode':'explicit','ttl':'30m'}
                result['prompt_cache_key']='pyrualean-static-'+hashlib.sha256(part['text'].encode()).hexdigest()[:24]
                return result
    raise ValueError('Missing static user instruction prefix')


def cost_usd(model, usage):
    """Output already includes reasoning: never charge reasoning a second time."""
    if not usage or not all(isinstance(usage.get(k), int) and not isinstance(usage[k], bool) and usage[k] >= 0
                            for k in ("input_tokens", "output_tokens")):
        return None
    p = PRICES[model]
    details = usage.get("input_tokens_details") or {}
    cached = details.get("cached_tokens", 0)
    written = details.get("cache_write_tokens", 0)
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in (cached, written)) or cached + written > usage["input_tokens"]:
        return None
    ordinary = usage["input_tokens"] - cached - written
    long = model == "gpt-6.1-sol" and usage["input_tokens"] > 272000
    return ((ordinary*p["input"] + cached*p["cached"] + written*p["write"])*(2. if long else 1.) + usage["output_tokens"]*p["output"]*(1.5 if long else 1.))/1e6


class OpenAITransport:
    """Only development capability diagnostics. Original token/request counters persist."""
    def __init__(self, out, model="gpt-6.1-sol", *, split="development", purpose="openai_capability_diagnostic", key_file=None, https_proxy=None, persistent_http=False, reasoning_effort='low',cache_static_prompt=False,
                 episode_request_limit=LIMITS['episode_requests'], history_policy='compact', http_timeout_cap_s=120, transport_envelope='legacy',parallel_tool_calls=False,cache_policy='explicit'):
        if not (split=='development' and purpose.startswith(('openai_capability_diagnostic','openai_development_episode')) or
                split=='test' and purpose=='openai_full_episode_evaluation_dataset_id'):
            raise ValueError('OpenAI request outside authorized development/evaluation scope')
        if model not in PRICES:
            raise ValueError("Model not allowed")
        self.out = Path(out); self.out.mkdir(parents=True, exist_ok=True)
        self.model = model; self.purpose = purpose; self.split=split; self.previous_outputs = {}; self.requests = 0
        if reasoning_effort not in ('low','medium','high'):raise ValueError('Unqualified reasoning effort')
        self.reasoning_effort=reasoning_effort
        if history_policy not in ('compact', 'full', 'semantic_images'):raise ValueError('Unknown history policy')
        self.episode_request_limit=episode_request_limit
        self.history_policy=history_policy
        self.http_timeout_cap_s=http_timeout_cap_s
        self.transport_envelope=transport_envelope
        self.parallel_tool_calls=parallel_tool_calls;self.cache_policy=cache_policy
        self.cache_static_prompt=cache_static_prompt
        self.episode_mode=purpose.startswith('openai_development_episode') or purpose=='openai_full_episode_evaluation_dataset_id'
        self.episode_limit_hit=False;self.context_policy=None
        if https_proxy:
            proxy = urllib.parse.urlsplit(https_proxy)
            if proxy.scheme != 'http' or proxy.hostname != '127.0.0.1' or not proxy.port or proxy.username or proxy.password:
                raise ValueError('Only an explicit loopback HTTPS CONNECT tunnel is accepted')
        self.https_proxy = https_proxy
        self.http_client = None
        if persistent_http:
            import httpx
            self.http_client = httpx.Client(proxy=https_proxy,trust_env=False,timeout=120.,
                limits=httpx.Limits(max_keepalive_connections=1,max_connections=1,keepalive_expiry=300.),
                transport=None)  # Default transport performs no automatic retries.
        self.root = RUN / PILOT; self.root.mkdir(exist_ok=True)
        from .credential_pool import CredentialPool
        self.credential_pool=None if key_file else CredentialPool(JOB)
        self.key_file = Path(key_file) if key_file else self.credential_pool.current()[0]
        if stat.S_IMODE(self.key_file.stat().st_mode) & 0o077:
            raise ValueError("Credential file must have mode 0600 or stricter")
        self.key = self.key_file.read_text().strip()
        if not self.key:
            raise ValueError("Empty credential")

    def close(self):
        if self.http_client is not None:self.http_client.close()

    def _await_owned_proxy(self,timeout_s):
        if not self.https_proxy:return
        address=urllib.parse.urlsplit(self.https_proxy)
        deadline=time.monotonic()+min(30.,timeout_s)
        while True:
            try:
                with socket.create_connection((address.hostname,address.port),timeout=1):return
            except OSError:
                if time.monotonic()>=deadline:raise RuntimeError('Owned SSH proxy unavailable after bounded wait; no model request issued')
                time.sleep(.25)

    def _audit(self, value):
        images = []
        def walk(x):
            if isinstance(x, dict):
                if x.get("type") == "input_image":
                    url = x["image_url"]
                    if not url.startswith("data:image/") or ";base64," not in url:
                        raise ValueError("Only frozen literal image bytes are accepted")
                    raw = base64.b64decode(url.split(";base64,", 1)[1], validate=True)
                    sha = hashlib.sha256(raw).hexdigest()
                    path = RUN / "image_blobs" / (sha + ".png"); path.parent.mkdir(exist_ok=True)
                    if not path.exists():
                        try:
                            with path.open("xb") as f: f.write(raw)
                        except FileExistsError: pass
                    item = dict(sha256=sha, path=str(path), bytes=len(raw)); images.append(item)
                    return dict(type="image_ref", detail=x.get("detail"), **item)
                return {k:walk(v) for k,v in x.items()}
            if isinstance(x, list): return [walk(v) for v in x]
            return x.replace(self.key, "[REDACTED]") if isinstance(x, str) else x
        return walk(value), images

    def _reserve(self, kind, input_bound=0, maximum=0):
        long = self.model == "gpt-6.1-sol" and input_bound > 272000
        cash = (input_bound*PRICES[self.model]["write"]*(2. if long else 1.) + maximum*PRICES[self.model]["output"]*(1.5 if long else 1.))/1e6
        with (RUN/"api_budget.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = RUN/"api_usage.json"; usage = json.loads(path.read_text())
            money_path = self.root/"budget.json"
            money = json.loads(money_path.read_text()) if money_path.exists() else empty_budget()
            if money["policy"] != POLICY: raise ValueError("Pilot policy changed; keep prior identity and costs")
            if usage["requests"] >= LIMITS["requests"] or self.split=='development' and usage["development_requests"] >= LIMITS["development_requests"]:
                raise BudgetExceeded("Original goal development allowance exhausted")
            if money["http_requests"] >= POLICY["max_http_requests"] or kind == "generation" and money["generations"] >= POLICY["max_generations"]:
                raise BudgetExceeded("OpenAI pilot request cap")
            exposed = money["estimated_spent_usd"] + money["unknown_reserved_usd"] + sum(x["usd"] for x in money["pending"].values())
            if POLICY['pilot_cap_usd'] is not None and exposed + cash > POLICY['pilot_cap_usd'] + 1e-10: raise BudgetExceeded("OpenAI pilot cash ceiling")
            for key, pending, reserve in (("input_tokens", "pending_input", input_bound), ("output_tokens", "pending_output", maximum)):
                if usage[key] + usage["unreported_"+key.split('_')[0]+"_reserve"] + usage[pending] + reserve > LIMITS[key]:
                    raise BudgetExceeded("Original goal token allowance exhausted")
            usage["requests"] += 1; usage["development_requests"] += int(self.split=='development')
            rid = usage["requests"]; usage["pending_input"] += input_bound; usage["pending_output"] += maximum
            money["http_requests"] += 1; money["generations"] += int(kind == "generation")
            money["pending"][str(rid)] = dict(kind=kind, usd=cash, input_bound=input_bound, max_output=maximum)
            money['accounted_upper_usd'] = exposed + cash
            money['task_only_remaining_credit_usd'] = POLICY['user_reported_credit_usd'] - money['accounted_upper_usd']
            # Persist the cash reservation before any network operation. A crash retains it.
            save(money_path, money); save(path, usage)
        return rid

    def _finish(self, rid, kind, status, answer, error, seconds, request_id):
        tokens = (answer or {}).get("usage")
        with (RUN/"api_budget.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = RUN/"api_usage.json"; usage = json.loads(path.read_text())
            money_path = self.root/"budget.json"; money = json.loads(money_path.read_text())
            pending = money["pending"].pop(str(rid))
            usage["pending_input"] -= pending["input_bound"]; usage["pending_output"] -= pending["max_output"]
            cost = cost_usd(self.model, tokens) if kind == "generation" else 0.
            if kind == "generation":
                if cost is None:
                    usage["unknown_usage_requests"] += 1
                    usage["unreported_input_reserve"] += pending["input_bound"]
                    usage["unreported_output_reserve"] += pending["max_output"]
                    money["unknown_reserved_usd"] += pending["usd"]
                else:
                    usage["input_tokens"] += tokens["input_tokens"]; usage["output_tokens"] += tokens["output_tokens"]
                    money["estimated_spent_usd"] += cost
            money["accounted_upper_usd"] = money["estimated_spent_usd"] + money["unknown_reserved_usd"] + sum(x["usd"] for x in money["pending"].values())
            money["task_only_remaining_credit_usd"] = POLICY["user_reported_credit_usd"] - money["accounted_upper_usd"]
            save(path, usage); save(money_path, money)
            record = dict(id=rid, provider="openai", split=self.split, purpose=self.purpose,
                kind=kind, requested_model=self.model, returned_model=(answer or {}).get("model"), status=status,
                seconds=seconds, usage=tokens, estimated_usd=cost,
                retained_unknown_usd=pending["usd"] if cost is None else 0.,
                openai_request_id=request_id, error=error,
                request_file=str(self.out/f"request_{rid:05d}.json"),
                token_accounting_note="non-generating metadata/count endpoint" if kind != "generation" else None)
            for target in (RUN/"api_audit.jsonl", self.root/"costs.jsonl"):
                with target.open("a") as stream: stream.write(json.dumps(record, ensure_ascii=False)+"\n")

    def _post(self, suffix, body, timeout_s, kind, input_bound=0, maximum=0, method="POST"):
        if method not in ('POST','GET') or method == 'GET' and (suffix != '/models' or kind != 'model_registry'):
            raise ValueError('Unsupported metadata request')
        self._await_owned_proxy(timeout_s)
        audit, images = self._audit(body)
        raw = json.dumps(body, ensure_ascii=False).encode() if method == 'POST' else b''
        rid = self._reserve(kind, input_bound, maximum)
        if kind=='generation':self.requests+=1
        save(self.out/f"request_{rid:05d}.json", dict(id=rid, provider="openai", split=self.split, purpose=self.purpose,
            kind=kind, method=method, request=audit, images=images, context_policy=self.context_policy,
            accounting_input_bound=input_bound,accounting_output_bound=maximum,
            request_sha256=hashlib.sha256(raw).hexdigest()))
        req = urllib.request.Request(OPENAI_ROOT+suffix, raw if method == 'POST' else None, method=method,
            headers={"Content-Type":"application/json", "Authorization":"Bearer "+self.key})
        started = time.monotonic(); status = None; answer = None; error = None; request_id = None
        try:
            if self.http_client is not None:
                response=self.http_client.request(method,OPENAI_ROOT+suffix,content=raw if method=='POST' else None,
                    headers={"Content-Type":"application/json","Authorization":"Bearer "+self.key},timeout=min(self.http_timeout_cap_s,timeout_s) if self.http_timeout_cap_s is not None else timeout_s)
                status=response.status_code;request_id=response.headers.get('x-request-id')
                if status==200:answer=response.json()
                else:error=response.text[:16384]
            else:
                proxies = {'https':self.https_proxy} if self.https_proxy else {}
                opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
                with opener.open(req, timeout=min(self.http_timeout_cap_s, timeout_s) if self.http_timeout_cap_s is not None else timeout_s) as response:
                    status = response.status; request_id = response.headers.get("x-request-id")
                    answer = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            status = exc.code; request_id = exc.headers.get("x-request-id")
            error = exc.read(16384).decode(errors="replace")
        except Exception as exc:
            error = type(exc).__name__+": "+str(exc)
        error = error.replace(self.key, "[REDACTED]") if error else None
        safe = json.loads(json.dumps(answer).replace(self.key, "[REDACTED]")) if answer is not None else None
        save(self.out/f"response_{rid:05d}.json", dict(status=status, response=safe, error=error, openai_request_id=request_id))
        self._finish(rid, kind, status, safe, error, time.monotonic()-started, request_id)
        if kind=='generation':self.last_generation_request_id=rid
        if status != 200:
            next_key=self.credential_pool.advance(self.key_file,status,error) if self.credential_pool else None
            if next_key is not None:
                self.key_file,self.key=next_key
                return self._post(suffix,body,timeout_s,kind,input_bound,maximum,method)
            raise RuntimeError(f"OpenAI {kind} failed HTTP {status}; evidence retained; no automatic retry")
        return safe

    def __call__(self, url, body, timeout_s):
        # The caller is still the PyRUA chat runtime; only this bridge makes official HTTPS requests.
        if url not in (OPENAI_ROOT+"/responses", OPENAI_ROOT+"/chat/completions") or body.get("model") != self.model:
            raise ValueError("OpenAI bridge endpoint/model mismatch")
        if self.episode_mode:
            if self.episode_request_limit is not None and self.requests>=self.episode_request_limit:
                self.episode_limit_hit=True;raise BudgetExceeded('Episode model request limit')
            from .history import prepare_history, prepare_full_history
            from .visual_memory import prepare_semantic_history
            prepare = prepare_semantic_history if self.history_policy == 'semantic_images' else prepare_full_history if self.history_policy == 'full' else prepare_history
            body,self.context_policy=prepare(body,self.out.parent)
        self.pending_message_index=len(body['messages']) if self.episode_mode and self.history_policy in ('full','semantic_images') else None
        response_body = to_responses(body, self.model, self.previous_outputs,reasoning_effort=self.reasoning_effort,
            parallel_tool_calls=self.parallel_tool_calls,cache_policy=self.cache_policy)
        if self.episode_mode and self.cache_static_prompt:response_body=static_prompt_cache(response_body)
        return self._complete(response_body,timeout_s)

    def replay_responses(self,body,timeout_s=120):
        if self.episode_mode or body.get('model')!=self.model or body.get('store') is not False:
            raise ValueError('Native Responses replay is restricted to frozen development diagnostics')
        if (body.get('reasoning') or {}).get('effort')!=self.reasoning_effort:
            raise ValueError('Replay reasoning configuration must match the source')
        if any(t.get('type')!='function' for t in body.get('tools',[])):
            raise ValueError('Replay cannot introduce hosted tools')
        if not 1<=body.get('max_output_tokens',0)<=8192:
            raise ValueError('Replay output limit mismatch')
        self.context_policy={'frozen_responses_replay':True}
        return self._complete(copy.deepcopy(body),timeout_s)

    def _complete(self,response_body,timeout_s):
        if self.episode_mode and self.transport_envelope == 'legacy':
            safe_body,_ = self._audit(response_body)
            images=[p for item in response_body['input'] if isinstance(item,dict) for p in (item.get('content') or []) if isinstance(p,dict) and p.get('type')=='input_image']
            if len(json.dumps(safe_body,ensure_ascii=False).encode())>100000 or len(images)>18:raise BudgetExceeded('Bounded live context exceeds qualified text/image envelope')
            from io import BytesIO
            from PIL import Image
            for part in images:
                with Image.open(BytesIO(base64.b64decode(part['image_url'].split(';base64,',1)[1],validate=True))) as im:
                    if im.width>640 or im.height>568:raise BudgetExceeded('Live image exceeds qualified 640x568 envelope')
        # Read-only accounting preflight; never truncate or alter native history.
        # Output/context decisions and execution budgets are identical across arms.
        count_body = {k:response_body[k] for k in ("model", "input", "tools") if k in response_body}
        counted = self._post("/responses/input_tokens", count_body, timeout_s, "input_count")
        n = counted.get("input_tokens")
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:raise ValueError("Invalid preflight token count")
        bound = math.ceil(n*1.05)+256
        if n > POLICY["max_input_tokens"]:raise BudgetExceeded("Pilot context size cap; source history retained")
        response = self._post("/responses", response_body, timeout_s, "generation", bound, response_body["max_output_tokens"])
        if response.get("status") != "completed":
            raise RuntimeError("OpenAI response incomplete/failed; evidence and charged usage retained")
        compatible = chat_response(response)
        record_file=self.out/f'response_{self.last_generation_request_id:05d}.json'
        record=json.loads(record_file.read_text());record['compatible_response']=compatible
        save(record_file,record)
        message = compatible["choices"][0]["message"]
        self.previous_outputs[message_key(message)] = copy.deepcopy(response.get("output", []))
        if getattr(self,'pending_message_index',None) is not None:
            # Repeated text-only replies may have identical text but distinct reasoning/message
            # IDs. Full native history must replay each original occurrence, not the latest one.
            self.previous_outputs[('message_index',self.pending_message_index)] = copy.deepcopy(response.get('output',[]))
        return 200, compatible
