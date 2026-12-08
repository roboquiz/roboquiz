"""Audited transport shared by native and horizon conditions; no secret in artifacts."""
import base64,fcntl,hashlib,json,os,time,urllib.error,urllib.request
from pathlib import Path
from .config import RUN,JOB,MODEL,ENDPOINT,LIMITS,THINKING_MODE,DIAGNOSTIC_MODELS


class BudgetExceeded(RuntimeError):pass


class AuditedTransport:
    def __init__(self,out,split="development",purpose="agent",thinking=None,replay_frozen=False,model=MODEL):
        self.out=Path(out);self.split=split;self.purpose=purpose;self.requests=0
        if model!=MODEL and not (split=='development' and purpose.startswith('capability_diagnostic') and model in DIAGNOSTIC_MODELS):
            raise ValueError('Non-primary models are allowed only in explicitly marked development capability diagnostics')
        self.model=model
        self.thinking=thinking or THINKING_MODE
        self.replay_frozen=replay_frozen
        self.out.mkdir(parents=True,exist_ok=True)
        self.blobs=RUN/"image_blobs";self.blobs.mkdir(exist_ok=True)
        self.key=(JOB/"gateway.key").read_text().strip()
        self.assistant_metadata={}
        self.episode_limit_hit=False

    @staticmethod
    def message_key(message):
        return tuple(c.get("id","") for c in message.get("tool_calls",[])) or ("text",json.dumps(message.get("content"),sort_keys=True))

    def remember(self,response):
        for choice in (response or {}).get("choices",[]):
            message=choice.get("message") or {}
            self.assistant_metadata[self.message_key(message)]=message.get("reasoning_content","") or ""

    def _audit_body(self,body):
        images=[]
        def scrub(value):
            if isinstance(value,dict):
                if value.get("type")=="image_url":
                    url=value["image_url"]["url"]
                    if not url.startswith("data:image/") or ";base64," not in url:raise ValueError("Only literal image bytes accepted")
                    raw=base64.b64decode(url.split(";base64,",1)[1],validate=True)
                    sha=hashlib.sha256(raw).hexdigest();path=self.blobs/(sha+".png")
                    if not path.exists():
                        try:
                            with path.open("xb") as stream:stream.write(raw)
                        except FileExistsError:pass
                    item=dict(sha256=sha,path=str(path),bytes=len(raw));images.append(item)
                    return dict(type="image_ref",**item)
                return {k:scrub(v) for k,v in value.items()}
            if isinstance(value,list):return [scrub(v) for v in value]
            if isinstance(value,str):return value.replace(self.key,"[REDACTED]")
            return value
        return scrub(body),images

    def __call__(self,url,body,timeout_s):
        if url!=ENDPOINT or body.get("model")!=self.model:raise ValueError("Frozen gateway/model mismatch")
        if self.requests>=LIMITS["episode_requests"]:
            self.episode_limit_hit=True;raise BudgetExceeded("Episode model request limit")
        if self.split=="test":
            from .protocol import verify_frozen
            verify_frozen()
        body=dict(body,reasoning_effort="low",thinking=dict(type=self.thinking),stream=False)
        if self.model!=MODEL:body.pop('thinking',None) # DeepSeek-only switch; approved stronger model uses the validated effort field.
        from .history import prepare_history
        body,context_policy=prepare_history(body,self.out.parent,replay_frozen=self.replay_frozen,assistant_metadata=self.assistant_metadata)
        maximum=body.get("max_tokens",8192)
        if not isinstance(maximum,int) or not 1<=maximum<=8192:raise ValueError("Invalid max_tokens")
        raw=json.dumps(body,ensure_ascii=False).encode()
        image_count=sum(1 for m in body["messages"] if isinstance(m.get("content"),list) for c in m["content"] if c.get("type")=="image_url")
        text_chars=sum(len(m.get("content","") or "") if isinstance(m.get("content"),str) else
            sum(len(c.get("text", "")) for c in (m.get("content") or []) if isinstance(c,dict)) for m in body["messages"])
        accounting_input=max(128000,text_chars+16384*image_count)
        with (RUN/"api_budget.lock").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            path=RUN/"api_usage.json"
            usage=json.loads(path.read_text()) if path.exists() else dict(requests=0,development_requests=0,input_tokens=0,output_tokens=0,
                unknown_usage_requests=0,unreported_input_reserve=0,unreported_output_reserve=0,pending_input=0,pending_output=0)
            if usage["requests"]>=LIMITS["requests"] or self.split=="development" and usage["development_requests"]>=LIMITS["development_requests"]:
                raise BudgetExceeded("Goal/phase request allowance exhausted")
            if usage["input_tokens"]+usage["unreported_input_reserve"]+usage["pending_input"]+accounting_input>LIMITS["input_tokens"]:
                raise BudgetExceeded("Input token accounting allowance exhausted")
            if usage["output_tokens"]+usage["unreported_output_reserve"]+usage["pending_output"]+maximum>LIMITS["output_tokens"]:
                raise BudgetExceeded("Output token allowance exhausted")
            usage["requests"]+=1;request_id=usage["requests"]
            if self.split=="development":usage["development_requests"]+=1
            usage["pending_input"]+=accounting_input;usage["pending_output"]+=maximum
            path.write_text(json.dumps(usage,indent=2)+"\n")
        self.requests+=1;started=time.monotonic();status=None;answer=None;error=None
        audit,images=self._audit_body(body)
        request_file=self.out/f"request_{request_id:05d}.json"
        request_file.write_text(json.dumps(dict(id=request_id,purpose=self.purpose,split=self.split,
            request=audit,images=images,context_policy=context_policy,
            request_sha256=hashlib.sha256(raw).hexdigest()),ensure_ascii=False)+"\n")
        request=urllib.request.Request(ENDPOINT,raw,headers={"Content-Type":"application/json","Authorization":"Bearer "+self.key})
        try:
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request,timeout=min(120,timeout_s)) as response:
                status=response.status;answer=json.loads(response.read())
        except urllib.error.HTTPError as exc:
            status=exc.code;error=exc.read(16384).decode(errors="replace").replace(self.key,"[REDACTED]")
        except Exception as exc:error=(type(exc).__name__+": "+str(exc)).replace(self.key,"[REDACTED]")
        safe=json.loads(json.dumps(answer).replace(self.key,"[REDACTED]")) if answer is not None else None
        if safe:self.remember(safe)
        tokens=(safe or {}).get("usage") or {}
        with (RUN/"api_budget.lock").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);path=RUN/"api_usage.json";usage=json.loads(path.read_text())
            usage["pending_input"]-=accounting_input;usage["pending_output"]-=maximum
            if "prompt_tokens" in tokens and "completion_tokens" in tokens:
                usage["input_tokens"]+=int(tokens["prompt_tokens"]);usage["output_tokens"]+=int(tokens["completion_tokens"])
            else:
                usage["unknown_usage_requests"]+=1;usage["unreported_input_reserve"]+=accounting_input;usage["unreported_output_reserve"]+=maximum
            path.write_text(json.dumps(usage,indent=2)+"\n")
            record=dict(id=request_id,episode=str(self.out.parent),split=self.split,purpose=self.purpose,status=status,
                seconds=time.monotonic()-started,requested_model=self.model,returned_model=(safe or {}).get("model"),usage=tokens or None,
                error=error,request_file=str(request_file),image_hashes=[x["sha256"] for x in images])
            with (RUN/"api_audit.jsonl").open("a") as stream:stream.write(json.dumps(record,ensure_ascii=False)+"\n")
        (self.out/f"response_{request_id:05d}.json").write_text(json.dumps(dict(status=status,response=safe,error=error),ensure_ascii=False)+"\n")
        if error and status is None:raise RuntimeError(error)
        if safe and safe.get("choices"):
            choice=safe["choices"][0]
            if choice.get("finish_reason")=="length" and not (choice.get("message") or {}).get("tool_calls"):
                raise RuntimeError("Provider hit output token limit without a tool call; raw response retained for bounded retry")
        return status,safe if safe is not None else dict(error=dict(message=error))
