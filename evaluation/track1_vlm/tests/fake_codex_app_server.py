"""A stand-in for ``codex app-server`` (JSON lines over stdio) for tests.

FAKE_CODEX_SCENARIO picks the turn outcome; FAKE_CODEX_LOG receives every
message the client sent, plus the argv and selected environment variables.
FAKE_CODEX_COUNTER lets a scenario change after its first process.
"""

import json
import os
import sys
import time

SCENARIO = os.environ.get("FAKE_CODEX_SCENARIO", "tool_call")
LOG = os.environ["FAKE_CODEX_LOG"]
COUNTER = os.environ.get("FAKE_CODEX_COUNTER")


def log(value):
    with open(LOG, "a") as stream:
        stream.write(json.dumps(value) + "\n")


def send(value):
    sys.stdout.write(json.dumps(value) + "\n")
    sys.stdout.flush()


def process_number():
    if not COUNTER:
        return 1
    count = int(open(COUNTER).read()) + 1 if os.path.exists(COUNTER) else 1
    open(COUNTER, "w").write(str(count))
    return count


def note(turn, method, **params):
    send(dict(method=method, params=dict(threadId="th1", turnId=turn, **params)))


def run_turn(scenario):
    turn = "tu1"
    if scenario == "quota_then_tool":
        scenario = "quota" if NUMBER == 1 else "tool_call"
    if scenario == "disconnect_then_tool":
        scenario = "disconnect" if NUMBER == 1 else "tool_call"
    usage = dict(
        inputTokens=1000,
        cachedInputTokens=800,
        outputTokens=50,
        reasoningOutputTokens=40,
        totalTokens=1050,
    )
    if scenario in ("tool_call", "text"):
        note(turn, "rawResponseItem/completed", item=dict(
            type="reasoning", id="rs_1", summary=[], encrypted_content="ENC"))
        if scenario == "tool_call":
            note(turn, "rawResponseItem/completed", item=dict(
                type="function_call", id="fc_1", call_id="call_abc",
                name="robodojo_act", arguments='{"mode":"hold"}', status="completed"))
        else:
            note(turn, "rawResponseItem/completed", item=dict(
                type="message", role="assistant", id="msg_1",
                content=[dict(type="output_text", text="OK")]))
        note(turn, "rawResponse/completed", responseId="resp_1", usage=usage)
        if scenario == "tool_call":
            send(dict(id=900, method="item/tool/call", params=dict(
                threadId="th1", turnId=turn, callId="call_abc",
                tool="robodojo_act", arguments={"mode": "hold"})))
        else:
            note(turn, "turn/completed", turn=dict(id=turn, status="completed"))
            return "completed"
        return "waiting"
    if scenario == "quota":
        send(dict(method="account/rateLimits/updated", params=dict(rateLimits=dict(
            primary=dict(usedPercent=100, resetsAt=int(os.environ["FAKE_RESET"])),
            secondary=dict(usedPercent=40, resetsAt=None)))))
        error = dict(message="You've hit your usage limit.",
                     codexErrorInfo="usageLimitExceeded")
    elif scenario == "unauthorized":
        error = dict(message="401 Unauthorized", codexErrorInfo="unauthorized")
    elif scenario == "disconnect":
        error = dict(message="stream disconnected",
                     codexErrorInfo=dict(responseStreamDisconnected=dict(httpStatusCode=None)))
    else:
        raise SystemExit(f"unknown scenario {scenario}")
    note(turn, "error", error=error, willRetry=False)
    note(turn, "turn/completed", turn=dict(id=turn, status="failed", error=error))
    return "completed"


NUMBER = process_number()
log(dict(argv=sys.argv[1:], env={k: os.environ.get(k) for k in (
    "CODEX_HOME", "HOME", "HTTPS_PROXY", "OPENAI_API_KEY", "NO_PROXY")},
    cwd=os.getcwd(), process=NUMBER))
state = None
for line in sys.stdin:
    message = json.loads(line)
    log(message)
    method, ident = message.get("method"), message.get("id")
    if method is None:
        continue
    if method == "initialize":
        send(dict(id=ident, result=dict(userAgent="agentbench/0.163.0 (fake)")))
    elif method == "thread/start":
        send(dict(id=ident, result=dict(thread=dict(id="th1"), model=message["params"]["model"])))
    elif method == "thread/inject_items":
        send(dict(id=ident, result={}))
    elif method == "turn/start":
        send(dict(id=ident, result=dict(turn=dict(id="tu1"))))
        state = run_turn(SCENARIO)
    elif method == "turn/interrupt":
        if state == "waiting":
            send(dict(id=ident, result={}))
            note("tu1", "turn/completed", turn=dict(id="tu1", status="interrupted"))
            state = "completed"
        else:
            send(dict(id=ident, error=dict(code=-32600, message="no active turn")))
    elif method == "account/read":
        send(dict(id=ident, result=dict(account=dict(type="chatgpt", email=None, planType="pro"))))
    elif method == "account/rateLimits/read":
        send(dict(id=ident, result=dict(rateLimits=dict(primary=dict(usedPercent=12, resetsAt=None)))))
    else:
        send(dict(id=ident, error=dict(code=-32601, message="unknown")))
time.sleep(0)
