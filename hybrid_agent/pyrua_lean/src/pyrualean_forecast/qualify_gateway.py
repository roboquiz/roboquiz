"""Low-cost image + real tool roundtrip probe. Never executes robot actions."""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import secrets

from PIL import Image, ImageDraw
from .gateway import ENDPOINT, MODEL, ROUTES, GatewayTransport


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--route", choices=list(ROUTES), default="gateway", help="API route to probe (gateway | ark)")
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=False)
    palette = dict(red=(240,20,20), green=(20,210,20), blue=(20,20,240), yellow=(240,220,20))
    colors = list(palette); secrets.SystemRandom().shuffle(colors)
    expected = colors[:3]
    image = Image.new("RGB", (384,160), "white"); draw = ImageDraw.Draw(image)
    for i,c in enumerate(expected):
        draw.rectangle((i*128+16,16,i*128+112,144), fill=palette[c])
    buffer = BytesIO(); image.save(buffer, "PNG"); raw = buffer.getvalue()
    (args.out/"probe.png").write_bytes(raw)
    fn = dict(type="function", function=dict(name="report_colors", description="Report colors from the image left to right",
        parameters=dict(type="object", properties=dict(colors=dict(type="array", items=dict(type="string", enum=list(palette)))), required=["colors"])))
    messages = [dict(role="user", content=[dict(type="text",text="Call report_colors with the three large rectangles' colors from LEFT to RIGHT. The image is authoritative. No explanatory text."),
                       dict(type="image_url",image_url=dict(url="data:image/png;base64,"+base64.b64encode(raw).decode()))])]
    t = GatewayTransport(args.out/"requests", route=args.route)
    body = dict(model=t.model, messages=messages, tools=[fn], tool_choice="auto", max_tokens=1024,
                reasoning_effort="high", stream=False)
    status, answer = t(t.endpoint, body, 90)
    report = dict(schema="pyrualean.deepseek_gateway_qualification.v1", status=status, route=args.route,
                  requested_model=t.model, returned_model=answer.get("model"), expected=expected,
                  image_understanding=False, function_call=False, roundtrip=False, simulator_actions=0)
    if status == 200:
        message = answer["choices"][0]["message"]; calls = message.get("tool_calls") or []
        if len(calls)==1 and calls[0].get("function",{}).get("name") == "report_colors":
            report["function_call"] = True
            try:
                actual = json.loads(calls[0]["function"]["arguments"])["colors"]
                report["actual"] = actual; report["image_understanding"] = actual == expected
            except (ValueError,KeyError):
                pass
            # Use exact model-returned call ID and reasoning through the audited transport.
            messages.append(dict(role="assistant", content=message.get("content"), tool_calls=calls))
            messages.append(dict(role="tool", tool_call_id=calls[0]["id"], content=json.dumps(dict(ok=True,colors=expected))))
            messages.append(dict(role="user", content="The tool has completed. Reply with only VERIFIED."))
            status2, answer2 = t(t.endpoint, dict(body, messages=messages), 90)
            report["roundtrip_status"] = status2; report["roundtrip_returned_model"] = answer2.get("model")
            report["roundtrip"] = status2 == 200 and any("VERIFIED" in (x.get("message",{}).get("content") or "") for x in answer2.get("choices",[]))
    report["passed"] = report["image_understanding"] and report["function_call"] and report["roundtrip"]
    (args.out/"result.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
