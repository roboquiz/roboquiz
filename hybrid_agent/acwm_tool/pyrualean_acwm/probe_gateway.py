"""Text, native tools, and image-content tests of the specified DeepSeek route."""
import base64
import argparse
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .gateway import GatewayChat, DEFAULT_RUN, message


def image_url(code, color):
    image = Image.new("RGB", (480, 180), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 58)
    draw.rectangle((5, 5, 475, 175), outline=color, width=12)
    draw.text((35, 50), code, fill="black", font=font)
    buf = BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--name",required=True);args=parser.parse_args()
    if Path(args.name).name!=args.name or args.name in (".",".."):parser.error("Use a single new attempt name")
    out=DEFAULT_RUN/"gateway_probe_attempts"/args.name;out.mkdir(parents=True,exist_ok=False)
    client = GatewayChat(timeout=90)
    results = []
    tests = [("text", dict(messages=[dict(role="user", content="What is 7 plus 5? Reply with only the number.")], max_tokens=128))]
    tool = dict(type="function", function=dict(name="report_sum", description="Report the sum of a and b.",
                parameters=dict(type="object", properties=dict(a=dict(type="integer"), b=dict(type="integer")),
                                required=["a", "b"], additionalProperties=False)))
    tests.append(("tools", dict(messages=[dict(role="user", content="Call report_sum with a=7 and b=5.")],
                                tools=[tool], tool_choice={"type": "function", "function": {"name": "report_sum"}}, max_tokens=256)))
    for name, request in tests:
        try:
            response = client.complete(**request, purpose="capability_" + name)
            answer = message(response)
            passed = answer.get("content", "").strip() == "12" if name == "text" else any(
                c.get("function", {}).get("name") == "report_sum" and json.loads(c["function"]["arguments"]) == {"a": 7, "b": 5}
                for c in answer.get("tool_calls", []))
            results.append(dict(test=name, passed=passed, returned_model=response.get("model"), message=answer))
        except Exception as exc:
            results.append(dict(test=name, passed=False, error=str(exc)))
        (out / "capabilities.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results[-1]), flush=True)
    for code, color in [("K7P9Q2", "red"), ("T4M8R6", "blue")]:
        try:
            response = client.complete([dict(role="user", content=[
                dict(type="text", text="Read the six-character code in the image. Reply with the code only. The code is not in the text."),
                dict(type="image_url", image_url=dict(url=image_url(code, color)))])],
                max_tokens=256, purpose="capability_vision")
            answer = message(response)
            results.append(dict(test="vision", expected=code, passed=code in str(answer.get("content")),
                                returned_model=response.get("model"), message=answer))
        except Exception as exc:
            results.append(dict(test="vision", expected=code, passed=False, error=str(exc)))
        (out / "capabilities.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results[-1]), flush=True)


if __name__ == "__main__":
    main()
