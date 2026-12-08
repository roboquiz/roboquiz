"""Check the machine and each model endpoint before a run.

Model checks send a few tiny requests: plain text, one image, and one forced
tool call. The text request also probes the largest accepted output length:
when the profile value is rejected with an output-length error, smaller values
from a fixed ladder are tried. ``--write`` stores the accepted value back into
the profile file. Reports never contain credentials.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from .compat import project_root
from .config import (
    ConfigError,
    api_key_for,
    load_machine,
    credential_env,
    load_model_profile,
)
from .models import ModelUnavailable, make_client

OUTPUT_LADDER = (131072, 65536, 32768, 16384, 8192)
OUTPUT_LIMIT_ERROR = re.compile(
    r"max_(completion_)?tokens|max.?output|output.?tokens|too large|exceed|maximum",
    re.I,
)
TOOL = dict(
    type="function",
    function=dict(
        name="report_color",
        description="Report the main color of the square in the image.",
        parameters=dict(
            type="object",
            properties=dict(color=dict(type="string")),
            required=["color"],
        ),
    ),
)


def red_square_data_url() -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (220, 20, 20)).save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _row(name, ok, **details):
    return dict(check=name, ok=bool(ok), **details)


def check_machine(machine, gpu=None) -> dict:
    rows = []
    for key in ("native_root", "dataset_root", "reference_root"):
        path = getattr(machine, key)
        rows.append(_row(key, path.is_dir(), path=str(path)))
    for key in ("sim_python", "selection", "asset_geometry"):
        path = getattr(machine, key)
        rows.append(_row(key, path.is_file(), path=str(path)))
    gpus = []
    if shutil.which("nvidia-smi"):
        try:
            listing = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout
            apps = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid",
                    "--format=csv,noheader",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout
            busy = {}
            for line in apps.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2:
                    busy.setdefault(parts[0], []).append(parts[1])
            for line in listing.splitlines():
                index, uuid, used, total = [p.strip() for p in line.split(",")]
                gpus.append(
                    dict(
                        index=int(index),
                        memory_used_mib=int(used),
                        memory_total_mib=int(total),
                        pids=busy.get(uuid, []),
                    )
                )
        except (subprocess.SubprocessError, ValueError) as error:
            rows.append(_row("gpus", False, error=type(error).__name__))
    else:
        rows.append(_row("gpus", False, error="nvidia-smi not found"))
    if gpu is not None:
        match = [g for g in gpus if g["index"] == gpu]
        rows.append(
            _row(
                f"gpu_{gpu}_free",
                bool(match) and not match[0]["pids"],
                pids=match[0]["pids"] if match else None,
            )
        )
    return dict(ok=all(r["ok"] for r in rows), checks=rows, gpus=gpus)


def _call(client, messages, **kwargs):
    try:
        result = client.complete(messages, **kwargs)
        return result, None
    except ModelUnavailable as error:
        return None, error


def check_model(profile, api_key, *, client_factory=None) -> dict:
    factory = client_factory or (lambda p: make_client(p, api_key))
    rows = []
    if profile.provider == "codex-app-server":
        rows.append(_codex_login_row(factory(profile)))
        if not rows[-1]["ok"]:
            return dict(
                profile=profile.name,
                model=profile.model,
                ok=False,
                checks=rows,
                accepted_max_output_tokens=None,
            )
    text_messages = [dict(role="user", content="Reply with the single word OK.")]
    if profile.max_output_tokens is None:
        # Codex sends no output limit, so there is no ladder to probe.
        candidates = [None]
    else:
        candidates = [profile.max_output_tokens] + [
            value for value in OUTPUT_LADDER if value < profile.max_output_tokens
        ]
    accepted = None
    for limit in candidates:
        trial = replace(profile, max_output_tokens=limit)
        result, error = _call(factory(trial), text_messages)
        if result is not None:
            accepted = limit
            rows.append(
                _row(
                    "text",
                    bool((result.message.get("content") or "").strip()),
                    max_output_tokens=limit,
                    response_model=result.response_model,
                    finish_reason=result.finish_reason,
                    usage=result.usage,
                    warnings=result.warnings,
                )
            )
            break
        if not (
            error.category == "http_400"
            and OUTPUT_LIMIT_ERROR.search(error.detail or "")
        ):
            rows.append(
                _row(
                    "text",
                    False,
                    max_output_tokens=limit,
                    error=error.category,
                    detail=(error.detail or "")[:300],
                )
            )
            break
        rows.append(_row("output_limit_rejected", True, max_output_tokens=limit))
    if accepted is None and not any(r["check"] == "text" and r["ok"] for r in rows):
        return dict(
            profile=profile.name,
            model=profile.model,
            ok=False,
            checks=rows,
            accepted_max_output_tokens=None,
        )
    client = factory(replace(profile, max_output_tokens=accepted))
    image_messages = [
        dict(
            role="user",
            content=[
                dict(
                    type="text",
                    text="What is the main color of this square? Answer with one word.",
                ),
                dict(type="image_url", image_url=dict(url=red_square_data_url())),
            ],
        )
    ]
    result, error = _call(client, image_messages)
    if result is None:
        rows.append(
            _row(
                "image", False, error=error.category, detail=(error.detail or "")[:300]
            )
        )
    else:
        answer = (result.message.get("content") or "").strip()
        rows.append(_row("image", "red" in answer.lower(), answer=answer[:80]))
    tool_messages = [
        dict(role="user", content="A red square was shown. Call report_color.")
    ]
    from .harness.agent import TOOL_CHOICE

    # Probe the same tool_choice the harness sends on every control request.
    result, error = _call(client, tool_messages, tools=[TOOL], tool_choice=TOOL_CHOICE)
    if result is None:
        rows.append(
            _row(
                "tool_call",
                False,
                error=error.category,
                detail=(error.detail or "")[:300],
            )
        )
    else:
        names = [c["function"]["name"] for c in result.tool_calls]
        rows.append(_row("tool_call", names == ["report_color"], tool_calls=names))
    return dict(
        profile=profile.name,
        model=profile.model,
        transport=profile.transport,
        ok=all(r["ok"] for r in rows),
        checks=rows,
        accepted_max_output_tokens=accepted,
    )


def _codex_login_row(client) -> dict:
    try:
        status = client.account_status()
    except Exception as error:  # the row reports the failure; never a secret
        return _row(
            "codex_login",
            False,
            error=getattr(error, "category", None) or type(error).__name__,
        )
    return _row("codex_login", status.get("account_type") == "chatgpt", **status)


def write_accepted_limit(path: Path, accepted: int) -> bool:
    value = json.loads(Path(path).read_text())
    if value.get("max_output_tokens") == accepted:
        return False
    value["max_output_tokens"] = accepted
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    return True


def resolve_profile_path(name: str, root: Path) -> Path:
    path = Path(name)
    if path.suffix != ".json":
        path = Path("configs/models") / f"{name}.json"
    return path if path.is_absolute() else root / path


def summary_lines(report) -> list[str]:
    lines = []
    machine = report.get("machine")
    if machine:
        bad = [r["check"] for r in machine["checks"] if not r["ok"]]
        lines.append(
            "machine: " + ("all checks passed" if not bad else "FAILED " + ", ".join(bad))
        )
        for gpu in machine["gpus"]:
            state = "idle" if not gpu["pids"] else f"busy ({len(gpu['pids'])} processes)"
            lines.append(
                f"  GPU {gpu['index']}: {state}, memory {gpu['memory_used_mib']}/{gpu['memory_total_mib']} MiB"
            )
    for model in report.get("models", []):
        failed = [r["check"] for r in model["checks"] if not r["ok"]]
        verdict = "all checks passed" if not failed else "FAILED " + ", ".join(failed)
        lines.append(
            f"model {model['profile']}: {verdict}; accepted max output tokens {model['accepted_max_output_tokens']}"
        )
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="agentbench doctor", description=__doc__)
    parser.add_argument("--machine", default="configs/machine.json")
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = project_root()
    report = dict(schema="agentbench.doctor.v1")
    try:
        report["machine"] = check_machine(load_machine(args.machine, root), args.gpu)
        if args.models:
            env = credential_env()
            report["models"] = []
            for name in args.models:
                path = resolve_profile_path(name, root)
                profile = load_model_profile(path, root)
                row = check_model(profile, api_key_for(profile, env))
                if args.write and row["accepted_max_output_tokens"]:
                    row["profile_updated"] = write_accepted_limit(
                        path, row["accepted_max_output_tokens"]
                    )
                report["models"].append(row)
    except ConfigError as error:
        print(f"config error: {error}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print("\n".join(summary_lines(report)))
    ok = report["machine"]["ok"] and all(m["ok"] for m in report.get("models", []))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
