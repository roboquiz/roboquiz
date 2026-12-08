"""Run independent initial-state VQA contexts from a public-only manifest.

Validation is offline by default. --execute sends paid requests; the private
grading manifest is deliberately neither accepted nor imported by this module.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import time
import urllib.error
import urllib.parse
import urllib.request

SCHEMA = "initial-vqa-formal.public.v1"
RUNNER_REVISION = "initial-vqa-formal-runner.v1"
SYSTEM = "Answer the visual question in English using the supplied initial images and public information. Give your answer directly. Do not use tools."
FIELDS = {"instance_id", "task_name", "layout_id", "question_id", "dimension",
          "input_kind", "question_en", "images", "public_instruction_en", "public_measurements"}
MEASUREMENT_FIELDS = {"coordinate_frame", "position_unit", "quaternion_order",
    "axis_convention", "camera_convention", "cameras", "robot_measured_state", "table_plane"}
CAMERA_FIELDS = {"image_sha256", "image_shape_hwc", "intrinsic_matrix",
    "T_environment_camera_opencv", "distortion_coefficients"}
ROBOT_SUFFIXES = ("_arm_base_pose", "_arm_ee_pose", "_arm_real_ee_pose",
    "_arm_joint_state", "_arm_joint_velocity", "_ee_joint_state", "_ee_joint_velocity")


class InputError(ValueError):
    pass


class ProviderFailure(RuntimeError):
    def __init__(self, code, *, retryable=False):
        super().__init__(code)
        self.code, self.retryable = code, retryable


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def check(condition, reason):
    if not condition:
        raise InputError(reason)


def finite_tree(value):
    if isinstance(value, float):
        check(math.isfinite(value), "nonfinite public measurement")
    elif isinstance(value, dict):
        for child in value.values():
            finite_tree(child)
    elif isinstance(value, list):
        for child in value:
            finite_tree(child)


def validate_public(manifest, root):
    check(isinstance(manifest, dict) and manifest.get("schema") == SCHEMA,
          "expected a public manifest, never a private grading file")
    check(set(manifest) <= {"schema", "version", "items", "release_id", "source_fingerprint"},
          "unknown public manifest field")
    items = manifest.get("items")
    check(isinstance(items, list) and items, "public items are empty")
    root, seen, checked_images = Path(root).resolve(), set(), {}
    for item in items:
        check(isinstance(item, dict) and not set(item) - FIELDS, "unknown/private item field")
        for name in ("instance_id", "task_name", "question_id", "question_en"):
            check(isinstance(item.get(name), str) and item[name].strip(), "missing " + name)
        check(item["instance_id"] not in seen, "duplicate instance ID")
        seen.add(item["instance_id"])
        check(type(item.get("layout_id")) is int, "layout ID must be integer")
        check(item.get("dimension") in ("A", "B", "C"), "invalid dimension")
        kind = item.get("input_kind")
        check(kind in ("images_only", "images_and_public_instruction", "images_and_public_calibration"),
              "unknown input kind")
        if item["dimension"] == "A":
            check("public_instruction_en" not in item, "A must not get task instruction")
        else:
            check(isinstance(item.get("public_instruction_en"), str), "B/C instruction absent")
        images = item.get("images")
        check(isinstance(images, list) and images, "initial images missing")
        image_views = set()
        for image in images:
            check(isinstance(image, dict) and set(image) == {"view", "path", "sha256"},
                  "image must contain view,path,sha256 only")
            check(image["view"] in ("cam_head", "cam_left_wrist", "cam_right_wrist") and
                  image["view"] not in image_views, "unknown or duplicate view")
            image_views.add(image["view"])
            relative = Path(image["path"])
            check(not relative.is_absolute() and ".." not in relative.parts, "image path escapes public root")
            path = (root / relative).resolve()
            check(path.is_relative_to(root), "image symlink escapes public root")
            check(path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"), "image absent/unsupported")
            if str(path) not in checked_images:
                checked_images[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            check(checked_images[str(path)] == image["sha256"], "initial image hash mismatch")
        if kind == "images_and_public_calibration":
            m = item.get("public_measurements")
            check(isinstance(m, dict) and set(m) == MEASUREMENT_FIELDS, "calibration whitelist mismatch")
            check(m["coordinate_frame"] == "environment_origin" and m["position_unit"] == "m", "frame/unit mismatch")
            check(set(m["cameras"]) == image_views, "calibration views mismatch")
            for camera in m["cameras"].values():
                check(isinstance(camera, dict) and set(camera) == CAMERA_FIELDS, "private camera field")
            robot = m["robot_measured_state"]
            check(isinstance(robot, dict) and all(any(k.endswith(s) for s in ROBOT_SUFFIXES) for k in robot),
                  "private robot/object state field")
            plane = m["table_plane"]
            check(isinstance(plane, dict) and set(plane) == {"normal_environment", "offset_m", "point_environment_m", "equation"},
                  "table plane absent/private fields")
            finite_tree(m)
        else:
            check("public_measurements" not in item, "unexpected state for this question")
    return {"items": len(items), "tasks": len({i["task_name"] for i in items}),
        "layouts": len({(i["task_name"], i["layout_id"]) for i in items}),
        "unique_initial_images": len(checked_images), "public_manifest_sha256": digest(manifest)}


def messages_for(item, root):
    # Construct from a whitelist instead of passing through an item dictionary.
    text = item["question_en"]
    if "public_instruction_en" in item:
        text = "Task instruction: " + item["public_instruction_en"] + "\n\nQuestion: " + text
    if "public_measurements" in item:
        text += "\nPublic calibration and measured robot state:\n" + json.dumps(item["public_measurements"],
            ensure_ascii=False, allow_nan=False)
    content = [{"type": "text", "text": text}]
    for image in item["images"]:
        path = Path(root) / image["path"]
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        content.extend([{"type": "text", "text": "Initial view: " + image["view"]},
            {"type": "image_url", "image_url": {"url": "data:" + mime + ";base64," +
                base64.b64encode(path.read_bytes()).decode()}}])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def validate_config(config):
    allowed = {"endpoint", "model", "key_env", "temperature", "reasoning_effort",
        "max_completion_tokens", "timeout_seconds", "min_start_interval_seconds", "retry_count"}
    check(isinstance(config, dict) and not set(config) - allowed, "unknown config field/credential")
    for field in ("endpoint", "model", "key_env"):
        check(isinstance(config.get(field), str) and config[field], "config requires " + field)
    url = urllib.parse.urlparse(config["endpoint"])
    check(url.scheme == "https" and bool(url.netloc) and not url.username and not url.password
        and not url.query and not url.fragment, "endpoint must be credential-free HTTPS")
    check(config.get("retry_count", 1) in (0, 1), "only zero or one infrastructure retry is supported")
    for name, default in (("timeout_seconds", 600), ("min_start_interval_seconds", 5)):
        number = config.get(name, default)
        check(type(number) in (int, float) and math.isfinite(number) and number >= 0,
              "invalid " + name)
    if "max_completion_tokens" in config:
        check(type(config["max_completion_tokens"]) is int and config["max_completion_tokens"] > 0,
              "invalid max_completion_tokens")
    return config


class Transport:
    def __init__(self, config, credential, *, opener=None):
        self.config, self.credential = validate_config(config), credential
        check(isinstance(credential, str) and bool(credential), "credential missing")
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None
        self.opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def complete(self, messages):
        body = {"model": self.config["model"], "messages": messages, "stream": False}
        for field in ("temperature", "reasoning_effort", "max_completion_tokens"):
            if field in self.config:
                body[field] = self.config[field]
        req = urllib.request.Request(self.config["endpoint"],
            data=json.dumps(body, ensure_ascii=False, allow_nan=False).encode(),
            headers={"Authorization": "Bearer " + self.credential, "Content-Type": "application/json"}, method="POST")
        try:
            with self.opener.open(req, timeout=self.config.get("timeout_seconds", 600)) as response:
                raw = response.read(16 * 1024 * 1024 + 1)
            if len(raw) > 16 * 1024 * 1024:
                raise ProviderFailure("response_too_large")
            if self.credential.encode() in raw:
                raise ProviderFailure("credential_echo_rejected")
            obj = json.loads(raw)
            if not isinstance(obj, dict) or not isinstance(obj.get("base_resp", {}), dict):
                raise ProviderFailure("malformed_provider_response")
            if obj.get("error") or obj.get("base_resp", {}).get("status_code", 0) not in (0, "0"):
                raise ProviderFailure("provider_error")
            if obj.get("model") not in (None, self.config["model"]):
                raise ProviderFailure("model_identity_mismatch")
            if not isinstance(obj.get("choices"), list) or not obj["choices"] or not isinstance(obj["choices"][0], dict):
                raise ProviderFailure("malformed_provider_response")
            choice = obj["choices"][0]
            message = choice["message"]
            if not isinstance(message, dict):
                raise ProviderFailure("malformed_provider_response")
            if message.get("tool_calls") or message.get("function_call"):
                return {"status": "normal", "answer_text": "", "model": self.config["model"],
                        "protocol_violation": "unexpected_tool_call", "finish_reason": "tool_calls", "usage": {}}
            content = message.get("content")
            if not isinstance(content, str):
                raise ProviderFailure("nontext_answer")
            # Hidden reasoning is never retained in the candidate prediction file.
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.S | re.I).strip()
            if re.search(r"(?i)data:image/|sk-api-|<think>|</think>", content):
                raise ProviderFailure("sensitive_or_unclosed_reasoning_answer")
            finish = choice.get("finish_reason")
            if finish not in (None, "stop", "length", "content_filter"):
                raise ProviderFailure("unsupported_finish_reason")
            usage = obj.get("usage", {})
            usage = {k: v for k, v in usage.items() if k in ("prompt_tokens", "completion_tokens", "total_tokens")
                     and type(v) is int and v >= 0} if isinstance(usage, dict) else {}
            return {"status": "normal", "answer_text": content, "usage": usage,
                    "finish_reason": finish, "model": self.config["model"]}
        except ProviderFailure:
            raise
        except urllib.error.HTTPError as exc:
            raise ProviderFailure("http_" + str(exc.code), retryable=exc.code in (408, 429, 500, 502, 503, 504)) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise ProviderFailure("transport_timeout_or_connection", retryable=True) from None
        except (ValueError, TypeError, KeyError, IndexError):
            raise ProviderFailure("malformed_provider_response") from None


def run(manifest, public_root, config, output, account_lock, credential, *,
        resume=False, transport=None, sleep=time.sleep, clock=time.monotonic):
    audit = validate_public(manifest, public_root)
    validate_config(config)
    output = Path(output)
    contract = {"runner_revision": RUNNER_REVISION, "public_manifest_sha256": digest(manifest),
        "config": config, "system_sha256": digest(SYSTEM), "planned_items": len(manifest["items"])}
    if output.exists():
        check(resume and (output / "run_contract.json").is_file(), "existing output needs explicit matching resume")
        check(json.loads((output / "run_contract.json").read_text()) == contract, "resume fingerprint mismatch")
    else:
        output.mkdir(parents=True)
        write_new(output / "run_contract.json", contract)
    results_dir = output / "responses"
    results_dir.mkdir(exist_ok=True)
    lease_path = output / "run-active.lock"
    with lease_path.open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise InputError("this output run is already active") from None
        transport = transport or Transport(config, credential)
        account_lock = Path(account_lock)
        account_lock.parent.mkdir(parents=True, exist_ok=True)
        for item in manifest["items"]:
            path = results_dir / (hashlib.sha256(item["instance_id"].encode()).hexdigest() + ".json")
            input_hash = digest(item)
            if path.exists():
                prior = json.loads(path.read_text())
                check(prior.get("instance_id") == item["instance_id"] and prior.get("input_sha256") == input_hash,
                      "saved response binding mismatch")
                continue  # All saved attempts, including infrastructure failures, stay immutable.
            attempts = []
            messages = messages_for(item, public_root)
            for attempt in range(config.get("retry_count", 1) + 1):
                with account_lock.open("a+") as account:
                    fcntl.flock(account, fcntl.LOCK_EX)
                    interval = config.get("min_start_interval_seconds", 5)
                    timestamp = account_lock.with_name(account_lock.name + ".start-time")
                    try:
                        previous = float(timestamp.read_text().strip())
                    except (ValueError, FileNotFoundError):
                        previous = 0
                    sleep(max(0, interval - (time.time() - previous)))
                    timestamp.write_text(str(time.time()))
                    started = clock()
                    try:
                        result = transport.complete(messages)
                        attempts.append({"attempt": attempt + 1, "status": "normal", "elapsed_seconds": clock() - started})
                    except ProviderFailure as exc:
                        attempts.append({"attempt": attempt + 1, "status": exc.code, "elapsed_seconds": clock() - started})
                        result = {"status": "infrastructure_missing", "reason": exc.code}
                        retryable = exc.retryable
                    finally:
                        fcntl.flock(account, fcntl.LOCK_UN)
                if result["status"] == "normal" or not retryable:
                    break
                if attempt < config.get("retry_count", 1):
                    sleep(5)
            write_new(path, {"instance_id": item["instance_id"], "input_sha256": input_hash,
                "attempts": attempts, **result})
        predictions = [json.loads((results_dir / (hashlib.sha256(i["instance_id"].encode()).hexdigest() + ".json")).read_text())
                       for i in manifest["items"]]
        summary = {"schema": "initial-vqa-formal-predictions.v1", "contract_sha256": digest(contract),
            "public_validation": audit, "predictions": predictions,
            "normal": sum(p["status"] == "normal" for p in predictions),
            "infrastructure_missing": sum(p["status"] != "normal" for p in predictions)}
        summary_path = output / "predictions.json"
        if summary_path.exists():
            check(json.loads(summary_path.read_text()) == summary, "immutable summary mismatch")
        else:
            write_new(summary_path, summary)
        return summary


def main(argv=None):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-manifest", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--account-lock", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    manifest = json.loads(args.public_manifest.read_text())
    config = json.loads(args.config.read_text())
    try:
        audit = validate_public(manifest, args.public_manifest.parent)
        validate_config(config)
        if not args.execute:
            print(json.dumps({"mode": "offline_validation", **audit})); return 0
        check(args.output is not None and args.account_lock is not None, "execution requires output/account-lock")
        credential = os.environ.pop(config["key_env"], None) or getpass.getpass("Provider API key (hidden): ")
        result = run(manifest, args.public_manifest.parent, config, args.output, args.account_lock,
                     credential, resume=args.resume)
        print(json.dumps({"output": str(args.output.resolve()), "normal": result["normal"],
                          "infrastructure_missing": result["infrastructure_missing"]}))
        return 0 if not result["infrastructure_missing"] else 2
    except (InputError, OSError, ValueError) as exc:
        # Do not print provider bodies, request payloads, credentials or hidden reasoning.
        print(json.dumps({"status": "run_configuration_failure", "type": type(exc).__name__}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
