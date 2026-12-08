"""Run, machine and model configuration for the unified pipeline.

A run file names a model profile, a machine file, the task/layout scope, a GPU
and optional budget overrides. Relative paths resolve from the project root.
Credentials never live in these files: model profiles name a key variable
(``key_env``) that is read from a mode-600 providers.env file or, when no such
file exists, from the process environment.
"""

from __future__ import annotations

import json
import os
import re
import stat
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .compat import project_root

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
# Request fields owned by the client; extra_body may add provider fields only.
RESERVED_BODY_FIELDS = {
    "model",
    "messages",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "stream",
    "stream_options",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "reasoning_effort",
}
DEFAULT_PROVIDERS_ENV = Path("~/.config/e2rua/providers.env")
DEFAULT_QUOTA_WAIT_MAX_SECONDS = 8 * 86400
PROVIDERS = {"openai-compatible", "scripted", "codex-app-server", "openai-responses", "python"}
PYTHON_KEYS = {"class", "kwargs"}
# Keys of the e2rua machine file that only the bench layer reads; the engine ignores them.
BENCH_MACHINE_KEYS = {"schema", "note", "results_root", "process_build_root", "paper_inputs", "command_wrappers",
                      "port_base", "data_root", "runtime_root"}
RESPONSES_KEYS = {"proxy"}
CODEX_KEYS = {
    "home",
    "catalog",
    "proxy",
    "binary",
    "quota_wait_max_seconds",
    "episode_headroom_percent",
}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class MachineConfig:
    native_root: Path
    sim_python: Path
    dataset_root: Path
    reference_root: Path
    selection: Path
    asset_geometry: Path
    output_root: Path
    urdf_version: str | None = None
    sim_port: int = 29121
    startup_timeout_seconds: int = 300
    hf_home: Path | None = None
    cache_root: Path | None = None
    tmp_root: Path | None = None
    id24_visual_qualification_root: Path | None = None
    id24_visual_qualification_wait_seconds: int | None = None


@dataclass(frozen=True)
class ModelProfile:
    name: str
    model: str
    provider: str = "openai-compatible"
    base_url: str | None = None
    key_env: str | None = None
    transport: str = "sse"
    max_output_tokens: int | None = None
    output_token_field: str = "max_tokens"
    temperature: float | None = None
    reasoning_effort: str | None = None
    replay_reasoning: bool = True
    image_quality: int = 90
    timeout_seconds: float = 900
    retries: int = 3
    script: tuple | None = None
    extra_body: dict | None = None
    codex: dict | None = None
    # openai-responses only (official Responses API): {"proxy": URL or null}.
    responses: dict | None = None
    # openai-compatible only: a second key (e.g. pay-as-you-go) the client switches to when the first key's
    # plan quota or balance is exhausted (rsi/backend 2026-11-12).
    fallback_key_env: str | None = None
    # openai-compatible only: null waits indefinitely; the omitted default preserves existing runs.
    quota_wait_max_seconds: int | None = DEFAULT_QUOTA_WAIT_MAX_SECONDS
    # Some gateways reject ``content: null`` on reasoning-only assistant turns; send "" instead.
    assistant_content_null_as_empty: bool = False
    # python only: {"class": "package.module:Class" or "path/to/file.py:Class", "kwargs": {...}}
    python: dict | None = None

    def public(self) -> dict:
        """The profile as recorded in run outputs; it never contains a secret."""
        value = asdict(self)
        if value["script"] is not None:
            value["script"] = list(value["script"])
        if value["codex"] is None:
            # Absent for every other provider, so earlier run.json files match.
            del value["codex"]
        if value["responses"] is None:
            del value["responses"]
        if value["fallback_key_env"] is None:
            del value["fallback_key_env"]
        if value["quota_wait_max_seconds"] == DEFAULT_QUOTA_WAIT_MAX_SECONDS:
            del value["quota_wait_max_seconds"]
        if not value["assistant_content_null_as_empty"]:
            del value["assistant_content_null_as_empty"]
        if value["python"] is None:
            del value["python"]
        return value


@dataclass(frozen=True)
class Budgets:
    max_model_turns: int = 200
    max_wall_seconds: int = 14400


@dataclass(frozen=True)
class RunConfig:
    name: str
    model: ModelProfile
    machine: MachineConfig
    cases: tuple[tuple[str, int], ...]
    gpu: int
    budgets: Budgets
    allow_shared_gpu: bool = False
    scene_set: dict | None = None
    # e²RUA evolution: an approved harness overlay (None = shared base harness).
    harness_overlay: dict | None = None
    # e²RUA evolution: an approved code-level harness variant (None = shared base harness).
    harness_variant: dict | None = None
    # e²RUA RSI: False skips the initial VQA questions (control only; scored natively).
    initial_vqa: bool = True

    def public(self) -> dict:
        value = dict(
            name=self.name,
            model=self.model.public(),
            machine={
                k: str(v) if isinstance(v, Path) else v
                for k, v in asdict(self.machine).items()
            },
            cases=[dict(task_name=t, layout_id=l) for t, l in self.cases],
            gpu=self.gpu,
            budgets=asdict(self.budgets),
            allow_shared_gpu=self.allow_shared_gpu,
        )
        if self.machine.id24_visual_qualification_root is None:
            # Optional ID24 reviews must not invalidate saved legacy run.json.
            del value["machine"]["id24_visual_qualification_root"]
        if self.machine.id24_visual_qualification_wait_seconds is None:
            del value["machine"]["id24_visual_qualification_wait_seconds"]
        if self.scene_set is not None:
            value["scenes"] = dict(
                name=self.scene_set.get("name"),
                path=self.scene_set["path"],
                sha256=self.scene_set["sha256"],
            )
        if self.harness_overlay is not None:
            value["harness_overlay"] = {k: self.harness_overlay[k] for k in
                                        ("path", "sha256", "content_sha256", "family", "round")}
        if self.harness_variant is not None:
            value["harness_variant"] = dict(self.harness_variant)
        if not self.initial_vqa:
            value["initial_vqa"] = False
        return value


def _read(path: Path) -> dict:
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ConfigError(f"Cannot read config {path}: {error}") from None
    if not isinstance(value, dict):
        raise ConfigError(f"Config {path} must be a JSON object")
    return value


def _resolve(value, root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path)


def _check_keys(value: dict, cls, where: str, extra=()):
    allowed = {f.name for f in fields(cls)} | set(extra)
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigError(f"Unknown fields in {where}: {', '.join(unknown)}")


def _positive_int(value, where):
    if type(value) is not int or value <= 0:
        raise ConfigError(f"{where} must be a positive integer")
    return value


def load_machine(path, root: Path | None = None) -> MachineConfig:
    root = root or project_root()
    value = _read(_resolve(path, root))
    _check_keys(value, MachineConfig, "machine config", extra=BENCH_MACHINE_KEYS)
    paths = (
        "native_root",
        "sim_python",
        "dataset_root",
        "reference_root",
        "selection",
        "asset_geometry",
        "output_root",
    )
    missing = [key for key in paths if not isinstance(value.get(key), str)]
    if missing:
        raise ConfigError(f"Machine config lacks paths: {', '.join(missing)}")
    machine = {key: _resolve(value[key], root) for key in paths}
    if value.get("urdf_version") is not None and not isinstance(
        value["urdf_version"], str
    ):
        raise ConfigError("urdf_version must be a string")
    review_root = value.get("id24_visual_qualification_root")
    if review_root is not None and (not isinstance(review_root, str) or not review_root.strip()):
        raise ConfigError("id24_visual_qualification_root must be a nonempty path string")
    review_wait = value.get("id24_visual_qualification_wait_seconds")
    if review_wait is not None and (type(review_wait) is not int or review_wait < 0):
        raise ConfigError("id24_visual_qualification_wait_seconds must be a nonnegative integer")
    if review_wait and review_root is None:
        raise ConfigError("ID24 visual qualification waiting requires id24_visual_qualification_root")
    optional = {
        key: _resolve(value[key], root) if isinstance(value.get(key), str) else None
        for key in ("hf_home", "cache_root", "tmp_root", "id24_visual_qualification_root")
    }
    return MachineConfig(
        **machine,
        **optional,
        id24_visual_qualification_wait_seconds=review_wait,
        urdf_version=value.get("urdf_version"),
        sim_port=_positive_int(value.get("sim_port", 29121), "sim_port"),
        startup_timeout_seconds=_positive_int(
            value.get("startup_timeout_seconds", 300), "startup_timeout_seconds"
        ),
    )


def _check_codex(value: dict):
    """A Codex login profile: no key or endpoint, a Codex home and a catalog."""
    codex = value.get("codex")
    if not isinstance(codex, dict):
        raise ConfigError("A codex-app-server profile needs codex settings")
    unknown = sorted(set(codex) - CODEX_KEYS)
    if unknown:
        raise ConfigError(f"Unknown codex settings: {', '.join(unknown)}")
    for key in ("home", "catalog"):
        if not isinstance(codex.get(key), str) or not codex[key]:
            raise ConfigError(f"codex.{key} must be a path")
    proxy = codex.get("proxy")
    if proxy is not None and (
        not isinstance(proxy, str) or not re.match(r"^(https?|socks5h?)://", proxy)
    ):
        raise ConfigError("codex.proxy must be null or a proxy URL")
    if not isinstance(codex.get("binary", "codex"), str):
        raise ConfigError("codex.binary must be a command")
    if "quota_wait_max_seconds" in codex:
        _positive_int(codex["quota_wait_max_seconds"], "codex.quota_wait_max_seconds")
    headroom = codex.get("episode_headroom_percent", 10)
    if type(headroom) is not int or not 0 <= headroom < 100:
        raise ConfigError("codex.episode_headroom_percent must be an integer in [0, 100)")
    for key in ("base_url", "key_env", "extra_body", "temperature"):
        if value.get(key) is not None:
            raise ConfigError(f"A codex-app-server profile cannot set {key}")
    if value.get("max_output_tokens") is not None:
        raise ConfigError(
            "Codex sends no output limit; leave max_output_tokens null"
        )
    if value.get("transport") != "json":
        raise ConfigError('A codex-app-server profile sets "transport": "json"')


def load_model_profile(path, root: Path | None = None) -> ModelProfile:
    root = root or project_root()
    return model_profile_from_value(_read(_resolve(path, root)))


def model_profile_from_value(value: dict) -> ModelProfile:
    """Validate one engine profile (the ``profile`` object of a model config)."""
    value = dict(value)
    _check_keys(value, ModelProfile, "model profile")
    name, model = value.get("name"), value.get("model")
    if not isinstance(name, str) or not NAME.match(name):
        raise ConfigError("Model profile name must be a simple identifier")
    if not isinstance(model, str) or not model:
        raise ConfigError("Model profile needs a model id")
    provider = value.get("provider", "openai-compatible")
    if provider not in PROVIDERS:
        raise ConfigError("provider must be one of " + ", ".join(sorted(PROVIDERS)))
    script = value.get("script")
    if "assistant_content_null_as_empty" in value:
        if provider != "openai-compatible":
            raise ConfigError("assistant_content_null_as_empty is openai-compatible only")
        if type(value["assistant_content_null_as_empty"]) is not bool:
            raise ConfigError("assistant_content_null_as_empty must be a boolean")
    if provider == "python":
        adapter = value.get("python")
        if not isinstance(adapter, dict) or set(adapter) - PYTHON_KEYS:
            raise ConfigError("a python profile needs python settings: class (and optional kwargs)")
        target = adapter.get("class")
        if not isinstance(target, str) or ":" not in target:
            raise ConfigError("python.class must be 'package.module:Class' or 'path/to/file.py:Class'")
        if adapter.get("kwargs") is not None and not isinstance(adapter["kwargs"], dict):
            raise ConfigError("python.kwargs must be an object")
        key_env = value.get("key_env")
        if key_env is not None and (not isinstance(key_env, str) or not KEY.match(key_env)):
            raise ConfigError("key_env must name an environment variable")
    elif value.get("python") is not None:
        raise ConfigError("Only python profiles take python settings")
    if "quota_wait_max_seconds" in value:
        if provider != "openai-compatible":
            raise ConfigError("quota_wait_max_seconds is openai-compatible only")
        if value["quota_wait_max_seconds"] is not None:
            _positive_int(value["quota_wait_max_seconds"], "quota_wait_max_seconds")
    if provider == "codex-app-server":
        _check_codex(value)
    elif value.get("codex") is not None:
        raise ConfigError("Only codex-app-server profiles take codex settings")
    if provider == "openai-responses":
        responses = value.get("responses") or {}
        if not isinstance(responses, dict) or set(responses) - RESPONSES_KEYS:
            raise ConfigError("responses settings may only set: proxy")
        proxy = responses.get("proxy")
        if proxy is not None and (
            not isinstance(proxy, str) or not re.match(r"^(https?|socks5h?)://", proxy)
        ):
            raise ConfigError("responses.proxy must be null or a proxy URL")
    elif value.get("responses") is not None:
        raise ConfigError("Only openai-responses profiles take responses settings")
    if provider == "scripted":
        if not isinstance(script, list) or not script:
            raise ConfigError("A scripted profile needs a non-empty script list")
        script = tuple(script)
    elif script is not None:
        raise ConfigError("Only scripted profiles take a script")
    elif provider in ("openai-compatible", "openai-responses"):
        base_url = value.get("base_url")
        if not isinstance(base_url, str) or not re.match(r"^https?://", base_url):
            raise ConfigError("base_url must be an http(s) URL")
        if not isinstance(value.get("key_env"), str) or not KEY.match(value["key_env"]):
            raise ConfigError("key_env must name an environment variable")
        fallback = value.get("fallback_key_env")
        if fallback is not None and (not isinstance(fallback, str) or not KEY.match(fallback)
                                     or fallback == value["key_env"] or provider != "openai-compatible"):
            raise ConfigError("fallback_key_env must name another environment variable (openai-compatible only)")
        _positive_int(value.get("max_output_tokens"), "max_output_tokens")
    if value.get("transport", "sse") not in {"sse", "json"}:
        raise ConfigError("transport must be sse or json")
    if value.get("output_token_field", "max_tokens") not in {
        "max_tokens",
        "max_completion_tokens",
    }:
        raise ConfigError(
            "output_token_field must be max_tokens or max_completion_tokens"
        )
    temperature = value.get("temperature")
    if temperature is not None and (
        type(temperature) not in (int, float) or not 0 <= temperature <= 2
    ):
        raise ConfigError("temperature must be null or a number in [0, 2]")
    effort = value.get("reasoning_effort")
    if effort is not None and effort not in REASONING_EFFORTS:
        raise ConfigError(
            "reasoning_effort must be null or one of "
            + ", ".join(sorted(REASONING_EFFORTS))
        )
    if type(value.get("replay_reasoning", True)) is not bool:
        raise ConfigError("replay_reasoning must be a boolean")
    quality = value.get("image_quality", 90)
    if quality not in (90, 95) or type(quality) is not int:
        raise ConfigError("image_quality must be 90 or 95 (JPEG transport)")
    timeout = value.get("timeout_seconds", 900)
    if type(timeout) not in (int, float) or timeout <= 0:
        raise ConfigError("timeout_seconds must be positive")
    extra = value.get("extra_body")
    if extra is not None:
        if not isinstance(extra, dict):
            raise ConfigError("extra_body must be an object of provider fields")
        clash = sorted(set(extra) & RESERVED_BODY_FIELDS)
        if clash:
            raise ConfigError(
                "extra_body cannot set client-owned fields: " + ", ".join(clash)
            )
    retries = value.get("retries", 3)
    if type(retries) is not int or not 0 <= retries <= 10:
        raise ConfigError("retries must be an integer in [0, 10]")
    return ModelProfile(
        **{
            **value,
            "provider": provider,
            "script": script,
            "temperature": None if temperature is None else float(temperature),
        }
    )


def parse_layouts(value, where) -> list[int]:
    """Accept a list of integers and/or inclusive "start-end" range strings."""
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{where} must be a non-empty list")
    layouts = []
    for item in value:
        if type(item) is int and item >= 0:
            layouts.append(item)
        elif isinstance(item, str) and re.fullmatch(r"\d+-\d+", item):
            start, end = map(int, item.split("-"))
            if end < start:
                raise ConfigError(f"Empty layout range {item} in {where}")
            layouts.extend(range(start, end + 1))
        else:
            raise ConfigError(f"Invalid layout {item!r} in {where}")
    if len(set(layouts)) != len(layouts):
        raise ConfigError(f"Repeated layout in {where}")
    return layouts


def load_run_config(path, root: Path | None = None) -> RunConfig:
    root = root or project_root()
    value = _read(_resolve(path, root))
    allowed = {
        "name",
        "model",
        "machine",
        "tasks",
        "gpu",
        "budgets",
        "allow_shared_gpu",
        "scenes",
        "harness_overlay",
        "harness_variant",
        "initial_vqa",
    }
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigError(f"Unknown fields in run config: {', '.join(unknown)}")
    name = value.get("name")
    if not isinstance(name, str) or not NAME.match(name):
        raise ConfigError("Run name must be a simple identifier")
    if not isinstance(value.get("model"), str):
        raise ConfigError("Run config needs a model profile path")
    tasks = value.get("tasks")
    if not isinstance(tasks, dict) or not tasks:
        raise ConfigError("tasks must map task names to layout lists")
    cases = []
    for task, layouts in tasks.items():
        if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9_]+", task):
            raise ConfigError(f"Invalid task name {task!r}")
        cases.extend((task, layout) for layout in parse_layouts(layouts, task))
    gpu = value.get("gpu")
    if type(gpu) is not int or gpu < 0:
        raise ConfigError("gpu must be a non-negative integer")
    budgets = value.get("budgets", {})
    if not isinstance(budgets, dict):
        raise ConfigError("budgets must be an object")
    _check_keys(budgets, Budgets, "budgets")
    for key, item in budgets.items():
        _positive_int(item, f"budgets.{key}")
    if type(value.get("allow_shared_gpu", False)) is not bool:
        raise ConfigError("allow_shared_gpu must be a boolean")
    scene_set = None
    if "scenes" in value:
        from .scenes import SceneSetError, check_membership, load_scene_set

        if not isinstance(value["scenes"], str):
            raise ConfigError("scenes must be a path to a frozen scene set")
        try:
            scene_set = load_scene_set(_resolve(value["scenes"], root))
            check_membership(scene_set, cases)
        except (SceneSetError, OSError, ValueError) as error:
            raise ConfigError(str(error)) from None
        scene_set["path"] = value["scenes"]
    harness_overlay = None
    if "harness_overlay" in value:
        from .e2rua.overlay import OverlayError, load_for_run

        if not isinstance(value["harness_overlay"], str):
            raise ConfigError("harness_overlay must be a path to an approved overlay")
        try:
            harness_overlay = load_for_run(_resolve(value["harness_overlay"], root))
        except (OverlayError, OSError, ValueError) as error:
            raise ConfigError(f"harness_overlay: {error}") from None
    harness_variant = None
    if "harness_variant" in value:
        from .e2rua.variant import VariantError, load_variant

        if not isinstance(value["harness_variant"], str):
            raise ConfigError("harness_variant must be a path to an approved variant")
        try:
            harness_variant = load_variant(_resolve(value["harness_variant"], root))
        except (VariantError, OSError, ValueError) as error:
            raise ConfigError(f"harness_variant: {error}") from None
    if type(value.get("initial_vqa", True)) is not bool:
        raise ConfigError("initial_vqa must be a boolean")
    return RunConfig(
        name=name,
        model=load_model_profile(value["model"], root),
        machine=load_machine(value.get("machine", os.environ.get("E2RUA_MACHINE", "configs/machine.json")), root),
        cases=tuple(cases),
        gpu=gpu,
        budgets=Budgets(**budgets),
        allow_shared_gpu=value.get("allow_shared_gpu", False),
        scene_set=scene_set,
        harness_overlay=harness_overlay,
        harness_variant=harness_variant,
        initial_vqa=value.get("initial_vqa", True),
    )


def providers_env_path() -> Path:
    override = os.environ.get("E2RUA_PROVIDERS_ENV") or os.environ.get("AGENTBENCH_PROVIDERS_ENV")
    return (
        Path(override).expanduser() if override else DEFAULT_PROVIDERS_ENV.expanduser()
    )


def credential_env() -> dict[str, str]:
    """Key variables for model profiles.

    The mode-600 providers file (``E2RUA_PROVIDERS_ENV``, default
    ``~/.config/e2rua/providers.env``) wins; without such a file the process
    environment is used, so ``export MY_API_KEY=...`` also works."""
    path = providers_env_path()
    explicit = bool(os.environ.get("E2RUA_PROVIDERS_ENV") or os.environ.get("AGENTBENCH_PROVIDERS_ENV"))
    if path.exists() or explicit:
        return {**os.environ, **load_provider_env(path)}
    return dict(os.environ)


def load_provider_env(path: Path | None = None) -> dict[str, str]:
    """Parse KEY=VALUE lines from a file only its owner can read."""
    path = Path(path).expanduser() if path is not None else providers_env_path()
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        raise ConfigError(
            f"Credential file {path} is missing; create it with KEY=VALUE lines and chmod 600"
        ) from None
    if stat.S_IMODE(mode) & 0o077:
        raise ConfigError(
            f"Credential file {path} is readable by others; run chmod 600 {path}"
        )
    values = {}
    for number, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, sep, item = line.partition("=")
        key, item = key.strip(), item.strip()
        if not sep or not KEY.match(key):
            raise ConfigError(f"Credential file line {number} is not KEY=VALUE")
        if len(item) >= 2 and item[0] == item[-1] and item[0] in "'\"":
            item = item[1:-1]
        values[key] = item
    return values


def api_key_for(profile: ModelProfile, env: dict[str, str] | None = None) -> str | None:
    if profile.provider in ("scripted", "codex-app-server"):
        # A Codex profile signs in with the login stored in its Codex home.
        return None
    if profile.provider == "python" and not profile.key_env:
        return None
    env = credential_env() if env is None else env
    key = env.get(profile.key_env or "")
    if not key:
        raise ConfigError(f"{profile.key_env} is not set (providers file {providers_env_path()} or environment)")
    return key


def fallback_key_for(profile: ModelProfile, env: dict[str, str] | None = None) -> str | None:
    if not profile.fallback_key_env:
        return None
    env = credential_env() if env is None else env
    key = env.get(profile.fallback_key_env)
    if not key:
        raise ConfigError(f"{profile.fallback_key_env} is not set (providers file or environment)")
    return key


def redact(text: str, secrets) -> str:
    for secret in sorted(
        {s for s in secrets if s and len(s) >= 4}, key=len, reverse=True
    ):
        text = text.replace(secret, "***")
    return text
