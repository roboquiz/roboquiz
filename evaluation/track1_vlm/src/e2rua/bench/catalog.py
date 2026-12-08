"""Model catalog: one JSON file per model under configs/models/ (schema ``e2rua.model.v1``).

Adding a model is adding one file: no branch, no new code. See docs/MODELS.md.

Fields:
  slug, display          identity (slug names the results directory)
  profile                engine profile written to every new run: name, provider
                         (openai-compatible | openai-responses | codex-app-server | python | scripted), model,
                         base_url, key_env, transport (sse | json), reasoning_effort, max_output_tokens, extra_body,
                         ... (validated by agentbench.config.model_profile_from_value)
  endpoints              optional list of profile overrides (e.g. base_url, name, key_env) spread over the lanes,
                         for several replicas of one self-hosted model
  secrets_env            optional KEY=VALUE file (mode 600) holding profile.key_env; otherwise the providers file
                         (~/.config/e2rua/providers.env) or the environment is used
  max_lanes              upper bound of parallel episodes the provider tolerates
  history                optional, paper models only: earlier profile names whose results count (profiles,
                         s24_profiles), the ID reuse table (reuse) and the board family (board_family)
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from .paths import MODELS_DIR, read_json

REQUIRED = ("slug", "display", "profile")
SLUG = re.compile(r"^[a-z0-9][a-z0-9.\-]*$")


class CatalogError(ValueError):
    pass


def load(slug_or_path) -> dict:
    path = Path(slug_or_path)
    if not path.is_file():
        path = MODELS_DIR / f"{slug_or_path}.json"
    model = read_json(path)
    if model is None:
        raise CatalogError(f"no model config {slug_or_path!r} (known: {', '.join(slugs())})")
    missing = [k for k in REQUIRED if k not in model]
    if missing:
        raise CatalogError(f"{path.name}: missing {missing}")
    if not SLUG.match(model["slug"]):
        raise CatalogError(f"{path.name}: bad slug {model['slug']!r}")
    profile = model["profile"]
    if "key" in profile or any(re.match(r"(?i)^(sk-|bearer )", str(v)) for v in profile.values()):
        raise CatalogError(f"{path.name}: the profile must name a key variable (key_env), never hold a key")
    if model.get("secrets_env") and not Path(model["secrets_env"]).expanduser().is_absolute():
        # relative to the Track 1 directory (configs/models/../..), wherever the command runs from
        model["secrets_env"] = str(MODELS_DIR.parents[1] / model["secrets_env"])
    model["_path"] = str(path)
    return model


def slugs() -> list[str]:
    return sorted(p.stem for p in MODELS_DIR.glob("*.json"))


def load_all() -> list[dict]:
    return [load(s) for s in slugs()]


def engine_profile(model: dict, lane: int = 0) -> dict:
    """The engine profile for one lane: the model profile with that lane's endpoint override (if any)."""
    profile = dict(model["profile"])
    endpoints = model.get("endpoints") or []
    if endpoints:
        profile.update(endpoints[lane % len(endpoints)])
    return profile


def history_profiles(model: dict, setting: str) -> set[str]:
    """Engine profile names whose results count for this model: its own profile (and lane endpoints) plus,
    for the paper models, the earlier profile names listed under ``history``."""
    hist = model.get("history") or {}
    names = set(hist.get("profiles") or [])
    names.add((model.get("profile") or {}).get("name"))
    names.discard(None)
    names |= {e.get("name") for e in model.get("endpoints") or [] if e.get("name")}
    if setting == "S":
        names |= set(hist.get("s24_profiles") or [])
    return names


def secret_env(model: dict) -> dict:
    """KEY=VALUE pairs from the model's secrets file, else the providers file / environment (values are never
    logged or printed)."""
    path = model.get("secrets_env")
    if not path:
        from agentbench.config import credential_env
        try:
            return credential_env()
        except Exception as error:          # e.g. a providers file with loose permissions
            raise CatalogError(str(error)) from None
    path = Path(path).expanduser()
    if not path.is_file():
        raise CatalogError(f"secrets file missing for {model['slug']}: {path}")
    if path.stat().st_mode & 0o077:
        raise CatalogError(f"secrets file {path} must be mode 600")
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        env[key] = value.strip().strip("'\"")
    return env


def check_secrets(model: dict) -> list[str]:
    """Problems that would stop a run (missing key variables); names only, never values."""
    problems = []
    key_env = model["profile"].get("key_env")
    try:
        env = secret_env(model)
    except CatalogError as error:
        return [str(error)]
    if key_env and key_env not in env and key_env not in os.environ:
        where = model.get("secrets_env") or "the providers file"
        problems.append(f"{model['slug']}: {key_env} is neither in {where} nor in the environment")
    try:
        from agentbench.config import model_profile_from_value
        model_profile_from_value(engine_profile(model))
    except Exception as error:
        problems.append(f"{model['slug']}: invalid profile: {error}")
    return problems
